// Licensed to the Apache Software Foundation (ASF) under one or more
// contributor license agreements.  See the NOTICE file distributed with
// this work for additional information regarding copyright ownership.
// The ASF licenses this file to You under the Apache License, Version 2.0
// (the "License"); you may not use this file except in compliance with
// the License.  You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Interpolator over the last step during an ODE integration for the 8(5,3)
//! Dormand-Prince integrator.
//!
//! This is a concrete port of `AbstractStepInterpolator` +
//! `RungeKuttaStepInterpolator` + `DormandPrince853StepInterpolator`.
//!
//! The base class behavior is provided by
//! [`RkInterpolatorState`] / [`InterpolatorHooks`]; this type only holds the
//! Dormand-Prince specific state and math. Java serialization
//! (`writeExternal` / `readExternal`) is not ported.

use crate::ode::nonstiff::rk_interpolator::{InterpolatorHooks, RkInterpolatorState};
use crate::ode::{ExpandableStatefulODE, OdeError};

// Propagation weights (same values as the b array of the integrator).
const B_01: f64 = 104257.0 / 1920240.0;
const B_06: f64 = 3399327.0 / 763840.0;
const B_07: f64 = 66578432.0 / 35198415.0;
const B_08: f64 = -1674902723.0 / 288716400.0;
const B_09: f64 = 54980371265625.0 / 176692375811392.0;
const B_10: f64 = -734375.0 / 4826304.0;
const B_11: f64 = 171414593.0 / 851261400.0;
const B_12: f64 = 137909.0 / 3084480.0;

/// Time step for stage 14 (interpolation only).
const C14: f64 = 1.0 / 10.0;
/// Time step for stage 15 (interpolation only).
const C15: f64 = 1.0 / 5.0;
/// Time step for stage 16 (interpolation only).
const C16: f64 = 7.0 / 9.0;

// Internal weights for stage 14 (elements 2 to 5 are zero).
const K14_01: f64 = 13481885573.0 / 240030000000.0 - B_01;
const K14_06: f64 = -B_06;
const K14_07: f64 = 139418837528.0 / 549975234375.0 - B_07;
const K14_08: f64 = -11108320068443.0 / 45111937500000.0 - B_08;
const K14_09: f64 = -1769651421925959.0 / 14249385146080000.0 - B_09;
const K14_10: f64 = 57799439.0 / 377055000.0 - B_10;
const K14_11: f64 = 793322643029.0 / 96734250000000.0 - B_11;
const K14_12: f64 = 1458939311.0 / 192780000000.0 - B_12;
const K14_13: f64 = -4149.0 / 500000.0;

// Internal weights for stage 15 (elements 2 to 5 are zero).
const K15_01: f64 = 1595561272731.0 / 50120273500000.0 - B_01;
const K15_06: f64 = 975183916491.0 / 34457688031250.0 - B_06;
const K15_07: f64 = 38492013932672.0 / 718912673015625.0 - B_07;
const K15_08: f64 = -1114881286517557.0 / 20298710767500000.0 - B_08;
const K15_09: f64 = -B_09;
const K15_10: f64 = -B_10;
const K15_11: f64 = -2538710946863.0 / 23431227861250000.0 - B_11;
const K15_12: f64 = 8824659001.0 / 23066716781250.0 - B_12;
const K15_13: f64 = -11518334563.0 / 33831184612500.0;
const K15_14: f64 = 1912306948.0 / 13532473845.0;

// Internal weights for stage 16 (elements 2 to 5 are zero).
const K16_01: f64 = -13613986967.0 / 31741908048.0 - B_01;
const K16_06: f64 = -4755612631.0 / 1012344804.0 - B_06;
const K16_07: f64 = 42939257944576.0 / 5588559685701.0 - B_07;
const K16_08: f64 = 77881972900277.0 / 19140370552944.0 - B_08;
const K16_09: f64 = 22719829234375.0 / 63689648654052.0 - B_09;
const K16_10: f64 = -B_10;
const K16_11: f64 = -B_11;
const K16_12: f64 = -B_12;
const K16_13: f64 = -1199007803.0 / 857031517296.0;
const K16_14: f64 = 157882067000.0 / 53564469831.0;
const K16_15: f64 = -290468882375.0 / 31741908048.0;

/// Interpolation weights (only the non-null values are in the table).
#[rustfmt::skip]
static D: [[f64; 12]; 4] = [
    [
        -17751989329.0 / 2106076560.0, 4272954039.0 / 7539864640.0,
        -118476319744.0 / 38604839385.0, 755123450731.0 / 316657731600.0,
        3692384461234828125.0 / 1744130441634250432.0, -4612609375.0 / 5293382976.0,
        2091772278379.0 / 933644586600.0, 2136624137.0 / 3382989120.0,
        -126493.0 / 1421424.0, 98350000.0 / 5419179.0,
        -18878125.0 / 2053168.0, -1944542619.0 / 438351368.0,
    ],
    [
        32941697297.0 / 3159114840.0, 456696183123.0 / 1884966160.0,
        19132610714624.0 / 115814518155.0, -177904688592943.0 / 474986597400.0,
        -4821139941836765625.0 / 218016305204281304.0, 30702015625.0 / 3970037232.0,
        -85916079474274.0 / 2800933759800.0, -5919468007.0 / 634310460.0,
        2479159.0 / 157936.0, -18750000.0 / 602131.0,
        -19203125.0 / 2053168.0, 15700361463.0 / 438351368.0,
    ],
    [
        12627015655.0 / 631822968.0, -72955222965.0 / 188496616.0,
        -13145744952320.0 / 69488710893.0, 30084216194513.0 / 56998391688.0,
        -296858761006640625.0 / 25648977082856624.0, 569140625.0 / 82709109.0,
        -18684190637.0 / 18672891732.0, 69644045.0 / 89549712.0,
        -11847025.0 / 4264272.0, -978650000.0 / 16257537.0,
        519371875.0 / 6159504.0, 5256837225.0 / 438351368.0,
    ],
    [
        -450944925.0 / 17550638.0, -14532122925.0 / 94248308.0,
        -595876966400.0 / 2573655959.0, 188748653015.0 / 527762886.0,
        2545485458115234375.0 / 27252038150535163.0, -1376953125.0 / 36759604.0,
        53995596795.0 / 518691437.0, 210311225.0 / 7047894.0,
        -1718875.0 / 39484.0, 58000000.0 / 602131.0,
        -1546875.0 / 39484.0, -1262172375.0 / 8429834.0,
    ],
];

/// Interpolator over the last step for the 8(5,3) Dormand-Prince integrator.
pub struct DormandPrince853StepInterpolator {
    pub state: RkInterpolatorState,
    y_dot_k_last: Vec<Vec<f64>>,
    v: Vec<Vec<f64>>,
    vectors_initialized: bool,
}

impl DormandPrince853StepInterpolator {
    /// Build an instance that is not usable yet; `reinitialize` must be
    /// called before use (the Java prototype design pattern).
    pub fn new() -> Self {
        DormandPrince853StepInterpolator {
            state: RkInterpolatorState::new(),
            y_dot_k_last: Vec::new(),
            v: Vec::new(),
            vectors_initialized: false,
        }
    }
}

impl InterpolatorHooks for DormandPrince853StepInterpolator {
    fn state(&self) -> &RkInterpolatorState {
        &self.state
    }
    fn state_mut(&mut self) -> &mut RkInterpolatorState {
        &mut self.state
    }

    /// Extra derivative evaluations (stages 14-16) needed for dense output
    /// (`DormandPrince853StepInterpolator::doFinalize`).
    fn do_finalize(&mut self, equations: &mut ExpandableStatefulODE) -> Result<(), OdeError> {
        let dim = self.state.current_state.len();
        if self.y_dot_k_last.len() != 3 {
            self.y_dot_k_last = vec![vec![0.0; dim]; 3];
        }
        let p_t = self.state.global_previous_time;
        let h = self.state.h;
        let mut y_tmp = vec![0.0; dim];

        // k14
        {
            let yk = self.state.y_dot_k.borrow();
            for j in 0..dim {
                let s = K14_01 * yk[0][j]
                    + K14_06 * yk[5][j]
                    + K14_07 * yk[6][j]
                    + K14_08 * yk[7][j]
                    + K14_09 * yk[8][j]
                    + K14_10 * yk[9][j]
                    + K14_11 * yk[10][j]
                    + K14_12 * yk[11][j]
                    + K14_13 * yk[12][j];
                y_tmp[j] = self.state.current_state[j] + h * s;
            }
        }
        let mut deriv = vec![0.0; dim];
        self.state
            .compute_derivatives(equations, p_t + C14 * h, &y_tmp, &mut deriv)?;
        self.y_dot_k_last[0].copy_from_slice(&deriv);

        // k15
        {
            let yk = self.state.y_dot_k.borrow();
            for j in 0..dim {
                let s = K15_01 * yk[0][j]
                    + K15_06 * yk[5][j]
                    + K15_07 * yk[6][j]
                    + K15_08 * yk[7][j]
                    + K15_09 * yk[8][j]
                    + K15_10 * yk[9][j]
                    + K15_11 * yk[10][j]
                    + K15_12 * yk[11][j]
                    + K15_13 * yk[12][j]
                    + K15_14 * self.y_dot_k_last[0][j];
                y_tmp[j] = self.state.current_state[j] + h * s;
            }
        }
        let mut deriv = vec![0.0; dim];
        self.state
            .compute_derivatives(equations, p_t + C15 * h, &y_tmp, &mut deriv)?;
        self.y_dot_k_last[1].copy_from_slice(&deriv);

        // k16
        {
            let yk = self.state.y_dot_k.borrow();
            for j in 0..dim {
                let s = K16_01 * yk[0][j]
                    + K16_06 * yk[5][j]
                    + K16_07 * yk[6][j]
                    + K16_08 * yk[7][j]
                    + K16_09 * yk[8][j]
                    + K16_10 * yk[9][j]
                    + K16_11 * yk[10][j]
                    + K16_12 * yk[11][j]
                    + K16_13 * yk[12][j]
                    + K16_14 * self.y_dot_k_last[0][j]
                    + K16_15 * self.y_dot_k_last[1][j];
                y_tmp[j] = self.state.current_state[j] + h * s;
            }
        }
        let mut deriv = vec![0.0; dim];
        self.state
            .compute_derivatives(equations, p_t + C16 * h, &y_tmp, &mut deriv)?;
        self.y_dot_k_last[2].copy_from_slice(&deriv);

        Ok(())
    }

    /// `DormandPrince853StepInterpolator::storeTime` override: invalidate the
    /// interpolation vectors after storing the time.
    fn store_time_hook(&mut self) {
        self.vectors_initialized = false;
    }

    fn compute_interpolated_state_and_derivatives(
        &mut self,
        equations: &mut ExpandableStatefulODE,
        theta: f64,
        one_minus_theta_h: f64,
    ) -> Result<(), OdeError> {
        if !self.vectors_initialized {
            let dim = self.state.current_state.len();

            // perform the last evaluations if they have not been done yet
            if !self.state.finalized {
                self.do_finalize(equations)?;
                self.state.finalized = true;
            }

            // compute the interpolation vectors for this time step
            let mut v_new = vec![vec![0.0; dim]; 7];
            {
                let yk = self.state.y_dot_k.borrow();
                for i in 0..dim {
                    let y_dot1 = yk[0][i];
                    let y_dot6 = yk[5][i];
                    let y_dot7 = yk[6][i];
                    let y_dot8 = yk[7][i];
                    let y_dot9 = yk[8][i];
                    let y_dot10 = yk[9][i];
                    let y_dot11 = yk[10][i];
                    let y_dot12 = yk[11][i];
                    let y_dot13 = yk[12][i];
                    let y_dot14 = self.y_dot_k_last[0][i];
                    let y_dot15 = self.y_dot_k_last[1][i];
                    let y_dot16 = self.y_dot_k_last[2][i];
                    v_new[0][i] = B_01 * y_dot1
                        + B_06 * y_dot6
                        + B_07 * y_dot7
                        + B_08 * y_dot8
                        + B_09 * y_dot9
                        + B_10 * y_dot10
                        + B_11 * y_dot11
                        + B_12 * y_dot12;
                    v_new[1][i] = y_dot1 - v_new[0][i];
                    v_new[2][i] = v_new[0][i] - v_new[1][i] - yk[12][i];
                    for k in 0..D.len() {
                        v_new[k + 3][i] = D[k][0] * y_dot1
                            + D[k][1] * y_dot6
                            + D[k][2] * y_dot7
                            + D[k][3] * y_dot8
                            + D[k][4] * y_dot9
                            + D[k][5] * y_dot10
                            + D[k][6] * y_dot11
                            + D[k][7] * y_dot12
                            + D[k][8] * y_dot13
                            + D[k][9] * y_dot14
                            + D[k][10] * y_dot15
                            + D[k][11] * y_dot16;
                    }
                }
            }
            self.v = v_new;
            self.vectors_initialized = true;
        }

        let eta = 1.0 - theta;
        let two_theta = 2.0 * theta;
        let theta2 = theta * theta;
        let dot1 = 1.0 - two_theta;
        let dot2 = theta * (2.0 - 3.0 * theta);
        let dot3 = two_theta * (1.0 + theta * (two_theta - 3.0));
        let dot4 = theta2 * (3.0 + theta * (5.0 * theta - 8.0));
        let dot5 = theta2 * (3.0 + theta * (-12.0 + theta * (15.0 - 6.0 * theta)));
        let dot6 = theta2 * theta * (4.0 + theta * (-15.0 + theta * (18.0 - 7.0 * theta)));

        let dim = self.state.current_state.len();
        let h = self.state.h;
        let v = self.v.clone();
        let previous_state = self.state.previous_state.clone();
        let current_state = self.state.current_state.clone();

        if previous_state.is_some() && theta <= 0.5 {
            let previous = previous_state.unwrap();
            for i in 0..dim {
                self.state.interpolated_state[i] = previous[i]
                    + theta
                        * h
                        * (v[0][i]
                            + eta * (v[1][i]
                                + theta * (v[2][i]
                                    + eta * (v[3][i]
                                        + theta * (v[4][i]
                                            + eta * (v[5][i] + theta * v[6][i]))))));
                self.state.interpolated_derivatives[i] = v[0][i]
                    + dot1 * v[1][i]
                    + dot2 * v[2][i]
                    + dot3 * v[3][i]
                    + dot4 * v[4][i]
                    + dot5 * v[5][i]
                    + dot6 * v[6][i];
            }
        } else {
            for i in 0..dim {
                self.state.interpolated_state[i] = current_state[i]
                    - one_minus_theta_h
                        * (v[0][i]
                            - theta * (v[1][i]
                                + theta * (v[2][i]
                                    + eta * (v[3][i]
                                        + theta * (v[4][i]
                                            + eta * (v[5][i] + theta * v[6][i]))))));
                self.state.interpolated_derivatives[i] = v[0][i]
                    + dot1 * v[1][i]
                    + dot2 * v[2][i]
                    + dot3 * v[3][i]
                    + dot4 * v[4][i]
                    + dot5 * v[5][i]
                    + dot6 * v[6][i];
            }
        }
        Ok(())
    }

    fn deep_copy(&self) -> Self {
        DormandPrince853StepInterpolator {
            state: self.state.deep_copy(),
            y_dot_k_last: self.y_dot_k_last.clone(),
            v: self.v.clone(),
            vectors_initialized: self.vectors_initialized,
        }
    }
}
