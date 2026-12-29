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

//! 8(5,3) Dormand-Prince integrator for Ordinary Differential Equations.
//!
//! This is an embedded Runge-Kutta integrator of order 8(5,3) used in local
//! extrapolation mode with stepsize control (and automatic step initialization)
//! and continuous output. This method uses 12 function evaluations per step
//! for integration and 4 evaluations for interpolation. Since the first
//! interpolation evaluation is the same as the first integration evaluation
//! of the next step, it is included in the integrator rather than in the
//! interpolator and specified as an FSAL method. Hence, despite 13 stages,
//! the cost is really 12 evaluations per step even if no interpolation is done,
//! and the overcost of interpolation is only 3 evaluations.
//!
//! Based on an 8(6) method by Dormand and Prince modified by Hairer and Wanner
//! to use a 5th order error estimator with 3rd order correction.

const METHOD_NAME: &str = "Dormand-Prince 8 (5, 3)";

/// sqrt(6) to double precision.
const SQRT6: f64 = 2.449_489_742_783_178;

/// Time steps Butcher array (c).
pub static STATIC_C: [f64; 12] = [
    (12.0 - 2.0 * SQRT6) / 135.0,
    (6.0 - SQRT6) / 45.0,
    (6.0 - SQRT6) / 30.0,
    (6.0 + SQRT6) / 30.0,
    1.0 / 3.0,
    1.0 / 4.0,
    4.0 / 13.0,
    127.0 / 195.0,
    3.0 / 5.0,
    6.0 / 7.0,
    1.0,
    1.0,
];

/// Pad a Butcher row (list of leading coefficients, as in the Java source)
/// to 12 columns with zeros.
const fn row<const N: usize>(entries: [f64; N]) -> [f64; 12] {
    let mut out = [0.0; 12];
    let mut i = 0;
    while i < N {
        out[i] = entries[i];
        i += 1;
    }
    out
}

/// Internal weights Butcher array (a), row-major 12x12.
/// Rows correspond to stages k2..k13 (stage k1 is implicit: its row is all
/// zeros). Each row lists exactly the leading coefficients given in the Java
/// source; trailing zeros are padding.
pub static STATIC_A: [[f64; 12]; 12] = [
    // k2
    row([(12.0 - 2.0 * SQRT6) / 135.0]),
    // k3
    row([(6.0 - SQRT6) / 180.0, (6.0 - SQRT6) / 60.0]),
    // k4
    row([(6.0 - SQRT6) / 120.0, 0.0, (6.0 - SQRT6) / 40.0]),
    // k5
    row([
        (462.0 + 107.0 * SQRT6) / 3000.0,
        0.0,
        (-402.0 - 197.0 * SQRT6) / 1000.0,
        (168.0 + 73.0 * SQRT6) / 375.0,
    ]),
    // k6
    row([
        1.0 / 27.0,
        0.0,
        0.0,
        (16.0 + SQRT6) / 108.0,
        (16.0 - SQRT6) / 108.0,
    ]),
    // k7
    row([
        19.0 / 512.0,
        0.0,
        0.0,
        (118.0 + 23.0 * SQRT6) / 1024.0,
        (118.0 - 23.0 * SQRT6) / 1024.0,
        -9.0 / 512.0,
    ]),
    // k8
    row([
        13772.0 / 371293.0,
        0.0,
        0.0,
        (51544.0 + 4784.0 * SQRT6) / 371293.0,
        (51544.0 - 4784.0 * SQRT6) / 371293.0,
        -5688.0 / 371293.0,
        3072.0 / 371293.0,
    ]),
    // k9
    row([
        58656157643.0 / 93983540625.0,
        0.0,
        0.0,
        (-1324889724104.0 - 318801444819.0 * SQRT6) / 626556937500.0,
        (-1324889724104.0 + 318801444819.0 * SQRT6) / 626556937500.0,
        96044563816.0 / 3480871875.0,
        5682451879168.0 / 281950621875.0,
        -165125654.0 / 3796875.0,
    ]),
    // k10
    row([
        8909899.0 / 18653125.0,
        0.0,
        0.0,
        (-4521408.0 - 1137963.0 * SQRT6) / 2937500.0,
        (-4521408.0 + 1137963.0 * SQRT6) / 2937500.0,
        96663078.0 / 4553125.0,
        2107245056.0 / 137915625.0,
        -4913652016.0 / 147609375.0,
        -78894270.0 / 3880452869.0,
    ]),
    // k11
    row([
        -20401265806.0 / 21769653311.0,
        0.0,
        0.0,
        (354216.0 + 94326.0 * SQRT6) / 112847.0,
        (354216.0 - 94326.0 * SQRT6) / 112847.0,
        -43306765128.0 / 5313852383.0,
        -20866708358144.0 / 1126708119789.0,
        14886003438020.0 / 654632330667.0,
        35290686222309375.0 / 14152473387134411.0,
        -1477884375.0 / 485066827.0,
    ]),
    // k12
    row([
        39815761.0 / 17514443.0,
        0.0,
        0.0,
        (-3457480.0 - 960905.0 * SQRT6) / 551636.0,
        (-3457480.0 + 960905.0 * SQRT6) / 551636.0,
        -844554132.0 / 47026969.0,
        8444996352.0 / 302158619.0,
        -2509602342.0 / 877790785.0,
        -28388795297996250.0 / 3199510091356783.0,
        226716250.0 / 18341897.0,
        1371316744.0 / 2131383595.0,
    ]),
    // k13 (FSAL: same as first evaluation of next step)
    row([
        104257.0 / 1920240.0,
        0.0,
        0.0,
        0.0,
        0.0,
        3399327.0 / 763840.0,
        66578432.0 / 35198415.0,
        -1674902723.0 / 288716400.0,
        54980371265625.0 / 176692375811392.0,
        -734375.0 / 4826304.0,
        171414593.0 / 851261400.0,
        137909.0 / 3084480.0,
    ]),
];

/// Propagation weights Butcher array (b).
pub static STATIC_B: [f64; 13] = [
    104257.0 / 1920240.0,
    0.0,
    0.0,
    0.0,
    0.0,
    3399327.0 / 763840.0,
    66578432.0 / 35198415.0,
    -1674902723.0 / 288716400.0,
    54980371265625.0 / 176692375811392.0,
    -734375.0 / 4826304.0,
    171414593.0 / 851261400.0,
    137909.0 / 3084480.0,
    0.0,
];

// First error weights array (E1), non-zero elements only.
const E1_01: f64 = 116092271.0 / 8848465920.0;
const E1_06: f64 = -1871647.0 / 1527680.0;
const E1_07: f64 = -69799717.0 / 140793660.0;
const E1_08: f64 = 1230164450203.0 / 739113984000.0;
const E1_09: f64 = -1980813971228885.0 / 5654156025964544.0;
const E1_10: f64 = 464500805.0 / 1389975552.0;
const E1_11: f64 = 1606764981773.0 / 19613062656000.0;
const E1_12: f64 = -137909.0 / 6168960.0;

// Second error weights array (E2), non-zero elements only.
const E2_01: f64 = -364463.0 / 1920240.0;
const E2_06: f64 = 3399327.0 / 763840.0;
const E2_07: f64 = 66578432.0 / 35198415.0;
const E2_08: f64 = -1674902723.0 / 288716400.0;
const E2_09: f64 = -74684743568175.0 / 176692375811392.0;
const E2_10: f64 = -734375.0 / 4826304.0;
const E2_11: f64 = 171414593.0 / 851261400.0;
const E2_12: f64 = 69869.0 / 3084480.0;

pub use crate::ode::integrator::Tolerances;

pub mod classical;
pub mod euler;
pub mod embedded;
pub mod interpolator;
pub mod rk_interpolator;
pub mod runge_kutta;

use crate::ode::integrator::{HasControl, IntegratorControl};
use embedded::EmbeddedRungeKuttaIntegrator;
use interpolator::DormandPrince853StepInterpolator;

use super::{
    FirstOrderDifferentialEquations, FirstOrderIntegrator, OdeError,
    SecondOrderDifferentialEquations, SecondOrderIntegrator,
};
use crate::ode::ExpandableStatefulODE;

/// The 8(5,3) Dormand-Prince integrator.
///
/// Holds the method-specific Butcher tableau and error estimation; the
/// adaptive integration loop is provided by
/// [`EmbeddedRungeKuttaIntegrator`].
pub struct DormandPrince853Integrator {
    control: IntegratorControl,
    c: Vec<f64>,
    a: Vec<Vec<f64>>,
    b: Vec<f64>,
}

impl DormandPrince853Integrator {
    /// Build an eighth order Dormand-Prince integrator with scalar tolerances.
    pub fn new(
        min_step: f64,
        max_step: f64,
        scal_absolute_tolerance: f64,
        scal_relative_tolerance: f64,
    ) -> Self {
        Self {
            control: IntegratorControl::new(
                min_step,
                max_step,
                Tolerances::Scalar {
                    absolute: scal_absolute_tolerance,
                    relative: scal_relative_tolerance,
                },
            ),
            c: STATIC_C.to_vec(),
            a: STATIC_A.iter().map(|r| r.to_vec()).collect(),
            b: STATIC_B.to_vec(),
        }
    }

    /// Build an eighth order Dormand-Prince integrator with vector tolerances.
    pub fn new_vec(
        min_step: f64,
        max_step: f64,
        vec_absolute_tolerance: Vec<f64>,
        vec_relative_tolerance: Vec<f64>,
    ) -> Self {
        Self {
            control: IntegratorControl::new(
                min_step,
                max_step,
                Tolerances::Vector {
                    absolute: vec_absolute_tolerance,
                    relative: vec_relative_tolerance,
                },
            ),
            c: STATIC_C.to_vec(),
            a: STATIC_A.iter().map(|r| r.to_vec()).collect(),
            b: STATIC_B.to_vec(),
        }
    }

    /// Whether this is an FSAL method (first same as last).
    pub fn is_fsal(&self) -> bool {
        true
    }

    /// Number of stages in the Butcher tableau (13, with FSAL).
    pub fn stages(&self) -> usize {
        13
    }

    /// Compute one integration step using the Butcher tableau.
    ///
    /// Evaluates the 13 stages (k1..k13, with k1 = f(t0, y0)) and returns the
    /// high-order (8th order) solution `y1`. On return `y_dot_k` holds all
    /// stages, indexed `[stage][dimension]`, for error estimation and
    /// interpolation. `y_dot_k` must have 13 rows of length `dim`.
    pub fn rk_step(
        &self,
        equations: &dyn FirstOrderDifferentialEquations,
        t0: f64,
        y0: &[f64],
        h: f64,
        y_dot_k: &mut [Vec<f64>],
    ) -> Vec<f64> {
        let dim = y0.len();
        let mut y1 = vec![0.0; dim];
        let mut y_stage = vec![0.0; dim];

        // k1 = f(t0, y0)
        equations.compute_derivatives(t0, y0, &mut y_dot_k[0]);

        // Rows of STATIC_A produce stages k2..k13 (indices 1..=12).
        for (row_idx, row) in STATIC_A.iter().enumerate() {
            let stage_idx = row_idx + 1;
            for j in 0..dim {
                y_stage[j] = y0[j];
                for (i, &a) in row.iter().enumerate() {
                    if a != 0.0 {
                        y_stage[j] += h * a * y_dot_k[i][j];
                    }
                }
            }
            let t_stage = t0 + h * STATIC_C[row_idx];
            equations.compute_derivatives(t_stage, &y_stage, &mut y_dot_k[stage_idx]);
        }

        // High-order propagation with the b weights (b[12] = 0, FSAL stage).
        for j in 0..dim {
            let mut sum = y0[j];
            for i in 0..13 {
                sum += h * STATIC_B[i] * y_dot_k[i][j];
            }
            y1[j] = sum;
        }

        y1
    }
}

impl HasControl for DormandPrince853Integrator {
    fn control(&self) -> &IntegratorControl {
        &self.control
    }
    fn control_mut(&mut self) -> &mut IntegratorControl {
        &mut self.control
    }
    fn method_name(&self) -> &str {
        METHOD_NAME
    }
}

impl EmbeddedRungeKuttaIntegrator for DormandPrince853Integrator {
    type Interpolator = DormandPrince853StepInterpolator;

    fn fsal(&self) -> bool {
        true
    }
    fn c(&self) -> &[f64] {
        &self.c
    }
    fn a(&self) -> &[Vec<f64>] {
        &self.a
    }
    fn b(&self) -> &[f64] {
        &self.b
    }
    fn order(&self) -> usize {
        8
    }
    fn prototype(&self) -> DormandPrince853StepInterpolator {
        DormandPrince853StepInterpolator::new()
    }

    /// Estimate the normalized error of a step.
    fn estimate_error(&self, y_dot_k: &[Vec<f64>], y0: &[f64], y1: &[f64], h: f64) -> f64 {
        let dim = y0.len();
        let mut error1 = 0.0;
        let mut error2 = 0.0;

        for j in 0..dim {
            let err_sum1 = E1_01 * y_dot_k[0][j]
                + E1_06 * y_dot_k[5][j]
                + E1_07 * y_dot_k[6][j]
                + E1_08 * y_dot_k[7][j]
                + E1_09 * y_dot_k[8][j]
                + E1_10 * y_dot_k[9][j]
                + E1_11 * y_dot_k[10][j]
                + E1_12 * y_dot_k[11][j];
            let err_sum2 = E2_01 * y_dot_k[0][j]
                + E2_06 * y_dot_k[5][j]
                + E2_07 * y_dot_k[6][j]
                + E2_08 * y_dot_k[7][j]
                + E2_09 * y_dot_k[8][j]
                + E2_10 * y_dot_k[9][j]
                + E2_11 * y_dot_k[10][j]
                + E2_12 * y_dot_k[11][j];

            let y_scale = y0[j].abs().max(y1[j].abs());
            let tol = match &self.control.tolerances {
                Tolerances::Scalar { absolute, relative } => {
                    absolute + relative * y_scale
                }
                Tolerances::Vector {
                    absolute,
                    relative,
                } => absolute[j] + relative[j] * y_scale,
            };
            let ratio1 = err_sum1 / tol;
            error1 += ratio1 * ratio1;
            let ratio2 = err_sum2 / tol;
            error2 += ratio2 * ratio2;
        }

        let mut den = error1 + 0.01 * error2;
        if den <= 0.0 {
            den = 1.0;
        }

        h.abs() * error1 / (dim as f64 * den).sqrt()
    }
}

impl FirstOrderIntegrator for DormandPrince853Integrator {
    /// Integrate the differential equations up to the given time (IVP).
    ///
    /// Wraps the basic equations into an expandable stateful ODE, runs the
    /// embedded Runge-Kutta integration loop, and copies the final state
    /// back. Currently the loop stops at the interpolator base-class hook
    /// (`AbstractStepInterpolator` is not ported yet).
    fn integrate(
        &mut self,
        equations: &dyn FirstOrderDifferentialEquations,
        t0: f64,
        y0: &[f64],
        t: f64,
        y: &mut [f64],
    ) -> Result<f64, OdeError> {
        if y0.len() != equations.dimension() {
            return Err(OdeError::DimensionMismatch(format!(
                "y0 length {} != equations dimension {}",
                y0.len(),
                equations.dimension()
            )));
        }
        if y.len() != equations.dimension() {
            return Err(OdeError::DimensionMismatch(format!(
                "y length {} != equations dimension {}",
                y.len(),
                equations.dimension()
            )));
        }

        // prepare expandable stateful equations
        let mut expandable_ode = ExpandableStatefulODE::new(equations);
        expandable_ode.set_time(t0);
        expandable_ode.set_primary_state(y0)?;

        // perform integration
        EmbeddedRungeKuttaIntegrator::integrate(self, &mut expandable_ode, t)?;

        // extract results back from the stateful equations
        y.copy_from_slice(&expandable_ode.primary_state());
        Ok(expandable_ode.time())
    }
}

impl SecondOrderIntegrator for DormandPrince853Integrator {
    fn integrate(
        &mut self,
        equations: &dyn SecondOrderDifferentialEquations,
        t0: f64,
        y0: &[f64],
        y_dot0: &[f64],
        t: f64,
        y: &mut [f64],
        y_dot: &mut [f64],
    ) -> Result<(), OdeError> {
        crate::ode::second_order::integrate_second_order(
            self, equations, t0, y0, y_dot0, t, y, y_dot,
        )
    }
}
