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

//! Classical fourth-order Runge-Kutta integrator (fixed-step family).
//!
//! This is an explicit Runge-Kutta method with the following Butcher array:
//! ```text
//!    0  |  0    0    0    0
//!   1/2 | 1/2   0    0    0
//!   1/2 |  0   1/2   0    0
//!    1  |  0    0    1    0
//!       |--------------------
//!       | 1/6  1/3  1/3  1/6
//! ```

use crate::ode::integrator::{HasControl, IntegratorControl};
use crate::ode::nonstiff::rk_interpolator::{InterpolatorHooks, RkInterpolatorState};
use crate::ode::nonstiff::runge_kutta::RungeKuttaIntegrator;
use crate::ode::{
    ExpandableStatefulODE, FirstOrderDifferentialEquations, FirstOrderIntegrator, OdeError,
    SecondOrderDifferentialEquations, SecondOrderIntegrator,
};

/// Integrator method name.
pub const METHOD_NAME: &str = "classical Runge-Kutta";

/// Time steps Butcher array (without the first zero).
pub static STATIC_C: [f64; 3] = [1.0 / 2.0, 1.0 / 2.0, 1.0];

/// Internal weights Butcher array (without the first empty row).
pub static STATIC_A: [[f64; 3]; 3] = [
    [1.0 / 2.0, 0.0, 0.0],
    [0.0, 1.0 / 2.0, 0.0],
    [0.0, 0.0, 1.0],
];

/// Propagation weights Butcher array.
pub static STATIC_B: [f64; 4] = [1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0];

/// Classical fourth-order Runge-Kutta integrator.
pub struct ClassicalRungeKuttaIntegrator {
    control: IntegratorControl,
    c: Vec<f64>,
    a: Vec<Vec<f64>>,
    b: Vec<f64>,
    /// Integration step (absolute value).
    pub step: f64,
}

impl ClassicalRungeKuttaIntegrator {
    /// Build a fourth-order Runge-Kutta integrator with the given step.
    pub fn new(step: f64) -> Self {
        ClassicalRungeKuttaIntegrator {
            control: IntegratorControl::new_fixed(),
            c: STATIC_C.to_vec(),
            a: STATIC_A.iter().map(|r| r.to_vec()).collect(),
            b: STATIC_B.to_vec(),
            step: step.abs(),
        }
    }

    /// The order of the method (4).
    pub fn order(&self) -> usize {
        4
    }

    /// Number of stages (4).
    pub fn stages(&self) -> usize {
        4
    }

    /// Internal weights rows of the Butcher array (without the first empty
    /// row).
    pub fn a_rows(&self) -> &[[f64; 3]] {
        &STATIC_A
    }
}

impl HasControl for ClassicalRungeKuttaIntegrator {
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

impl RungeKuttaIntegrator for ClassicalRungeKuttaIntegrator {
    type Interpolator = ClassicalRungeKuttaStepInterpolator;

    fn c(&self) -> &[f64] {
        &self.c
    }
    fn a(&self) -> &[Vec<f64>] {
        &self.a
    }
    fn b(&self) -> &[f64] {
        &self.b
    }
    fn prototype(&self) -> ClassicalRungeKuttaStepInterpolator {
        ClassicalRungeKuttaStepInterpolator::new()
    }
    fn step(&self) -> f64 {
        self.step
    }
}

impl FirstOrderIntegrator for ClassicalRungeKuttaIntegrator {
    /// Integrate the differential equations up to the given time (IVP).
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
        RungeKuttaIntegrator::integrate(self, &mut expandable_ode, t)?;

        // extract results back from the stateful equations
        y.copy_from_slice(&expandable_ode.primary_state());
        Ok(expandable_ode.time())
    }
}

/// Step interpolator for the classical fourth order Runge-Kutta integrator.
///
/// The interpolation equation is consistent with the integration scheme.
/// With reference point at step start:
/// ```text
/// y(t_n + theta h) = y(t_n) + theta (h/6) [ (6 - 9 theta + 4 theta^2) y'1
///          + (6 theta - 4 theta^2) (y'2 + y'3) + (-3 theta + 4 theta^2) y'4 ]
/// ```
/// and with reference point at step end:
/// ```text
/// y(t_n + theta h) = y(t_n + h) + (1 - theta) (h/6) [ (-4 theta^2 + 5 theta - 1) y'1
///          + (4 theta^2 - 2 theta - 2) (y'2 + y'3) - (4 theta^2 + theta + 1) y'4 ]
/// ```
/// where theta belongs to [0, 1] and y'1 to y'4 are the four derivative
/// evaluations already computed during the step. No extra evaluations are
/// needed (`doFinalize` does nothing).
pub struct ClassicalRungeKuttaStepInterpolator {
    pub state: RkInterpolatorState,
}

impl ClassicalRungeKuttaStepInterpolator {
    /// Build an instance that is not usable yet; `reinitialize` must be
    /// called before use (the Java prototype design pattern).
    pub fn new() -> Self {
        ClassicalRungeKuttaStepInterpolator {
            state: RkInterpolatorState::new(),
        }
    }
}

impl InterpolatorHooks for ClassicalRungeKuttaStepInterpolator {
    fn state(&self) -> &RkInterpolatorState {
        &self.state
    }
    fn state_mut(&mut self) -> &mut RkInterpolatorState {
        &mut self.state
    }

    fn compute_interpolated_state_and_derivatives(
        &mut self,
        _equations: &mut ExpandableStatefulODE,
        theta: f64,
        one_minus_theta_h: f64,
    ) -> Result<(), OdeError> {
        let one_minus_theta = 1.0 - theta;
        let one_minus2_theta = 1.0 - 2.0 * theta;
        let coeff_dot1 = one_minus_theta * one_minus2_theta;
        let coeff_dot23 = 2.0 * theta * one_minus_theta;
        let coeff_dot4 = -theta * one_minus2_theta;

        let dim = self.state.interpolated_state.len();
        let yk = self.state.y_dot_k.borrow();

        if self.state.previous_state.is_some() && theta <= 0.5 {
            let previous = self.state.previous_state.clone().unwrap();
            let four_theta2 = 4.0 * theta * theta;
            let s = theta * self.state.h / 6.0;
            let coeff1 = s * (6.0 - 9.0 * theta + four_theta2);
            let coeff23 = s * (6.0 * theta - four_theta2);
            let coeff4 = s * (-3.0 * theta + four_theta2);
            for i in 0..dim {
                let y_dot1 = yk[0][i];
                let y_dot23 = yk[1][i] + yk[2][i];
                let y_dot4 = yk[3][i];
                self.state.interpolated_state[i] =
                    previous[i] + coeff1 * y_dot1 + coeff23 * y_dot23 + coeff4 * y_dot4;
                self.state.interpolated_derivatives[i] =
                    coeff_dot1 * y_dot1 + coeff_dot23 * y_dot23 + coeff_dot4 * y_dot4;
            }
        } else {
            let current = self.state.current_state.clone();
            let four_theta = 4.0 * theta;
            let s = one_minus_theta_h / 6.0;
            let coeff1 = s * ((-four_theta + 5.0) * theta - 1.0);
            let coeff23 = s * ((four_theta - 2.0) * theta - 2.0);
            let coeff4 = s * ((-four_theta - 1.0) * theta - 1.0);
            for i in 0..dim {
                let y_dot1 = yk[0][i];
                let y_dot23 = yk[1][i] + yk[2][i];
                let y_dot4 = yk[3][i];
                self.state.interpolated_state[i] =
                    current[i] + coeff1 * y_dot1 + coeff23 * y_dot23 + coeff4 * y_dot4;
                self.state.interpolated_derivatives[i] =
                    coeff_dot1 * y_dot1 + coeff_dot23 * y_dot23 + coeff_dot4 * y_dot4;
            }
        }
        Ok(())
    }

    fn deep_copy(&self) -> Self {
        ClassicalRungeKuttaStepInterpolator {
            state: self.state.deep_copy(),
        }
    }
}

impl SecondOrderIntegrator for ClassicalRungeKuttaIntegrator {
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
