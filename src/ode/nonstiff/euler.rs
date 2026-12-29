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

use crate::ode::integrator::{HasControl, IntegratorControl};
use crate::ode::nonstiff::rk_interpolator::{InterpolatorHooks, RkInterpolatorState};
use crate::ode::nonstiff::runge_kutta::RungeKuttaIntegrator;
use crate::ode::{
    ExpandableStatefulODE, FirstOrderDifferentialEquations, FirstOrderIntegrator, OdeError,
    SecondOrderDifferentialEquations, SecondOrderIntegrator,
};

pub const METHOD_NAME: &str = "Euler";

pub static STATIC_C: [f64; 0] = [];
pub static STATIC_A: [[f64; 0]; 0] = [];
pub static STATIC_B: [f64; 1] = [1.0];

pub struct EulerIntegrator {
    control: IntegratorControl,
    c: Vec<f64>,
    a: Vec<Vec<f64>>,
    b: Vec<f64>,
    pub step: f64,
}

impl EulerIntegrator {
    pub fn new(step: f64) -> Self {
        Self {
            control: IntegratorControl::new_fixed(),
            c: STATIC_C.to_vec(),
            a: STATIC_A.iter().map(|row| row.to_vec()).collect(),
            b: STATIC_B.to_vec(),
            step: step.abs(),
        }
    }

    pub fn order(&self) -> usize {
        1
    }

    pub fn stages(&self) -> usize {
        1
    }

    pub fn a_rows(&self) -> &[[f64; 0]] {
        &STATIC_A
    }
}

impl HasControl for EulerIntegrator {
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

impl RungeKuttaIntegrator for EulerIntegrator {
    type Interpolator = EulerStepInterpolator;

    fn c(&self) -> &[f64] {
        &self.c
    }

    fn a(&self) -> &[Vec<f64>] {
        &self.a
    }

    fn b(&self) -> &[f64] {
        &self.b
    }

    fn prototype(&self) -> EulerStepInterpolator {
        EulerStepInterpolator::new()
    }

    fn step(&self) -> f64 {
        self.step
    }
}

impl FirstOrderIntegrator for EulerIntegrator {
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

        let mut expandable_ode = ExpandableStatefulODE::new(equations);
        expandable_ode.set_time(t0);
        expandable_ode.set_primary_state(y0)?;
        RungeKuttaIntegrator::integrate(self, &mut expandable_ode, t)?;
        y.copy_from_slice(&expandable_ode.primary_state());
        Ok(expandable_ode.time())
    }
}

impl SecondOrderIntegrator for EulerIntegrator {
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

pub struct EulerStepInterpolator {
    pub state: RkInterpolatorState,
}

impl EulerStepInterpolator {
    pub fn new() -> Self {
        Self {
            state: RkInterpolatorState::new(),
        }
    }
}

impl InterpolatorHooks for EulerStepInterpolator {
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
        let dim = self.state.interpolated_state.len();
        let yk = self.state.y_dot_k.borrow();

        if self.state.previous_state.is_some() && theta <= 0.5 {
            let previous = self.state.previous_state.clone().unwrap();
            for i in 0..dim {
                self.state.interpolated_state[i] = previous[i] + theta * self.state.h * yk[0][i];
                self.state.interpolated_derivatives[i] = yk[0][i];
            }
        } else {
            let current = self.state.current_state.clone();
            for i in 0..dim {
                self.state.interpolated_state[i] = current[i] - one_minus_theta_h * yk[0][i];
                self.state.interpolated_derivatives[i] = yk[0][i];
            }
        }
        Ok(())
    }

    fn deep_copy(&self) -> Self {
        Self {
            state: self.state.deep_copy(),
        }
    }
}
