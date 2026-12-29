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

//! Common part of all fixed step Runge-Kutta integrators for Ordinary
//! Differential Equations.
//!
//! These are explicit Runge-Kutta methods with a single set of propagation
//! weights (no error estimation). The `AbstractIntegrator` operations are
//! delegated to the shared functions in [`crate::ode::integrator`].

use std::cell::RefCell;
use std::rc::Rc;

use crate::ode::integrator::{self, HasControl};
use crate::ode::sampling::StepInterpolator;
use crate::ode::{ExpandableStatefulODE, FirstOrderDifferentialEquations, OdeError};

/// Common part of all fixed step Runge-Kutta integrators.
pub trait RungeKuttaIntegrator: HasControl {
    type Interpolator: StepInterpolator;

    /// Time steps from the Butcher array (without the first zero).
    fn c(&self) -> &[f64];
    /// Internal weights from the Butcher array (without the first empty row).
    fn a(&self) -> &[Vec<f64>];
    /// Propagation weights for the method from the Butcher array.
    fn b(&self) -> &[f64];
    /// A fresh, uninitialized step interpolator (the Java prototype copy).
    fn prototype(&self) -> Self::Interpolator;
    /// Integration step (absolute value).
    fn step(&self) -> f64;

    // ---- AbstractIntegrator operations (shared) ----

    fn sanity_checks(
        &mut self,
        equations: &ExpandableStatefulODE,
        t: f64,
    ) -> Result<(), OdeError> {
        integrator::sanity_checks(equations, t)
    }

    fn init_integration(&mut self, t0: f64, y0: &[f64], t: f64) -> Result<(), OdeError> {
        integrator::init_integration(self.control_mut(), t0, y0, t)
    }

    fn compute_derivatives(
        &mut self,
        equations: &mut ExpandableStatefulODE,
        t: f64,
        y: &[f64],
        y_dot: &mut [f64],
    ) -> Result<(), OdeError> {
        integrator::compute_derivatives(self.control_mut(), equations, t, y, y_dot)
    }

    fn accept_step(
        &mut self,
        equations: &mut ExpandableStatefulODE,
        interpolator: &mut Self::Interpolator,
        y: &mut [f64],
        y_dot: &mut [f64],
        t_end: f64,
    ) -> Result<f64, OdeError> {
        integrator::accept_step(self.control_mut(), equations, interpolator, y, y_dot, t_end)
    }

    /// Integrate the equations up to the given time with the fixed step.
    fn integrate(
        &mut self,
        equations: &mut ExpandableStatefulODE,
        t: f64,
    ) -> Result<(), OdeError> {
        self.sanity_checks(equations, t)?;
        let forward = t > equations.time();

        // create some internal working arrays
        let y0 = equations.complete_state()?;
        let mut y = y0.clone();
        let stages = self.c().len() + 1;
        let dim = y.len();
        let y_dot_k = Rc::new(RefCell::new(vec![vec![0.0; dim]; stages]));
        let mut y_tmp = y0.clone();
        let mut y_dot_tmp = vec![0.0; dim];

        // set up an interpolator sharing the integrator arrays
        let mut interpolator = self.prototype();
        interpolator.reinitialize(
            &y_tmp,
            Rc::clone(&y_dot_k),
            forward,
            *equations.primary_mapper(),
            &equations.secondary_mappers(),
            Rc::clone(&self.control().evaluations),
            Rc::clone(&self.control().max_evaluations),
        );
        interpolator.store_time(equations.time());

        // set up integration control objects
        let step = self.step();
        self.control_mut().step_start = equations.time();
        {
            let control = self.control_mut();
            if forward {
                if control.step_start + step >= t {
                    control.step_size = t - control.step_start;
                } else {
                    control.step_size = step;
                }
            } else if control.step_start - step <= t {
                control.step_size = t - control.step_start;
            } else {
                control.step_size = -step;
            }
        }
        let t0 = equations.time();
        self.init_integration(t0, &y0, t)?;

        // main integration loop
        self.control_mut().is_last_step = false;
        loop {
            interpolator.shift();

            let step_start = self.control().step_start;
            let step_size = self.control().step_size;

            // first stage
            self.compute_derivatives(equations, step_start, &y, &mut y_dot_k.borrow_mut()[0])?;

            // next stages
            for k in 1..stages {
                {
                    let yk = y_dot_k.borrow();
                    let a_row = &self.a()[k - 1];
                    for j in 0..dim {
                        let mut sum = a_row[0] * yk[0][j];
                        for l in 1..k {
                            sum += a_row[l] * yk[l][j];
                        }
                        y_tmp[j] = y[j] + step_size * sum;
                    }
                }
                let t_stage = step_start + self.c()[k - 1] * step_size;
                self.compute_derivatives(
                    equations,
                    t_stage,
                    &y_tmp,
                    &mut y_dot_k.borrow_mut()[k],
                )?;
            }

            // estimate the state at the end of the step
            {
                let yk = y_dot_k.borrow();
                let b = self.b();
                for j in 0..dim {
                    let mut sum = b[0] * yk[0][j];
                    for l in 1..stages {
                        sum += b[l] * yk[l][j];
                    }
                    y_tmp[j] = y[j] + step_size * sum;
                }
            }

            // discrete events handling
            interpolator.set_current_state(&y_tmp);
            interpolator.store_time(step_start + step_size);
            y.copy_from_slice(&y_tmp);
            y_dot_tmp.copy_from_slice(&y_dot_k.borrow()[stages - 1]);
            let accepted_start =
                self.accept_step(equations, &mut interpolator, &mut y, &mut y_dot_tmp, t)?;
            self.control_mut().step_start = accepted_start;

            if !self.control().is_last_step {
                // prepare next step (the interpolator current state already
                // holds the work array, as the Java shared array does)
                interpolator.store_time(self.control().step_start);

                // stepsize control for next step
                let step_start = self.control().step_start;
                let step_size = self.control().step_size;
                let next_t = step_start + step_size;
                let next_is_last = if forward { next_t >= t } else { next_t <= t };
                if next_is_last {
                    self.control_mut().step_size = t - step_start;
                }
            }

            if self.control().is_last_step {
                break;
            }
        }

        // dispatch results
        equations.set_time(self.control().step_start);
        equations.set_complete_state(&y)?;

        self.control_mut().step_start = f64::NAN;
        self.control_mut().step_size = f64::NAN;
        Ok(())
    }

    /// Fast computation of a single step of ODE integration.
    ///
    /// Intended for the limited use case of very fast computation of only one
    /// step without any of the rich features of general integrators (no step
    /// handlers, no events, no interpolators, no error control, no evaluation
    /// count, no sanity checks). It ignores the step set at construction time
    /// and uses a single step to go from `t0` to `t`.
    fn single_step(
        &self,
        equations: &dyn FirstOrderDifferentialEquations,
        t0: f64,
        y0: &[f64],
        t: f64,
    ) -> Vec<f64> {
        // create some internal working arrays
        let mut y = y0.to_vec();
        let stages = self.c().len() + 1;
        let dim = y.len();
        let mut y_dot_k = vec![vec![0.0; dim]; stages];
        let mut y_tmp = y0.to_vec();

        // first stage
        let h = t - t0;
        equations.compute_derivatives(t0, &y, &mut y_dot_k[0]);

        // next stages
        for k in 1..stages {
            for j in 0..dim {
                let mut sum = self.a()[k - 1][0] * y_dot_k[0][j];
                for l in 1..k {
                    sum += self.a()[k - 1][l] * y_dot_k[l][j];
                }
                y_tmp[j] = y[j] + h * sum;
            }
            equations.compute_derivatives(t0 + self.c()[k - 1] * h, &y_tmp, &mut y_dot_k[k]);
        }

        // estimate the state at the end of the step
        for j in 0..dim {
            let mut sum = self.b()[0] * y_dot_k[0][j];
            for l in 1..stages {
                sum += self.b()[l] * y_dot_k[l][j];
            }
            y[j] += h * sum;
        }

        y
    }
}
