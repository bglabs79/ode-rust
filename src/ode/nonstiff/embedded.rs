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

//! Common part of all embedded Runge-Kutta integrators for Ordinary
//! Differential Equations.
//!
//! These are embedded explicit Runge-Kutta methods with two sets of
//! coefficients allowing to estimate the error. Some methods are qualified
//! as *fsal* (first same as last) methods: the last evaluation of the
//! derivatives in one step is the same as the first in the next step, so the
//! cost is really s-1 evaluations despite the method still having s stages.
//!
//! The Java class hierarchy (`AbstractIntegrator` ->
//! `AdaptiveStepsizeIntegrator` -> `EmbeddedRungeKuttaIntegrator`) is
//! flattened into this single trait, since Rust has no inheritance. The
//! equations object is passed explicitly to the methods instead of being
//! stored (`setEquations`).

use std::cell::RefCell;
use std::rc::Rc;

use crate::ode::integrator::{self, HasControl, Tolerances};
use crate::ode::sampling::StepInterpolator;
use crate::ode::{ExpandableStatefulODE, OdeError};

/// Common part of all embedded Runge-Kutta integrators.
///
/// The method-specific parts (Butcher arrays, order, error estimation,
/// interpolator prototype) are required; everything else is provided.
pub trait EmbeddedRungeKuttaIntegrator: HasControl {
    type Interpolator: StepInterpolator;

    /// Whether this is an *fsal* method.
    fn fsal(&self) -> bool;
    /// Time steps from the Butcher array (without the first zero).
    fn c(&self) -> &[f64];
    /// Internal weights from the Butcher array (without the first empty row).
    fn a(&self) -> &[Vec<f64>];
    /// External weights for the high order method from the Butcher array.
    fn b(&self) -> &[f64];
    /// Order of the method.
    fn order(&self) -> usize;
    /// Compute the error ratio; greater than 1 if the step should be rejected.
    fn estimate_error(&self, y_dot_k: &[Vec<f64>], y0: &[f64], y1: &[f64], h: f64) -> f64;
    /// A fresh, uninitialized step interpolator (the Java prototype copy).
    fn prototype(&self) -> Self::Interpolator;

    // ---- AbstractIntegrator operations ----

    /// `AbstractIntegrator::initIntegration`.
    fn init_integration(&mut self, t0: f64, y0: &[f64], t: f64) -> Result<(), OdeError> {
        integrator::init_integration(self.control_mut(), t0, y0, t)
    }

    /// `AbstractIntegrator::computeDerivatives`.
    fn compute_derivatives(
        &mut self,
        equations: &mut ExpandableStatefulODE,
        t: f64,
        y: &[f64],
        y_dot: &mut [f64],
    ) -> Result<(), OdeError> {
        integrator::compute_derivatives(self.control_mut(), equations, t, y, y_dot)
    }

    /// Check the integration span (AbstractIntegrator) and the tolerances
    /// dimensions (AdaptiveStepsizeIntegrator).
    fn sanity_checks(
        &mut self,
        equations: &ExpandableStatefulODE,
        t: f64,
    ) -> Result<(), OdeError> {
        integrator::sanity_checks(equations, t)?;

        let main_set_dimension = equations.primary_mapper().dimension();
        self.control_mut().main_set_dimension = main_set_dimension;

        if let Tolerances::Vector { absolute, .. } = &self.control().tolerances {
            if absolute.len() != main_set_dimension {
                return Err(OdeError::DimensionMismatch(format!(
                    "main set dimension {} != absolute tolerance length {}",
                    main_set_dimension,
                    absolute.len()
                )));
            }
        }
        if let Tolerances::Vector { relative, .. } = &self.control().tolerances {
            if relative.len() != main_set_dimension {
                return Err(OdeError::DimensionMismatch(format!(
                    "main set dimension {} != relative tolerance length {}",
                    main_set_dimension,
                    relative.len()
                )));
            }
        }
        Ok(())
    }

    /// Reset internal state to dummy values.
    fn reset_internal_state(&mut self) {
        let step_size = (self.control().min_step * self.control().max_step).sqrt();
        let control = self.control_mut();
        control.step_start = f64::NAN;
        control.step_size = step_size;
    }

    /// `AbstractIntegrator::acceptStep`: accept a step, triggering events
    /// and step handlers. Returns the time at end of step.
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

    // ---- AdaptiveStepsizeIntegrator operations ----

    /// Set the adaptive step size control parameters (scalar tolerances).
    /// Also resets the initial step so it is computed automatically.
    fn set_step_size_control(
        &mut self,
        minimal_step: f64,
        maximal_step: f64,
        absolute_tolerance: f64,
        relative_tolerance: f64,
    ) {
        let control = self.control_mut();
        control.min_step = minimal_step.abs();
        control.max_step = maximal_step.abs();
        control.initial_step = -1.0;
        control.tolerances = Tolerances::Scalar {
            absolute: absolute_tolerance,
            relative: relative_tolerance,
        };
    }

    /// Set the adaptive step size control parameters (vector tolerances).
    fn set_step_size_control_vec(
        &mut self,
        minimal_step: f64,
        maximal_step: f64,
        absolute_tolerance: &[f64],
        relative_tolerance: &[f64],
    ) {
        let control = self.control_mut();
        control.min_step = minimal_step.abs();
        control.max_step = maximal_step.abs();
        control.initial_step = -1.0;
        control.tolerances = Tolerances::Vector {
            absolute: absolute_tolerance.to_vec(),
            relative: relative_tolerance.to_vec(),
        };
    }

    /// Set the initial step size. Values outside of the min/max step
    /// interval are ignored (automatic initial step).
    fn set_initial_step_size(&mut self, initial_step_size: f64) {
        let control = self.control_mut();
        if initial_step_size < control.min_step || initial_step_size > control.max_step {
            control.initial_step = -1.0;
        } else {
            control.initial_step = initial_step_size;
        }
    }

    fn min_step(&self) -> f64 {
        self.control().min_step
    }
    fn max_step(&self) -> f64 {
        self.control().max_step
    }

    /// Initialize the integration step: user supplied value if valid,
    /// otherwise the automatic heuristic based on an Euler step.
    fn initialize_step(
        &mut self,
        equations: &mut ExpandableStatefulODE,
        forward: bool,
        order: usize,
        scale: &[f64],
        t0: f64,
        y0: &[f64],
        y_dot0: &[f64],
        y1: &mut [f64],
        y_dot1: &mut [f64],
    ) -> Result<f64, OdeError> {
        if self.control().initial_step > 0.0 {
            // use the user provided value
            return Ok(if forward {
                self.control().initial_step
            } else {
                -self.control().initial_step
            });
        }

        // very rough first guess: h = 0.01 * ||y/scale|| / ||y'/scale||
        let mut y_on_scale2 = 0.0;
        let mut y_dot_on_scale2 = 0.0;
        for j in 0..scale.len() {
            let ratio = y0[j] / scale[j];
            y_on_scale2 += ratio * ratio;
            let ratio = y_dot0[j] / scale[j];
            y_dot_on_scale2 += ratio * ratio;
        }

        let mut h = if y_on_scale2 < 1.0e-10 || y_dot_on_scale2 < 1.0e-10 {
            1.0e-6
        } else {
            0.01 * (y_on_scale2 / y_dot_on_scale2).sqrt()
        };
        if !forward {
            h = -h;
        }

        // perform an Euler step using the preceding rough guess
        for j in 0..y0.len() {
            y1[j] = y0[j] + h * y_dot0[j];
        }
        self.compute_derivatives(equations, t0 + h, y1, y_dot1)?;

        // estimate the second derivative of the solution
        let mut y_ddot_on_scale = 0.0;
        for j in 0..scale.len() {
            let ratio = (y_dot1[j] - y_dot0[j]) / scale[j];
            y_ddot_on_scale += ratio * ratio;
        }
        y_ddot_on_scale = y_ddot_on_scale.sqrt() / h;

        // step size is computed such that
        // h^order * max(||y'/tol||, ||y''/tol||) = 0.01
        let max_inv2 = y_dot_on_scale2.sqrt().max(y_ddot_on_scale);
        let h1 = if max_inv2 < 1.0e-15 {
            (1.0e-6f64).max(0.001 * h.abs())
        } else {
            (0.01 / max_inv2).powf(1.0 / order as f64)
        };
        h = (100.0 * h.abs()).min(h1);
        h = h.max(1.0e-12 * t0.abs()); // avoids cancellation when computing t1 - t0
        if h < self.control().min_step {
            h = self.control().min_step;
        }
        if h > self.control().max_step {
            h = self.control().max_step;
        }
        if !forward {
            h = -h;
        }

        Ok(h)
    }

    /// Filter the integration step to the min/max step bounds.
    fn filter_step(&self, h: f64, forward: bool, accept_small: bool) -> Result<f64, OdeError> {
        let mut filtered_h = h;
        if h.abs() < self.control().min_step {
            if accept_small {
                filtered_h = if forward {
                    self.control().min_step
                } else {
                    -self.control().min_step
                };
            } else {
                return Err(OdeError::NumberIsTooSmall(h.abs()));
            }
        }

        if filtered_h > self.control().max_step {
            filtered_h = self.control().max_step;
        } else if filtered_h < -self.control().max_step {
            filtered_h = -self.control().max_step;
        }

        Ok(filtered_h)
    }

    // ---- Provided methods ----

    /// Stepsize control exponent: -1 / order.
    fn exp(&self) -> f64 {
        -1.0 / self.order() as f64
    }

    fn safety(&self) -> f64 {
        self.control().safety
    }
    fn set_safety(&mut self, safety: f64) {
        self.control_mut().safety = safety;
    }
    fn min_reduction(&self) -> f64 {
        self.control().min_reduction
    }
    fn set_min_reduction(&mut self, min_reduction: f64) {
        self.control_mut().min_reduction = min_reduction;
    }
    fn max_growth(&self) -> f64 {
        self.control().max_growth
    }
    fn set_max_growth(&mut self, max_growth: f64) {
        self.control_mut().max_growth = max_growth;
    }

    /// Integrate the equations up to the given time, using the adaptive
    /// embedded Runge-Kutta loop.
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
        let t0 = equations.time();
        self.control_mut().step_start = t0;
        let mut h_new = 0.0;
        let mut first_time = true;
        self.init_integration(t0, &y0, t)?;

        // main integration loop
        self.control_mut().is_last_step = false;
        loop {
            interpolator.shift();

            // iterate over step size, ensuring local normalized error is smaller than 1
            let mut error = 10.0;
            while error >= 1.0 {
                if first_time || !self.fsal() {
                    // first stage
                    let step_start = self.control().step_start;
                    self.compute_derivatives(
                        equations,
                        step_start,
                        &y,
                        &mut y_dot_k.borrow_mut()[0],
                    )?;
                }

                if first_time {
                    let scale: Vec<f64> = match &self.control().tolerances {
                        Tolerances::Scalar {
                            absolute,
                            relative,
                        } => (0..dim)
                            .map(|i| absolute + relative * y[i].abs())
                            .collect(),
                        Tolerances::Vector {
                            absolute,
                            relative,
                        } => (0..dim)
                            .map(|i| absolute[i] + relative[i] * y[i].abs())
                            .collect(),
                    };
                    let step_start = self.control().step_start;
                    let order = self.order();
                    let y_dot0 = y_dot_k.borrow()[0].clone();
                    h_new = self.initialize_step(
                        equations,
                        forward,
                        order,
                        &scale,
                        step_start,
                        &y,
                        &y_dot0,
                        &mut y_tmp,
                        &mut y_dot_k.borrow_mut()[1],
                    )?;
                    first_time = false;
                }

                {
                    let control = self.control_mut();
                    control.step_size = h_new;
                    if forward {
                        if control.step_start + control.step_size >= t {
                            control.step_size = t - control.step_start;
                        }
                    } else if control.step_start + control.step_size <= t {
                        control.step_size = t - control.step_start;
                    }
                }
                let step_size = self.control().step_size;
                let step_start = self.control().step_start;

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

                // estimate the error at the end of the step
                error = {
                    let yk = y_dot_k.borrow();
                    self.estimate_error(&yk, &y, &y_tmp, step_size)
                };
                if error >= 1.0 {
                    // reject the step and attempt to reduce error by stepsize control
                    let control = self.control();
                    let factor = control.max_growth.min(
                        control
                            .min_reduction
                            .max(self.safety() * error.powf(self.exp())),
                    );
                    h_new = self.filter_step(step_size * factor, forward, false)?;
                }
            }

            // local error is small enough: accept the step, trigger events and step handlers
            let step_start = self.control().step_start;
            let step_size = self.control().step_size;
            // sync the interpolator current state with the integrator work
            // array (Java shares the array by reference)
            interpolator.set_current_state(&y_tmp);
            interpolator.store_time(step_start + step_size);
            y.copy_from_slice(&y_tmp);
            y_dot_tmp.copy_from_slice(&y_dot_k.borrow()[stages - 1]);
            let accepted_start =
                self.accept_step(equations, &mut interpolator, &mut y, &mut y_dot_tmp, t)?;
            self.control_mut().step_start = accepted_start;
            y_tmp.copy_from_slice(&y);

            if !self.control().is_last_step {
                // prepare next step
                interpolator.set_current_state(&y_tmp);
                interpolator.store_time(self.control().step_start);

                if self.fsal() {
                    // save the last evaluation for the next step
                    y_dot_k.borrow_mut()[0].copy_from_slice(&y_dot_tmp);
                }

                // stepsize control for next step
                let control = self.control();
                let factor = control.max_growth.min(
                    control
                        .min_reduction
                        .max(self.safety() * error.powf(self.exp())),
                );
                let scaled_h = step_size * factor;
                let next_t = self.control().step_start + scaled_h;
                let next_is_last = if forward { next_t >= t } else { next_t <= t };
                h_new = self.filter_step(scaled_h, forward, next_is_last)?;

                let filtered_next_t = self.control().step_start + h_new;
                let filtered_next_is_last = if forward {
                    filtered_next_t >= t
                } else {
                    filtered_next_t <= t
                };
                if filtered_next_is_last {
                    h_new = t - self.control().step_start;
                }
            }

            if self.control().is_last_step {
                break;
            }
        }

        // dispatch results
        equations.set_time(self.control().step_start);
        equations.set_complete_state(&y)?;

        self.reset_internal_state();
        Ok(())
    }
}
