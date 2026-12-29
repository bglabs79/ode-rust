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

//! Shared integrator base: the `AbstractIntegrator` state and operations,
//! flattened into free functions since Rust has no inheritance. Both the
//! fixed-step (`RungeKuttaIntegrator`) and embedded
//! (`EmbeddedRungeKuttaIntegrator`) families delegate to these functions.

use std::cell::Cell;
use std::rc::Rc;

use crate::analysis::solvers::{BisectionSolver, UnivariateSolver, DEFAULT_RELATIVE_ACCURACY};
use crate::ode::events::{EventHandler, EventState};
use crate::ode::sampling::{StepHandler, StepInterpolator};
use crate::ode::{ulp, ExpandableStatefulODE, OdeError, ODEIntegrator};

/// Tolerance mode: scalar (same for all state components) or vector
/// (per-component).
#[derive(Debug, Clone)]
pub enum Tolerances {
    Scalar { absolute: f64, relative: f64 },
    Vector { absolute: Vec<f64>, relative: Vec<f64> },
}

/// Integrator control state: the fields Java inherits from
/// `AbstractIntegrator`, plus the fields of `AdaptiveStepsizeIntegrator` and
/// `EmbeddedRungeKuttaIntegrator` (used by the embedded family only).
pub struct IntegratorControl {
    pub min_step: f64,
    pub max_step: f64,
    pub tolerances: Tolerances,
    /// User supplied initial step (-1 means automatic).
    pub initial_step: f64,
    /// Main set dimension (primary equations), set by `sanity_checks`.
    pub main_set_dimension: usize,
    pub step_start: f64,
    pub step_size: f64,
    pub is_last_step: bool,
    /// Whether a state or derivative reset was triggered by some event.
    pub reset_occurred: bool,
    /// Initialization indicator of events states.
    pub states_initialized: bool,
    /// Evaluations counters, shared with the step interpolator so that
    /// interpolation evaluations are counted as well.
    pub evaluations: Rc<Cell<i32>>,
    pub max_evaluations: Rc<Cell<i32>>,
    pub safety: f64,
    pub min_reduction: f64,
    pub max_growth: f64,
    pub step_handlers: Vec<Box<dyn StepHandler>>,
    pub event_states: Vec<EventState>,
}

impl IntegratorControl {
    /// Adaptive integrator control (AdaptiveStepsizeIntegrator /
    /// EmbeddedRungeKuttaIntegrator constructor).
    pub fn new(min_step: f64, max_step: f64, tolerances: Tolerances) -> Self {
        let min_step = min_step.abs();
        let max_step = max_step.abs();
        IntegratorControl {
            min_step,
            max_step,
            tolerances,
            initial_step: -1.0,
            main_set_dimension: 0,
            step_start: f64::NAN,
            step_size: (min_step * max_step).sqrt(),
            is_last_step: false,
            reset_occurred: false,
            states_initialized: false,
            evaluations: Rc::new(Cell::new(0)),
            max_evaluations: Rc::new(Cell::new(i32::MAX)),
            safety: 0.9,
            min_reduction: 0.2,
            max_growth: 10.0,
            step_handlers: Vec::new(),
            event_states: Vec::new(),
        }
    }

    /// Fixed-step integrator control (RungeKuttaIntegrator constructor).
    /// The adaptive fields are unused.
    pub fn new_fixed() -> Self {
        Self::new(
            0.0,
            0.0,
            Tolerances::Scalar {
                absolute: 0.0,
                relative: 0.0,
            },
        )
    }
}

/// `AbstractIntegrator::initIntegration`.
pub fn init_integration(
    control: &mut IntegratorControl,
    t0: f64,
    y0: &[f64],
    t: f64,
) -> Result<(), OdeError> {
    control.evaluations.set(0);

    for state in &mut control.event_states {
        state.handler_mut().init(t0, y0, t);
    }
    for handler in &mut control.step_handlers {
        handler.init(t0, y0, t);
    }

    control.states_initialized = false;
    Ok(())
}

/// `AbstractIntegrator::computeDerivatives`: compute the derivatives and
/// check the number of evaluations.
///
/// The `IntegerSequence.Incrementor` semantics are approximated by a plain
/// counter: the evaluation count is incremented first and an error is
/// returned when it exceeds the maximal count.
pub fn compute_derivatives(
    control: &mut IntegratorControl,
    equations: &mut ExpandableStatefulODE,
    t: f64,
    y: &[f64],
    y_dot: &mut [f64],
) -> Result<(), OdeError> {
    let count = control.evaluations.get() + 1;
    control.evaluations.set(count);
    if count > control.max_evaluations.get() {
        return Err(OdeError::MaxCountExceeded(format!(
            "maximum number of evaluations ({}) exceeded",
            control.max_evaluations.get()
        )));
    }
    equations.compute_derivatives(t, y, y_dot)
}

/// `AbstractIntegrator::sanityChecks`: check the integration span.
pub fn sanity_checks(equations: &ExpandableStatefulODE, t: f64) -> Result<(), OdeError> {
    let threshold = 1000.0 * ulp(equations.time().abs().max(t.abs()));
    let dt = (equations.time() - t).abs();
    if dt <= threshold {
        return Err(OdeError::NumberIsTooSmall(dt));
    }
    Ok(())
}

/// `AbstractIntegrator::acceptStep`: accept a step, triggering events and
/// step handlers. Returns the time at end of step.
pub fn accept_step<I: StepInterpolator>(
    control: &mut IntegratorControl,
    equations: &mut ExpandableStatefulODE,
    interpolator: &mut I,
    y: &mut [f64],
    y_dot: &mut [f64],
    t_end: f64,
) -> Result<f64, OdeError> {
    let mut previous_t = interpolator.global_previous_time();
    let current_t = interpolator.global_current_time();

    // initialize the events states if needed
    if !control.states_initialized {
        for state in &mut control.event_states {
            state.reinitialize_begin(interpolator, equations)?;
        }
        control.states_initialized = true;
    }

    // search for next events that may occur during the step
    let ordering_sign = if interpolator.is_forward() { 1.0 } else { -1.0 };
    let mut occurring_events: Vec<usize> = Vec::new();
    for index in 0..control.event_states.len() {
        if control.event_states[index].evaluate_step(interpolator, equations)? {
            // the event occurs during the current step
            occurring_events.push(index);
        }
    }
    occurring_events.sort_by(|&a, &b| {
        let ta = control.event_states[a].event_time();
        let tb = control.event_states[b].event_time();
        (ordering_sign * ta)
            .partial_cmp(&(ordering_sign * tb))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    while !occurring_events.is_empty() {
        // handle the chronologically first event
        let current = occurring_events.remove(0);

        // restrict the interpolator to the first part of the step, up to the event
        let event_t = control.event_states[current].event_time();
        interpolator.set_soft_previous_time(previous_t);
        interpolator.set_soft_current_time(event_t);

        // get state at event time
        interpolator.set_interpolated_time(event_t);
        let mut event_y_complete = vec![0.0; y.len()];
        let primary_mapper = *equations.primary_mapper();
        primary_mapper.insert_equation_data(
            interpolator.interpolated_state(equations)?,
            &mut event_y_complete,
        )?;
        let secondary_mappers = equations.secondary_mappers();
        for (index, secondary) in secondary_mappers.iter().enumerate() {
            secondary.insert_equation_data(
                interpolator.interpolated_secondary_state(index, equations)?,
                &mut event_y_complete,
            )?;
        }

        // advance all event states to current time
        for state in &mut control.event_states {
            state.step_accepted(event_t, &event_y_complete);
        }
        let any_stop = control.event_states.iter().any(|s| s.stop());
        control.is_last_step = control.is_last_step || any_stop;

        // handle the first part of the step, up to the event
        let is_last_step = control.is_last_step;
        for handler in &mut control.step_handlers {
            handler.handle_step(equations, interpolator, is_last_step)?;
        }

        if control.is_last_step {
            // the event asked to stop integration
            y.copy_from_slice(&event_y_complete);
            return Ok(event_t);
        }

        control.reset_occurred = false;
        let need_reset = control.event_states[current].reset(event_t, &mut event_y_complete);
        if need_reset {
            // some event handler has triggered changes that
            // invalidate the derivatives, we need to recompute them
            interpolator.set_interpolated_time(event_t);
            y.copy_from_slice(&event_y_complete);
            compute_derivatives(control, equations, event_t, y, y_dot)?;
            control.reset_occurred = true;
            return Ok(event_t);
        }

        // prepare handling of the remaining part of the step
        previous_t = event_t;
        interpolator.set_soft_previous_time(event_t);
        interpolator.set_soft_current_time(current_t);

        // check if the same event occurs again in the remaining part of the step
        if control.event_states[current].evaluate_step(interpolator, equations)? {
            // the event occurs during the current step
            occurring_events.push(current);
            occurring_events.sort_by(|&a, &b| {
                let ta = control.event_states[a].event_time();
                let tb = control.event_states[b].event_time();
                (ordering_sign * ta)
                    .partial_cmp(&(ordering_sign * tb))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }
    }

    // last part of the step, after the last event
    interpolator.set_interpolated_time(current_t);
    let mut current_y = vec![0.0; y.len()];
    let primary_mapper = *equations.primary_mapper();
    primary_mapper.insert_equation_data(
        interpolator.interpolated_state(equations)?,
        &mut current_y,
    )?;
    let secondary_mappers = equations.secondary_mappers();
    for (index, secondary) in secondary_mappers.iter().enumerate() {
        secondary.insert_equation_data(
            interpolator.interpolated_secondary_state(index, equations)?,
            &mut current_y,
        )?;
    }
    for state in &mut control.event_states {
        state.step_accepted(current_t, &current_y);
    }
    let any_stop = control.event_states.iter().any(|s| s.stop());
    control.is_last_step =
        control.is_last_step || any_stop || crate::ode::equals_with_ulp(current_t, t_end, 1);

    // handle the remaining part of the step, after all events if any
    let is_last_step = control.is_last_step;
    for handler in &mut control.step_handlers {
        handler.handle_step(equations, interpolator, is_last_step)?;
    }

    Ok(current_t)
}

/// Access to the integrator control state and method name. Implemented by
/// every integrator; provides a blanket [`ODEIntegrator`] implementation so
/// handler and evaluation management is written once.
pub trait HasControl {
    fn control(&self) -> &IntegratorControl;
    fn control_mut(&mut self) -> &mut IntegratorControl;
    fn method_name(&self) -> &str;
}

impl<T: HasControl> ODEIntegrator for T {
    fn name(&self) -> &str {
        self.method_name()
    }

    fn add_step_handler(&mut self, handler: Box<dyn StepHandler>) {
        self.control_mut().step_handlers.push(handler);
    }

    fn step_handlers(&self) -> &Vec<Box<dyn StepHandler>> {
        &self.control().step_handlers
    }

    fn clear_step_handlers(&mut self) {
        self.control_mut().step_handlers.clear();
    }

    fn add_event_handler(
        &mut self,
        handler: Box<dyn EventHandler>,
        max_check_interval: f64,
        convergence: f64,
        max_iteration_count: i32,
    ) {
        // a bisection solver stands in for the Java default
        // BracketingNthOrderBrentSolver (not ported)
        let solver = Box::new(BisectionSolver::new(
            convergence.abs(),
            DEFAULT_RELATIVE_ACCURACY,
        ));
        self.control_mut().event_states.push(EventState::new(
            handler,
            max_check_interval,
            convergence,
            max_iteration_count,
            solver,
        ));
    }

    fn add_event_handler_with_solver(
        &mut self,
        handler: Box<dyn EventHandler>,
        max_check_interval: f64,
        convergence: f64,
        max_iteration_count: i32,
        solver: Box<dyn UnivariateSolver>,
    ) {
        self.control_mut().event_states.push(EventState::new(
            handler,
            max_check_interval,
            convergence,
            max_iteration_count,
            solver,
        ));
    }

    fn event_handlers(&self) -> Vec<&dyn EventHandler> {
        self.control().event_states.iter().map(|s| s.handler()).collect()
    }

    fn clear_event_handlers(&mut self) {
        self.control_mut().event_states.clear();
    }

    fn current_step_start(&self) -> f64 {
        self.control().step_start
    }

    fn current_signed_stepsize(&self) -> f64 {
        self.control().step_size
    }

    fn set_max_evaluations(&mut self, max_evaluations: i32) {
        self.control().max_evaluations.set(if max_evaluations < 0 {
            i32::MAX
        } else {
            max_evaluations
        });
    }

    fn max_evaluations(&self) -> i32 {
        self.control().max_evaluations.get()
    }

    fn evaluations(&self) -> i32 {
        self.control().evaluations.get()
    }
}
