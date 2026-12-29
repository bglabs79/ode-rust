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

use crate::analysis::solvers::{AllowedSolution, UnivariateSolver};
use crate::ode::sampling::StepInterpolator;
use crate::ode::{ExpandableStatefulODE, OdeError};

/// Actions to be performed when an event occurs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// Stop indicator: stop integration after the event ending the current step.
    Stop,
    /// Reset state indicator: continue with a new state vector (retrieved via `reset_state`).
    ResetState,
    /// Reset derivatives indicator: continue with recomputed derivatives.
    ResetDerivatives,
    /// Continue indicator: continue integration without specific action.
    Continue,
}

/// A handler for discrete events triggered during ODE integration.
///
/// Events occur when a `g` switching function changes sign. The integrator
/// reduces the step size to place the event exactly at a step boundary.
pub trait EventHandler {
    /// Initialize event handler at the start of an ODE integration.
    fn init(&mut self, t0: f64, y0: &[f64], t: f64);

    /// Compute the value of the switching function.
    ///
    /// Once an event has occurred, the sign of the switching function at the
    /// start of the next step must be the opposite of the sign just before
    /// the event, otherwise `NoBracketingException`-style errors occur.
    fn g(&self, t: f64, y: &[f64]) -> f64;

    /// Handle an event and choose what to do next.
    /// Called when the integrator has accepted a step ending exactly on a
    /// sign change, just before the step handler itself is called.
    fn event_occurred(&mut self, t: f64, y: &[f64], increasing: bool) -> Action;

    /// Reset the state prior to continuing the integration.
    /// Called only when `event_occurred` returned [`Action::ResetState`].
    /// The new state should be put in the same array.
    fn reset_state(&mut self, t: f64, y: &mut [f64]);
}

/// Handles the state for one [`EventHandler`] during integration steps.
///
/// Port of the Java `EventState`. The equations object is passed explicitly
/// to the methods instead of being stored (`setExpandable`).
///
/// Rust simplification: the Java distinction between bracketed solvers and
/// the `PegasusSolver`/`UnivariateSolverUtils.forceSide` fallback is folded
/// into `UnivariateSolver::solve_with_side`.
pub struct EventState {
    handler: Box<dyn EventHandler>,
    max_check_interval: f64,
    convergence: f64,
    max_iteration_count: i32,
    solver: Box<dyn UnivariateSolver>,
    /// Time at the beginning of the step.
    t0: f64,
    /// Value of the event handler at the beginning of the step.
    g0: f64,
    /// Simulated sign of g0 (we cheat when crossing events).
    g0_positive: bool,
    /// Indicator of event expected during the step.
    pending_event: bool,
    /// Occurrence time of the pending event.
    pending_event_time: f64,
    /// Occurrence time of the previous event.
    previous_event_time: f64,
    /// Integration direction.
    forward: bool,
    /// Variation direction around pending event, with respect to the
    /// integration direction.
    increasing: bool,
    /// Next action indicator.
    next_action: Action,
}

impl EventState {
    pub fn new(
        handler: Box<dyn EventHandler>,
        max_check_interval: f64,
        convergence: f64,
        max_iteration_count: i32,
        solver: Box<dyn UnivariateSolver>,
    ) -> Self {
        EventState {
            handler,
            max_check_interval,
            convergence: convergence.abs(),
            max_iteration_count,
            solver,
            t0: f64::NAN,
            g0: f64::NAN,
            g0_positive: true,
            pending_event: false,
            pending_event_time: f64::NAN,
            previous_event_time: f64::NAN,
            forward: true,
            increasing: true,
            next_action: Action::Continue,
        }
    }

    /// Get the underlying event handler.
    pub fn handler(&self) -> &dyn EventHandler {
        &*self.handler
    }

    /// Get the underlying event handler, mutably.
    pub fn handler_mut(&mut self) -> &mut dyn EventHandler {
        &mut *self.handler
    }

    pub fn max_check_interval(&self) -> f64 {
        self.max_check_interval
    }

    pub fn convergence(&self) -> f64 {
        self.convergence
    }

    pub fn max_iteration_count(&self) -> i32 {
        self.max_iteration_count
    }

    /// Reinitialize the beginning of the step.
    pub fn reinitialize_begin(
        &mut self,
        interpolator: &mut dyn StepInterpolator,
        equations: &mut ExpandableStatefulODE,
    ) -> Result<(), OdeError> {
        self.t0 = interpolator.previous_time();
        interpolator.set_interpolated_time(self.t0);
        self.g0 = self
            .handler
            .g(self.t0, &Self::complete_state(interpolator, equations)?);
        if self.g0 == 0.0 {
            // Extremely rare case: there is a zero exactly at interval start.
            // Use the sign slightly after step beginning to force ignoring
            // this zero (see MATH-421 in the Java source).
            let epsilon = self
                .solver
                .absolute_accuracy()
                .max((self.solver.relative_accuracy() * self.t0).abs());
            let t_start = self.t0 + 0.5 * epsilon;
            interpolator.set_interpolated_time(t_start);
            self.g0 = self
                .handler
                .g(t_start, &Self::complete_state(interpolator, equations)?);
        }
        self.g0_positive = self.g0 >= 0.0;
        Ok(())
    }

    /// Get the complete state (primary and secondary).
    fn complete_state(
        interpolator: &mut dyn StepInterpolator,
        equations: &mut ExpandableStatefulODE,
    ) -> Result<Vec<f64>, OdeError> {
        let mut complete = vec![0.0; equations.total_dimension()];
        let primary_mapper = *equations.primary_mapper();
        primary_mapper.insert_equation_data(
            interpolator.interpolated_state(equations)?,
            &mut complete,
        )?;
        let secondary_mappers = equations.secondary_mappers();
        for (index, secondary) in secondary_mappers.iter().enumerate() {
            secondary.insert_equation_data(
                interpolator.interpolated_secondary_state(index, equations)?,
                &mut complete,
            )?;
        }
        Ok(complete)
    }

    /// Evaluate the impact of the proposed step on the event handler.
    /// Returns true if the event handler triggers an event before the end of
    /// the proposed step.
    pub fn evaluate_step(
        &mut self,
        interpolator: &mut dyn StepInterpolator,
        equations: &mut ExpandableStatefulODE,
    ) -> Result<bool, OdeError> {
        self.forward = interpolator.is_forward();
        let t1 = interpolator.current_time();
        let dt = t1 - self.t0;
        if dt.abs() < self.convergence {
            // we cannot do anything on such a small step, don't trigger any events
            return Ok(false);
        }
        let n = 1.max((dt.abs() / self.max_check_interval).ceil() as i32);
        let h = dt / n as f64;

        let forward = self.forward;
        let convergence = self.convergence;
        let max_iteration_count = self.max_iteration_count;
        let handler = &self.handler;
        let solver = &mut self.solver;
        let t0 = self.t0;
        let g0_positive = self.g0_positive;
        let previous_event_time = self.previous_event_time;
        let mut ta = t0;
        let mut ga = self.g0;
        let mut increasing: bool;

        let mut i = 0;
        while i < n {
            // evaluate handler value at the end of the substep
            let tb = if i == n - 1 {
                t1
            } else {
                t0 + (i + 1) as f64 * h
            };
            interpolator.set_interpolated_time(tb);
            let gb = handler.g(tb, &Self::complete_state(interpolator, equations)?);

            // check events occurrence
            if g0_positive ^ (gb >= 0.0) {
                // there is a sign change: an event is expected during this step

                // variation direction, with respect to the integration direction
                increasing = gb >= ga;

                // find the event time making sure we select a solution just at
                // or past the exact root
                let root = {
                    let mut f = |t: f64| -> Result<f64, OdeError> {
                        interpolator.set_interpolated_time(t);
                        let complete = Self::complete_state(interpolator, equations)?;
                        Ok(handler.g(t, &complete))
                    };
                    if forward {
                        solver.solve_with_side(
                            max_iteration_count,
                            &mut f,
                            ta,
                            tb,
                            AllowedSolution::RightSide,
                        )?
                    } else {
                        solver.solve_with_side(
                            max_iteration_count,
                            &mut f,
                            tb,
                            ta,
                            AllowedSolution::LeftSide,
                        )?
                    }
                };

                if !previous_event_time.is_nan()
                    && (root - ta).abs() <= convergence
                    && (root - previous_event_time).abs() <= convergence
                {
                    // we have either found nothing or found (again ?) a past
                    // event: retry the substep excluding this value
                    loop {
                        ta = if forward {
                            ta + convergence
                        } else {
                            ta - convergence
                        };
                        interpolator.set_interpolated_time(ta);
                        ga = handler.g(ta, &Self::complete_state(interpolator, equations)?);
                        if !((g0_positive ^ (ga >= 0.0)) && (forward ^ (ta >= tb))) {
                            break;
                        }
                    }

                    if forward ^ (ta >= tb) {
                        // we were able to skip this spurious root
                        i -= 1;
                    } else {
                        // we can't avoid this root before the end of the step,
                        // we have to handle it despite it is close to the former one
                        self.increasing = increasing;
                        self.pending_event_time = root;
                        self.pending_event = true;
                        return Ok(true);
                    }
                } else if previous_event_time.is_nan()
                    || (previous_event_time - root).abs() > convergence
                {
                    self.increasing = increasing;
                    self.pending_event_time = root;
                    self.pending_event = true;
                    return Ok(true);
                } else {
                    // no sign change: there is no event for now
                    ta = tb;
                    ga = gb;
                }
            } else {
                // no sign change: there is no event for now
                ta = tb;
                ga = gb;
            }

            i += 1;
        }

        // no event during the whole step
        self.pending_event = false;
        self.pending_event_time = f64::NAN;
        Ok(false)
    }

    /// Get the occurrence time of the event triggered in the current step,
    /// or infinity if no events are triggered.
    pub fn event_time(&self) -> f64 {
        if self.pending_event {
            self.pending_event_time
        } else if self.forward {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        }
    }

    /// Acknowledge the fact the step has been accepted by the integrator.
    pub fn step_accepted(&mut self, t: f64, y: &[f64]) {
        self.t0 = t;
        self.g0 = self.handler.g(t, y);

        if self.pending_event && (self.pending_event_time - t).abs() <= self.convergence {
            // force the sign to its value "just after the event"
            self.previous_event_time = t;
            self.g0_positive = self.increasing;
            self.next_action = self
                .handler
                .event_occurred(t, y, !(self.increasing ^ self.forward));
        } else {
            self.g0_positive = self.g0 >= 0.0;
            self.next_action = Action::Continue;
        }
    }

    /// Check if the integration should be stopped at the end of the
    /// current step.
    pub fn stop(&self) -> bool {
        self.next_action == Action::Stop
    }

    /// Let the event handler reset the state if it wants.
    /// Returns true if the integrator should reset the derivatives too.
    pub fn reset(&mut self, t: f64, y: &mut [f64]) -> bool {
        if !(self.pending_event && (self.pending_event_time - t).abs() <= self.convergence) {
            return false;
        }

        if self.next_action == Action::ResetState {
            self.handler.reset_state(t, y);
        }
        self.pending_event = false;
        self.pending_event_time = f64::NAN;

        self.next_action == Action::ResetState || self.next_action == Action::ResetDerivatives
    }
}
