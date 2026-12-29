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

//! Shared base for Runge-Kutta step interpolators: the `AbstractStepInterpolator`
//! and `RungeKuttaStepInterpolator` state and behavior.
//!
//! Since Rust has no inheritance, the base state is a struct and the base
//! behavior is a blanket `StepInterpolator` implementation for types
//! implementing [`InterpolatorHooks`]. Each Runge-Kutta method provides its
//! own interpolator by implementing the hooks: state access, the method-specific
//! `computeInterpolatedStateAndDerivatives`, optional `doFinalize` /
//! `storeTime` invalidation, and a deep copy.
//!
//! Rust adaptations (same as for the Dormand-Prince interpolator): the
//! integrator reference is not stored (equations and shared evaluation
//! counters are passed explicitly), `currentState` is synced by the
//! integration loop, and Java serialization is not ported.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use crate::ode::sampling::StepInterpolator;
use crate::ode::{EquationsMapper, ExpandableStatefulODE, OdeError};

/// State inherited from `AbstractStepInterpolator` /
/// `RungeKuttaStepInterpolator`.
pub struct RkInterpolatorState {
    pub h: f64,
    /// Current state. Empty means uninitialized. The integration loop syncs
    /// this array from its work array at each `store_time` call site.
    pub current_state: Vec<f64>,
    pub interpolated_time: f64,
    pub interpolated_state: Vec<f64>,
    pub interpolated_derivatives: Vec<f64>,
    pub interpolated_primary_state: Vec<f64>,
    pub interpolated_primary_derivatives: Vec<f64>,
    pub interpolated_secondary_state: Vec<Vec<f64>>,
    pub interpolated_secondary_derivatives: Vec<Vec<f64>>,
    pub global_previous_time: f64,
    pub global_current_time: f64,
    pub soft_previous_time: f64,
    pub soft_current_time: f64,
    pub finalized: bool,
    pub forward: bool,
    pub dirty_state: bool,
    pub primary_mapper: EquationsMapper,
    pub secondary_mappers: Vec<EquationsMapper>,
    pub previous_state: Option<Vec<f64>>,
    /// Stage derivatives, shared with the integrator.
    pub y_dot_k: Rc<RefCell<Vec<Vec<f64>>>>,
    /// Evaluations counters shared with the integrator.
    pub evaluations: Rc<Cell<i32>>,
    pub max_evaluations: Rc<Cell<i32>>,
}

impl RkInterpolatorState {
    /// Uninitialized state (the Java prototype constructor).
    pub fn new() -> Self {
        let mut state = RkInterpolatorState {
            h: f64::NAN,
            current_state: Vec::new(),
            interpolated_time: f64::NAN,
            interpolated_state: Vec::new(),
            interpolated_derivatives: Vec::new(),
            interpolated_primary_state: Vec::new(),
            interpolated_primary_derivatives: Vec::new(),
            interpolated_secondary_state: Vec::new(),
            interpolated_secondary_derivatives: Vec::new(),
            global_previous_time: f64::NAN,
            global_current_time: f64::NAN,
            soft_previous_time: f64::NAN,
            soft_current_time: f64::NAN,
            finalized: false,
            forward: true,
            dirty_state: true,
            primary_mapper: EquationsMapper::new(0, 0),
            secondary_mappers: Vec::new(),
            previous_state: None,
            y_dot_k: Rc::new(RefCell::new(Vec::new())),
            evaluations: Rc::new(Cell::new(0)),
            max_evaluations: Rc::new(Cell::new(i32::MAX)),
        };
        state.allocate_interpolated_arrays(-1);
        state
    }

    /// Deep copy of the state (the Java copy constructors); the stage
    /// derivatives are copied, breaking the sharing with the integrator.
    pub fn deep_copy(&self) -> Self {
        RkInterpolatorState {
            h: self.h,
            current_state: self.current_state.clone(),
            interpolated_time: self.interpolated_time,
            interpolated_state: self.interpolated_state.clone(),
            interpolated_derivatives: self.interpolated_derivatives.clone(),
            interpolated_primary_state: self.interpolated_primary_state.clone(),
            interpolated_primary_derivatives: self.interpolated_primary_derivatives.clone(),
            interpolated_secondary_state: self.interpolated_secondary_state.clone(),
            interpolated_secondary_derivatives: self.interpolated_secondary_derivatives.clone(),
            global_previous_time: self.global_previous_time,
            global_current_time: self.global_current_time,
            soft_previous_time: self.soft_previous_time,
            soft_current_time: self.soft_current_time,
            finalized: self.finalized,
            forward: self.forward,
            dirty_state: self.dirty_state,
            primary_mapper: self.primary_mapper,
            secondary_mappers: self.secondary_mappers.clone(),
            previous_state: self.previous_state.clone(),
            y_dot_k: Rc::new(RefCell::new(self.y_dot_k.borrow().clone())),
            evaluations: Rc::clone(&self.evaluations),
            max_evaluations: Rc::clone(&self.max_evaluations),
        }
    }

    /// Allocate the various interpolated states arrays. Negative dimension
    /// means the arrays should be empty (uninitialized).
    pub fn allocate_interpolated_arrays(&mut self, dimension: i32) {
        if dimension < 0 {
            self.interpolated_state = Vec::new();
            self.interpolated_derivatives = Vec::new();
            self.interpolated_primary_state = Vec::new();
            self.interpolated_primary_derivatives = Vec::new();
            self.interpolated_secondary_state = Vec::new();
            self.interpolated_secondary_derivatives = Vec::new();
        } else {
            let dimension = dimension as usize;
            self.interpolated_state = vec![0.0; dimension];
            self.interpolated_derivatives = vec![0.0; dimension];
            self.interpolated_primary_state = vec![0.0; self.primary_mapper.dimension()];
            self.interpolated_primary_derivatives =
                vec![0.0; self.primary_mapper.dimension()];
            self.interpolated_secondary_state = self
                .secondary_mappers
                .iter()
                .map(|m| vec![0.0; m.dimension()])
                .collect();
            self.interpolated_secondary_derivatives = self
                .secondary_mappers
                .iter()
                .map(|m| vec![0.0; m.dimension()])
                .collect();
        }
    }

    /// `AbstractStepInterpolator::reinitialize`.
    pub fn reinitialize_base(
        &mut self,
        y: &[f64],
        is_forward: bool,
        primary: EquationsMapper,
        secondary: &[EquationsMapper],
    ) {
        self.global_previous_time = f64::NAN;
        self.global_current_time = f64::NAN;
        self.soft_previous_time = f64::NAN;
        self.soft_current_time = f64::NAN;
        self.h = f64::NAN;
        self.interpolated_time = f64::NAN;
        self.current_state = y.to_vec();
        self.finalized = false;
        self.forward = is_forward;
        self.dirty_state = true;
        self.primary_mapper = primary;
        self.secondary_mappers = secondary.to_vec();
        self.allocate_interpolated_arrays(y.len() as i32);
    }

    /// `AbstractStepInterpolator::shift`.
    pub fn shift_base(&mut self) {
        self.global_previous_time = self.global_current_time;
        self.soft_previous_time = self.global_previous_time;
        self.soft_current_time = self.global_current_time;
    }

    /// `AbstractStepInterpolator::storeTime`.
    pub fn store_time_base(&mut self, t: f64) {
        self.global_current_time = t;
        self.soft_current_time = self.global_current_time;
        self.h = self.global_current_time - self.global_previous_time;
        self.interpolated_time = t;
        self.dirty_state = true;
        // the step is not finalized anymore
        self.finalized = false;
    }

    /// Derivatives computation delegated to the equations, with the
    /// evaluations counters shared with the integrator.
    pub fn compute_derivatives(
        &mut self,
        equations: &mut ExpandableStatefulODE,
        t: f64,
        y: &[f64],
        y_dot: &mut [f64],
    ) -> Result<(), OdeError> {
        let count = self.evaluations.get() + 1;
        self.evaluations.set(count);
        if count > self.max_evaluations.get() {
            return Err(OdeError::MaxCountExceeded(format!(
                "maximum number of evaluations ({}) exceeded",
                self.max_evaluations.get()
            )));
        }
        equations.compute_derivatives(t, y, y_dot)
    }
}

/// Method-specific behavior of a Runge-Kutta step interpolator.
pub trait InterpolatorHooks {
    fn state(&self) -> &RkInterpolatorState;
    fn state_mut(&mut self) -> &mut RkInterpolatorState;

    /// Compute the state and derivatives at the interpolated time.
    /// `theta` is zero at the previous time step and one at the current time
    /// step; `one_minus_theta_h` is the time gap to the current time.
    fn compute_interpolated_state_and_derivatives(
        &mut self,
        equations: &mut ExpandableStatefulODE,
        theta: f64,
        one_minus_theta_h: f64,
    ) -> Result<(), OdeError>;

    /// `doFinalize`: extra derivative evaluations needed for dense output.
    /// The default implementation does nothing, as in Java.
    fn do_finalize(&mut self, _equations: &mut ExpandableStatefulODE) -> Result<(), OdeError> {
        Ok(())
    }

    /// Subclass `storeTime` invalidation (e.g. Dormand-Prince interpolation
    /// vectors); the default does nothing.
    fn store_time_hook(&mut self) {}

    /// Deep copy of the finalized instance.
    fn deep_copy(&self) -> Self;
}

/// Lazy evaluation of the complete interpolated state.
fn evaluate_complete<T: InterpolatorHooks>(
    obj: &mut T,
    equations: &mut ExpandableStatefulODE,
) -> Result<(), OdeError> {
    let (dirty, global_current, interpolated_time, h) = {
        let state = obj.state();
        (
            state.dirty_state,
            state.global_current_time,
            state.interpolated_time,
            state.h,
        )
    };
    if dirty {
        let one_minus_theta_h = global_current - interpolated_time;
        let theta = if h == 0.0 {
            0.0
        } else {
            (h - one_minus_theta_h) / h
        };
        obj.compute_interpolated_state_and_derivatives(equations, theta, one_minus_theta_h)?;
        obj.state_mut().dirty_state = false;
    }
    Ok(())
}

/// Finalize the step if needed (shared by `finalize_step` and `copy`).
fn finalize_if_needed<T: InterpolatorHooks>(
    obj: &mut T,
    equations: &mut ExpandableStatefulODE,
) -> Result<(), OdeError> {
    if !obj.state().finalized {
        obj.do_finalize(equations)?;
        obj.state_mut().finalized = true;
    }
    Ok(())
}

impl<T: InterpolatorHooks + 'static> StepInterpolator for T {
    fn reinitialize(
        &mut self,
        y: &[f64],
        y_dot_k: Rc<RefCell<Vec<Vec<f64>>>>,
        forward: bool,
        primary_mapper: EquationsMapper,
        secondary_mappers: &[EquationsMapper],
        evaluations: Rc<Cell<i32>>,
        max_evaluations: Rc<Cell<i32>>,
    ) {
        let state = self.state_mut();
        state.reinitialize_base(y, forward, primary_mapper, secondary_mappers);
        // RungeKuttaStepInterpolator::reinitialize
        state.previous_state = None;
        state.y_dot_k = y_dot_k;
        state.evaluations = evaluations;
        state.max_evaluations = max_evaluations;
    }

    fn set_current_state(&mut self, y: &[f64]) {
        let state = self.state_mut();
        state.current_state.clear();
        state.current_state.extend_from_slice(y);
    }

    fn store_time(&mut self, t: f64) {
        self.state_mut().store_time_base(t);
        self.store_time_hook();
    }

    fn shift(&mut self) {
        let state = self.state_mut();
        // RungeKuttaStepInterpolator::shift
        state.previous_state = if state.current_state.is_empty() {
            None
        } else {
            Some(state.current_state.clone())
        };
        state.shift_base();
    }

    fn set_soft_previous_time(&mut self, soft_previous_time: f64) {
        self.state_mut().soft_previous_time = soft_previous_time;
    }

    fn set_soft_current_time(&mut self, soft_current_time: f64) {
        self.state_mut().soft_current_time = soft_current_time;
    }

    fn global_previous_time(&self) -> f64 {
        self.state().global_previous_time
    }

    fn global_current_time(&self) -> f64 {
        self.state().global_current_time
    }

    fn previous_time(&self) -> f64 {
        self.state().soft_previous_time
    }

    fn current_time(&self) -> f64 {
        self.state().soft_current_time
    }

    fn interpolated_time(&self) -> f64 {
        self.state().interpolated_time
    }

    fn set_interpolated_time(&mut self, time: f64) {
        let state = self.state_mut();
        state.interpolated_time = time;
        state.dirty_state = true;
    }

    fn is_forward(&self) -> bool {
        self.state().forward
    }

    fn finalize_step(&mut self, equations: &mut ExpandableStatefulODE) -> Result<(), OdeError> {
        finalize_if_needed(self, equations)
    }

    fn interpolated_state(
        &mut self,
        equations: &mut ExpandableStatefulODE,
    ) -> Result<&[f64], OdeError> {
        evaluate_complete(self, equations)?;
        let state = self.state_mut();
        let mapper = state.primary_mapper;
        mapper.extract_equation_data(
            &state.interpolated_state,
            &mut state.interpolated_primary_state,
        )?;
        Ok(&state.interpolated_primary_state)
    }

    fn interpolated_derivatives(
        &mut self,
        equations: &mut ExpandableStatefulODE,
    ) -> Result<&[f64], OdeError> {
        evaluate_complete(self, equations)?;
        let state = self.state_mut();
        let mapper = state.primary_mapper;
        mapper.extract_equation_data(
            &state.interpolated_derivatives,
            &mut state.interpolated_primary_derivatives,
        )?;
        Ok(&state.interpolated_primary_derivatives)
    }

    fn interpolated_secondary_state(
        &mut self,
        index: usize,
        equations: &mut ExpandableStatefulODE,
    ) -> Result<&[f64], OdeError> {
        evaluate_complete(self, equations)?;
        let state = self.state_mut();
        let mapper = state.secondary_mappers[index];
        mapper.extract_equation_data(
            &state.interpolated_state,
            &mut state.interpolated_secondary_state[index],
        )?;
        Ok(&state.interpolated_secondary_state[index])
    }

    fn interpolated_secondary_derivatives(
        &mut self,
        index: usize,
        equations: &mut ExpandableStatefulODE,
    ) -> Result<&[f64], OdeError> {
        evaluate_complete(self, equations)?;
        let state = self.state_mut();
        let mapper = state.secondary_mappers[index];
        mapper.extract_equation_data(
            &state.interpolated_derivatives,
            &mut state.interpolated_secondary_derivatives[index],
        )?;
        Ok(&state.interpolated_secondary_derivatives[index])
    }

    fn copy(
        &mut self,
        equations: &mut ExpandableStatefulODE,
    ) -> Result<Box<dyn StepInterpolator>, OdeError> {
        // finalize the step before performing copy
        finalize_if_needed(self, equations)?;
        Ok(Box::new(self.deep_copy()))
    }
}
