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

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use crate::ode::{EquationsMapper, ExpandableStatefulODE, OdeError};

/// An interpolator over the last step during an ODE integration.
///
/// This trait combines the Java `StepInterpolator` interface with the public
/// methods of `AbstractStepInterpolator` / `RungeKuttaStepInterpolator` that
/// the integrators use. Methods that may perform derivative evaluations take
/// the equations explicitly: Rust interpolators do not store a reference to
/// the integrator (see the crate documentation for the reasoning).
pub trait StepInterpolator {
    /// `RungeKuttaStepInterpolator::reinitialize`: initialize the base class,
    /// then share the integrator stage arrays and evaluation counters.
    fn reinitialize(
        &mut self,
        y: &[f64],
        y_dot_k: Rc<RefCell<Vec<Vec<f64>>>>,
        forward: bool,
        primary_mapper: EquationsMapper,
        secondary_mappers: &[EquationsMapper],
        evaluations: Rc<Cell<i32>>,
        max_evaluations: Rc<Cell<i32>>,
    );

    /// Sync the current state with the integrator work array. Java shares
    /// this array by reference; Rust interpolators own it and the integration
    /// loop syncs it at each `store_time` call site.
    fn set_current_state(&mut self, y: &[f64]);

    /// Store the current step time (including subclass invalidation).
    fn store_time(&mut self, t: f64);

    /// Shift one step forward.
    fn shift(&mut self);

    /// Restrict step range: start of the restricted step.
    fn set_soft_previous_time(&mut self, soft_previous_time: f64);
    /// Restrict step range: end of the restricted step.
    fn set_soft_current_time(&mut self, soft_current_time: f64);

    /// Previous global grid point time.
    fn global_previous_time(&self) -> f64;
    /// Current global grid point time.
    fn global_current_time(&self) -> f64;
    /// Previous soft grid point time.
    fn previous_time(&self) -> f64;
    /// Current soft grid point time.
    fn current_time(&self) -> f64;

    /// Time of the interpolated point.
    fn interpolated_time(&self) -> f64;
    /// Set the time of the interpolated point.
    fn set_interpolated_time(&mut self, time: f64);

    /// Whether the natural integration direction is forward.
    fn is_forward(&self) -> bool;

    /// Finalize the step, performing the extra evaluations if needed.
    fn finalize_step(&mut self, equations: &mut ExpandableStatefulODE) -> Result<(), OdeError>;

    /// State vector of the primary equations at the interpolated point.
    fn interpolated_state(
        &mut self,
        equations: &mut ExpandableStatefulODE,
    ) -> Result<&[f64], OdeError>;
    /// Derivatives of the primary state vector at the interpolated point.
    fn interpolated_derivatives(
        &mut self,
        equations: &mut ExpandableStatefulODE,
    ) -> Result<&[f64], OdeError>;
    /// Interpolated secondary state for the given secondary equations set.
    fn interpolated_secondary_state(
        &mut self,
        index: usize,
        equations: &mut ExpandableStatefulODE,
    ) -> Result<&[f64], OdeError>;
    /// Interpolated secondary derivatives for the given secondary set.
    fn interpolated_secondary_derivatives(
        &mut self,
        index: usize,
        equations: &mut ExpandableStatefulODE,
    ) -> Result<&[f64], OdeError>;

    /// A deep copy of the finalized instance, independent from the original.
    fn copy(
        &mut self,
        equations: &mut ExpandableStatefulODE,
    ) -> Result<Box<dyn StepInterpolator>, OdeError>;
}

/// A handler for steps accepted by the integrator.
pub trait StepHandler {
    /// Initialize the handler at the start of an integration.
    fn init(&mut self, t0: f64, y0: &[f64], t: f64);
    /// Handle an accepted step.
    ///
    /// # Arguments
    /// * `equations` - the equations being integrated (needed for dense
    ///   output evaluation, which Java obtains through the interpolator's
    ///   integrator reference)
    /// * `interpolator` - provides dense output over the step
    /// * `is_last` - true if this is the last step of the integration
    fn handle_step(
        &mut self,
        equations: &mut ExpandableStatefulODE,
        interpolator: &mut dyn StepInterpolator,
        is_last: bool,
    ) -> Result<(), OdeError>;
}

/// A step handler that calls its task method at a fixed step frequency.
pub trait FixedStepHandler: StepHandler {}
