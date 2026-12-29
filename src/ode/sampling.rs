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

use crate::ode::{equals_with_ulp, EquationsMapper, ExpandableStatefulODE, OdeError};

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

pub trait FixedStepHandler {
    fn init(&mut self, t0: f64, y0: &[f64], t: f64);

    fn handle_step(&mut self, t: f64, y: &[f64], y_dot: &[f64], is_last: bool);
}

impl<T: FixedStepHandler + ?Sized> FixedStepHandler for Box<T> {
    fn init(&mut self, t0: f64, y0: &[f64], t: f64) {
        (**self).init(t0, y0, t);
    }

    fn handle_step(&mut self, t: f64, y: &[f64], y_dot: &[f64], is_last: bool) {
        (**self).handle_step(t, y, y_dot, is_last);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepNormalizerMode {
    Increment,
    Multiples,
}

impl StepNormalizerMode {
    pub const INCREMENT: Self = Self::Increment;
    pub const MULTIPLES: Self = Self::Multiples;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepNormalizerBounds {
    Neither,
    First,
    Last,
    Both,
}

impl StepNormalizerBounds {
    pub const NEITHER: Self = Self::Neither;
    pub const FIRST: Self = Self::First;
    pub const LAST: Self = Self::Last;
    pub const BOTH: Self = Self::Both;

    pub fn first_included(self) -> bool {
        matches!(self, Self::First | Self::Both)
    }

    pub fn last_included(self) -> bool {
        matches!(self, Self::Last | Self::Both)
    }
}

pub struct StepNormalizer {
    h: f64,
    handler: Box<dyn FixedStepHandler>,
    first_time: f64,
    last_time: f64,
    last_state: Option<Vec<f64>>,
    last_derivatives: Option<Vec<f64>>,
    forward: bool,
    bounds: StepNormalizerBounds,
    mode: StepNormalizerMode,
}

impl StepNormalizer {
    pub fn new<H>(h: f64, handler: H) -> Self
    where
        H: FixedStepHandler + 'static,
    {
        Self::with_mode_and_bounds(
            h,
            handler,
            StepNormalizerMode::Increment,
            StepNormalizerBounds::First,
        )
    }

    pub fn with_mode<H>(h: f64, handler: H, mode: StepNormalizerMode) -> Self
    where
        H: FixedStepHandler + 'static,
    {
        Self::with_mode_and_bounds(h, handler, mode, StepNormalizerBounds::First)
    }

    pub fn with_bounds<H>(h: f64, handler: H, bounds: StepNormalizerBounds) -> Self
    where
        H: FixedStepHandler + 'static,
    {
        Self::with_mode_and_bounds(h, handler, StepNormalizerMode::Increment, bounds)
    }

    pub fn with_mode_and_bounds<H>(
        h: f64,
        handler: H,
        mode: StepNormalizerMode,
        bounds: StepNormalizerBounds,
    ) -> Self
    where
        H: FixedStepHandler + 'static,
    {
        Self {
            h: h.abs(),
            handler: Box::new(handler),
            first_time: f64::NAN,
            last_time: f64::NAN,
            last_state: None,
            last_derivatives: None,
            forward: true,
            bounds,
            mode,
        }
    }

    pub fn handler(&self) -> &dyn FixedStepHandler {
        &*self.handler
    }

    pub fn handler_mut(&mut self) -> &mut dyn FixedStepHandler {
        &mut *self.handler
    }

    fn is_next_in_step(&self, next_time: f64, interpolator: &dyn StepInterpolator) -> bool {
        if self.forward {
            next_time <= interpolator.current_time()
        } else {
            next_time >= interpolator.current_time()
        }
    }

    fn do_normalized_step(&mut self, is_last: bool) {
        if !self.bounds.first_included() && self.first_time == self.last_time {
            return;
        }
        self.handler.handle_step(
            self.last_time,
            self.last_state.as_ref().unwrap(),
            self.last_derivatives.as_ref().unwrap(),
            is_last,
        );
    }

    fn store_step(
        &mut self,
        equations: &mut ExpandableStatefulODE,
        interpolator: &mut dyn StepInterpolator,
        t: f64,
    ) -> Result<(), OdeError> {
        self.last_time = t;
        interpolator.set_interpolated_time(t);
        let state = interpolator.interpolated_state(equations)?;
        self.last_state.as_mut().unwrap().copy_from_slice(state);
        let derivatives = interpolator.interpolated_derivatives(equations)?;
        self.last_derivatives
            .as_mut()
            .unwrap()
            .copy_from_slice(derivatives);
        Ok(())
    }
}

impl StepHandler for StepNormalizer {
    fn init(&mut self, t0: f64, y0: &[f64], t: f64) {
        self.first_time = f64::NAN;
        self.last_time = f64::NAN;
        self.last_state = None;
        self.last_derivatives = None;
        self.forward = true;
        self.handler.init(t0, y0, t);
    }

    fn handle_step(
        &mut self,
        equations: &mut ExpandableStatefulODE,
        interpolator: &mut dyn StepInterpolator,
        is_last: bool,
    ) -> Result<(), OdeError> {
        if self.last_state.is_none() {
            self.first_time = interpolator.previous_time();
            self.last_time = self.first_time;
            interpolator.set_interpolated_time(self.last_time);
            self.last_state = Some(interpolator.interpolated_state(equations)?.to_vec());
            self.last_derivatives =
                Some(interpolator.interpolated_derivatives(equations)?.to_vec());
            self.forward = interpolator.current_time() >= self.last_time;
            if !self.forward {
                self.h = -self.h;
            }
        }

        let mut next_time = match self.mode {
            StepNormalizerMode::Increment => self.last_time + self.h,
            StepNormalizerMode::Multiples => ((self.last_time / self.h).floor() + 1.0) * self.h,
        };
        if self.mode == StepNormalizerMode::Multiples
            && equals_with_ulp(next_time, self.last_time, 1)
        {
            next_time += self.h;
        }

        let mut next_in_step = self.is_next_in_step(next_time, interpolator);
        while next_in_step {
            self.do_normalized_step(false);
            self.store_step(equations, interpolator, next_time)?;
            next_time += self.h;
            next_in_step = self.is_next_in_step(next_time, interpolator);
        }

        if is_last {
            let add_last =
                self.bounds.last_included() && self.last_time != interpolator.current_time();
            self.do_normalized_step(!add_last);
            if add_last {
                let current_time = interpolator.current_time();
                self.store_step(equations, interpolator, current_time)?;
                self.do_normalized_step(true);
            }
        }
        Ok(())
    }
}
