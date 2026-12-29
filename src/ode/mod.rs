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

pub mod events;
pub mod expandable;
pub mod integrator;
pub mod nonstiff;
pub mod sampling;
pub mod second_order;

pub use expandable::{ExpandableStatefulODE, SecondaryEquations};

use crate::analysis::solvers::UnivariateSolver;
use events::EventHandler;
use sampling::StepHandler;

/// Errors that can occur during ODE integration.
#[derive(Debug)]
pub enum OdeError {
    DimensionMismatch(String),
    NumberIsTooSmall(f64),
    MaxCountExceeded(String),
    NoBracketing(String),
    /// A superclass operation whose Java base class has not been ported yet.
    Unsupported(String),
}

impl std::fmt::Display for OdeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OdeError::DimensionMismatch(msg) => write!(f, "Dimension mismatch: {}", msg),
            OdeError::NumberIsTooSmall(step) => {
                write!(f, "Integration step too small: {}", step)
            }
            OdeError::MaxCountExceeded(msg) => write!(f, "Max evaluations exceeded: {}", msg),
            OdeError::NoBracketing(msg) => write!(f, "No bracketing: {}", msg),
            OdeError::Unsupported(msg) => write!(f, "Unsupported operation: {}", msg),
        }
    }
}

impl std::error::Error for OdeError {}

/// Class mapping the part of a complete state or derivative that pertains
/// to a specific differential equation. Immutable, as in Java.
#[derive(Debug, Clone, Copy)]
pub struct EquationsMapper {
    first_index: usize,
    dimension: usize,
}

impl EquationsMapper {
    pub fn new(first_index: usize, dimension: usize) -> Self {
        EquationsMapper {
            first_index,
            dimension,
        }
    }

    /// Index of the first equation element in complete state arrays.
    pub fn first_index(&self) -> usize {
        self.first_index
    }

    /// Dimension of the equation state parameters.
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Extract equation data from a complete state or derivative array.
    pub fn extract_equation_data(
        &self,
        complete: &[f64],
        equation_data: &mut [f64],
    ) -> Result<(), OdeError> {
        if equation_data.len() != self.dimension {
            return Err(OdeError::DimensionMismatch(format!(
                "equation data length {} != mapper dimension {}",
                equation_data.len(),
                self.dimension
            )));
        }
        equation_data
            .copy_from_slice(&complete[self.first_index..self.first_index + self.dimension]);
        Ok(())
    }

    /// Insert equation data into a complete state or derivative array.
    pub fn insert_equation_data(
        &self,
        equation_data: &[f64],
        complete: &mut [f64],
    ) -> Result<(), OdeError> {
        if equation_data.len() != self.dimension {
            return Err(OdeError::DimensionMismatch(format!(
                "equation data length {} != mapper dimension {}",
                equation_data.len(),
                self.dimension
            )));
        }
        complete[self.first_index..self.first_index + self.dimension]
            .copy_from_slice(equation_data);
        Ok(())
    }
}

/// Common parts shared by integrators for first and second order differential equations.
pub trait ODEIntegrator {
    /// Get the name of the method.
    fn name(&self) -> &str;

    /// Add a step handler to this integrator.
    /// The handler will be called by the integrator for each accepted step.
    fn add_step_handler(&mut self, handler: Box<dyn StepHandler>);

    /// Get all the step handlers that have been added to the integrator.
    fn step_handlers(&self) -> &Vec<Box<dyn StepHandler>>;

    /// Remove all the step handlers that have been added to the integrator.
    fn clear_step_handlers(&mut self);

    /// Add an event handler to the integrator.
    /// Uses a default root-finding solver with an absolute accuracy equal to
    /// the given convergence threshold (a bisection solver stands in for the
    /// Java `BracketingNthOrderBrentSolver`, which is not ported).
    fn add_event_handler(
        &mut self,
        handler: Box<dyn EventHandler>,
        max_check_interval: f64,
        convergence: f64,
        max_iteration_count: i32,
    );

    /// Add an event handler to the integrator with a custom root-finding solver.
    fn add_event_handler_with_solver(
        &mut self,
        handler: Box<dyn EventHandler>,
        max_check_interval: f64,
        convergence: f64,
        max_iteration_count: i32,
        solver: Box<dyn UnivariateSolver>,
    );

    /// Get all the event handlers that have been added to the integrator.
    fn event_handlers(&self) -> Vec<&dyn EventHandler>;

    /// Remove all the event handlers that have been added to the integrator.
    fn clear_event_handlers(&mut self);

    /// Get the current value of the step start time t_i.
    /// The result is undefined if called outside of calls to `integrate`.
    fn current_step_start(&self) -> f64;

    /// Get the current signed value of the integration stepsize.
    /// The result is undefined if called outside of calls to `integrate`.
    fn current_signed_stepsize(&self) -> f64;

    /// Set the maximal number of differential equations function evaluations.
    /// Negative values are silently converted to maximal integer value.
    fn set_max_evaluations(&mut self, max_evaluations: i32);

    /// Get the maximal number of functions evaluations.
    fn max_evaluations(&self) -> i32;

    /// Get the number of evaluations of the differential equations function.
    /// Corresponds to the last call to `integrate`. It is 0 if not called yet.
    fn evaluations(&self) -> i32;
}

/// A first order integrator for differential equations.
pub trait FirstOrderIntegrator: ODEIntegrator {
    /// Integrate the differential equations up to the given time.
    /// This method solves an Initial Value Problem (IVP).
    ///
    /// # Returns
    /// Stop time, will be the same as target time if integration reached its target,
    /// but may be different if some event handler stops it at some point.
    fn integrate(
        &mut self,
        equations: &dyn FirstOrderDifferentialEquations,
        t0: f64,
        y0: &[f64],
        t: f64,
        y: &mut [f64],
    ) -> Result<f64, OdeError>;
}

/// Interface for first order differential equations problems.
pub trait FirstOrderDifferentialEquations {
    /// Dimension of the state vector.
    fn dimension(&self) -> usize;
    /// Compute the derivatives of the state vector.
    fn compute_derivatives(&self, t: f64, y: &[f64], y_dot: &mut [f64]);
}

/// Interface for second order differential equations problems.
///
/// A second order problem is seen by an integrator as the second time
/// derivative `d²Y/dt²` of a state vector `Y`; this derivative depends on
/// the current time `t`, the state vector `Y`, and its first derivative.
pub trait SecondOrderDifferentialEquations {
    /// Dimension of the problem.
    fn dimension(&self) -> usize;
    /// Compute the second time derivative of the state vector.
    fn compute_second_derivatives(&self, t: f64, y: &[f64], y_dot: &[f64], y_ddot: &mut [f64]);
}

/// A second order integrator for differential equations.
pub trait SecondOrderIntegrator: ODEIntegrator {
    /// Integrate the differential equations up to the given time.
    ///
    /// # Arguments
    /// * `equations` - second order differential equations to integrate
    /// * `t0` - initial time
    /// * `y0` - initial value of the state vector at t0
    /// * `y_dot0` - initial value of the first derivative of the state vector at t0
    /// * `t` - target time (can be smaller than t0 for backward integration)
    /// * `y` - placeholder for the state vector at the end of integration
    /// * `y_dot` - placeholder for the first derivative at the end of integration
    fn integrate(
        &mut self,
        equations: &dyn SecondOrderDifferentialEquations,
        t0: f64,
        y0: &[f64],
        y_dot0: &[f64],
        t: f64,
        y: &mut [f64],
        y_dot: &mut [f64],
    ) -> Result<(), OdeError>;
}

/// `FastMath.ulp`: distance between `x` and the next representable double.
pub(crate) fn ulp(x: f64) -> f64 {
    if x == 0.0 {
        return f64::from_bits(1);
    }
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    let x = x.abs();
    f64::from_bits(x.to_bits() + 1) - x
}

/// Approximation of `Precision.equals(x1, x2, ulp)`: true when the two
/// doubles are equal or within the given ulp distance.
pub(crate) fn equals_with_ulp(x1: f64, x2: f64, ulp: i32) -> bool {
    if x1 == x2 {
        return true;
    }
    if x1.is_nan() || x2.is_nan() {
        return false;
    }
    if x1.signum() != x2.signum() {
        return false;
    }
    let b1 = x1.to_bits() as i64;
    let b2 = x2.to_bits() as i64;
    (b1 - b2).abs() <= ulp as i64
}
