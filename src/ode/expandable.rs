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

//! A combined set of first order differential equations, with at least a
//! primary set of equations expandable by some sets of secondary equations.
//!
//! The integrator uses only the primary set to estimate the errors and hence
//! the step sizes.

use super::{EquationsMapper, FirstOrderDifferentialEquations, OdeError};

/// A set of secondary equations, integrated along with the primary set.
///
/// Signature inferred from its usage in `ExpandableStatefulODE`; the Java
/// `SecondaryEquations` interface is not ported yet.
pub trait SecondaryEquations {
    fn dimension(&self) -> usize;
    fn compute_derivatives(
        &self,
        t: f64,
        primary_state: &[f64],
        primary_state_dot: &[f64],
        secondary_state: &[f64],
        secondary_state_dot: &mut [f64],
    );
}

/// Components of the compound stateful ODE.
struct SecondaryComponent {
    equation: Box<dyn SecondaryEquations>,
    mapper: EquationsMapper,
    state: Vec<f64>,
    state_dot: Vec<f64>,
}

/// A combined set of first order differential equations with a primary set
/// and zero or more secondary sets.
///
/// The primary equations are borrowed; secondary equations are owned.
pub struct ExpandableStatefulODE<'a> {
    primary: &'a dyn FirstOrderDifferentialEquations,
    primary_mapper: EquationsMapper,
    time: f64,
    primary_state: Vec<f64>,
    primary_state_dot: Vec<f64>,
    components: Vec<SecondaryComponent>,
}

impl<'a> ExpandableStatefulODE<'a> {
    /// Build an expandable set from its primary ODE set.
    pub fn new(primary: &'a dyn FirstOrderDifferentialEquations) -> Self {
        let n = primary.dimension();
        ExpandableStatefulODE {
            primary,
            primary_mapper: EquationsMapper::new(0, n),
            time: f64::NAN,
            primary_state: vec![0.0; n],
            primary_state_dot: vec![0.0; n],
            components: Vec::new(),
        }
    }

    /// Get the primary set of differential equations.
    pub fn primary(&self) -> &dyn FirstOrderDifferentialEquations {
        self.primary
    }

    /// Dimension of the complete set of equations (primary plus secondaries).
    pub fn total_dimension(&self) -> usize {
        if self.components.is_empty() {
            self.primary_mapper.dimension()
        } else {
            let last_mapper = self.components.last().unwrap().mapper;
            last_mapper.first_index() + last_mapper.dimension()
        }
    }

    /// Compute the derivatives of the complete state vector.
    pub fn compute_derivatives(
        &mut self,
        t: f64,
        y: &[f64],
        y_dot: &mut [f64],
    ) -> Result<(), OdeError> {
        // compute derivatives of the primary equations
        self.primary_mapper
            .extract_equation_data(y, &mut self.primary_state)?;
        self.primary
            .compute_derivatives(t, &self.primary_state, &mut self.primary_state_dot);

        // add contribution for secondary equations
        for component in &mut self.components {
            component
                .mapper
                .extract_equation_data(y, &mut component.state)?;
            component.equation.compute_derivatives(
                t,
                &self.primary_state,
                &self.primary_state_dot,
                &component.state,
                &mut component.state_dot,
            );
            component
                .mapper
                .insert_equation_data(&component.state_dot, y_dot)?;
        }

        self.primary_mapper
            .insert_equation_data(&self.primary_state_dot, y_dot)?;
        Ok(())
    }

    /// Add a set of secondary equations to be integrated along with the
    /// primary set. Returns the index of the secondary equation in the
    /// expanded state.
    pub fn add_secondary_equations(&mut self, secondary: Box<dyn SecondaryEquations>) -> usize {
        let first_index = if self.components.is_empty() {
            self.primary.dimension()
        } else {
            let last = self.components.last().unwrap();
            last.mapper.first_index() + last.mapper.dimension()
        };
        let n = secondary.dimension();
        self.components.push(SecondaryComponent {
            equation: secondary,
            mapper: EquationsMapper::new(first_index, n),
            state: vec![0.0; n],
            state_dot: vec![0.0; n],
        });
        self.components.len() - 1
    }

    /// Equations mapper for the primary equations set.
    pub fn primary_mapper(&self) -> &EquationsMapper {
        &self.primary_mapper
    }

    /// Equations mappers for the secondary equations sets.
    pub fn secondary_mappers(&self) -> Vec<EquationsMapper> {
        self.components.iter().map(|c| c.mapper).collect()
    }

    pub fn set_time(&mut self, time: f64) {
        self.time = time;
    }

    pub fn time(&self) -> f64 {
        self.time
    }

    /// Set primary part of the current state.
    pub fn set_primary_state(&mut self, primary_state: &[f64]) -> Result<(), OdeError> {
        if primary_state.len() != self.primary_state.len() {
            return Err(OdeError::DimensionMismatch(format!(
                "primary state length {} != primary dimension {}",
                primary_state.len(),
                self.primary_state.len()
            )));
        }
        self.primary_state.copy_from_slice(primary_state);
        Ok(())
    }

    /// Get primary part of the current state.
    pub fn primary_state(&self) -> Vec<f64> {
        self.primary_state.clone()
    }

    /// Get primary part of the current state derivative.
    pub fn primary_state_dot(&self) -> Vec<f64> {
        self.primary_state_dot.clone()
    }

    /// Set secondary part of the current state.
    pub fn set_secondary_state(
        &mut self,
        index: usize,
        secondary_state: &[f64],
    ) -> Result<(), OdeError> {
        let local_array = &mut self.components[index].state;
        if secondary_state.len() != local_array.len() {
            return Err(OdeError::DimensionMismatch(format!(
                "secondary state length {} != secondary dimension {}",
                secondary_state.len(),
                local_array.len()
            )));
        }
        local_array.copy_from_slice(secondary_state);
        Ok(())
    }

    /// Get secondary part of the current state.
    pub fn secondary_state(&self, index: usize) -> Vec<f64> {
        self.components[index].state.clone()
    }

    /// Get secondary part of the current state derivative.
    pub fn secondary_state_dot(&self, index: usize) -> Vec<f64> {
        self.components[index].state_dot.clone()
    }

    /// Set the complete current state.
    pub fn set_complete_state(&mut self, complete_state: &[f64]) -> Result<(), OdeError> {
        if complete_state.len() != self.total_dimension() {
            return Err(OdeError::DimensionMismatch(format!(
                "complete state length {} != total dimension {}",
                complete_state.len(),
                self.total_dimension()
            )));
        }
        self.primary_mapper
            .extract_equation_data(complete_state, &mut self.primary_state)?;
        for component in &mut self.components {
            component
                .mapper
                .extract_equation_data(complete_state, &mut component.state)?;
        }
        Ok(())
    }

    /// Get the complete current state.
    pub fn complete_state(&self) -> Result<Vec<f64>, OdeError> {
        let mut complete_state = vec![0.0; self.total_dimension()];
        self.primary_mapper
            .insert_equation_data(&self.primary_state, &mut complete_state)?;
        for component in &self.components {
            component
                .mapper
                .insert_equation_data(&component.state, &mut complete_state)?;
        }
        Ok(complete_state)
    }
}
