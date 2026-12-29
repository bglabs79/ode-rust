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

//! Second-order to first-order conversion.
//!
//! Port of the Java `FirstOrderConverter`: a second order problem is
//! converted to a first order one with the extended state `[y, yDot]`,
//! whose derivatives are `[yDot, yDDot]`.
//!
//! Rust adaptation: the Java class copies data through internal scratch
//! arrays (`z`, `zDot`, `zDDot`), 4n scalars per call. This port splits
//! the input slices instead, which is numerically identical but avoids
//! the copies and keeps the converter stateless.

use super::{
    FirstOrderDifferentialEquations, FirstOrderIntegrator, OdeError,
    SecondOrderDifferentialEquations,
};

/// Converts second order differential equations to first order ones,
/// allowing a [`FirstOrderIntegrator`] to integrate them.
pub struct FirstOrderConverter<'a> {
    inner: &'a dyn SecondOrderDifferentialEquations,
}

impl<'a> FirstOrderConverter<'a> {
    /// Build a converter around a second order equations set.
    pub fn new(inner: &'a dyn SecondOrderDifferentialEquations) -> Self {
        FirstOrderConverter { inner }
    }
}

impl FirstOrderDifferentialEquations for FirstOrderConverter<'_> {
    /// Dimension of the first order problem: twice the dimension of the
    /// underlying second order problem.
    fn dimension(&self) -> usize {
        2 * self.inner.dimension()
    }

    fn compute_derivatives(&self, t: f64, y: &[f64], y_dot: &mut [f64]) {
        let n = self.inner.dimension();
        // split the state vector in two: z = y[0..n], zDot = y[n..2n]
        let (z, z_dot) = y.split_at(n);
        let (d_z, d_zddot) = y_dot.split_at_mut(n);
        // first derivative of the extended state: [zDot, zDDot]
        d_z.copy_from_slice(z_dot);
        self.inner
            .compute_second_derivatives(t, z, z_dot, d_zddot);
    }
}

/// Shared second order integration: convert to first order, run the given
/// first order integrator, and split the results back into `y` and `y_dot`.
pub(crate) fn integrate_second_order<I: FirstOrderIntegrator>(
    integrator: &mut I,
    equations: &dyn SecondOrderDifferentialEquations,
    t0: f64,
    y0: &[f64],
    y_dot0: &[f64],
    t: f64,
    y: &mut [f64],
    y_dot: &mut [f64],
) -> Result<(), OdeError> {
    let n = equations.dimension();
    if y0.len() != n || y_dot0.len() != n {
        return Err(OdeError::DimensionMismatch(format!(
            "initial state/derivative lengths ({}, {}) != problem dimension {}",
            y0.len(),
            y_dot0.len(),
            n
        )));
    }
    if y.len() != n || y_dot.len() != n {
        return Err(OdeError::DimensionMismatch(format!(
            "output state/derivative lengths ({}, {}) != problem dimension {}",
            y.len(),
            y_dot.len(),
            n
        )));
    }

    let mut y0_ext = Vec::with_capacity(2 * n);
    y0_ext.extend_from_slice(y0);
    y0_ext.extend_from_slice(y_dot0);
    let mut y_ext = vec![0.0; 2 * n];

    let converter = FirstOrderConverter::new(equations);
    FirstOrderIntegrator::integrate(integrator, &converter, t0, &y0_ext, t, &mut y_ext)?;

    y.copy_from_slice(&y_ext[..n]);
    y_dot.copy_from_slice(&y_ext[n..]);
    Ok(())
}
