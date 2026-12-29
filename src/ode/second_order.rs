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
//! Rust adaptation of the Java `FirstOrderConverter` (not ported): a second
//! order problem is converted to a first order one with the extended state
//! `[y, yDot]`, whose derivatives are `[yDot, yDDot]`.

use super::{
    FirstOrderDifferentialEquations, FirstOrderIntegrator, OdeError,
    SecondOrderDifferentialEquations,
};

/// Adapter exposing a second order problem as a first order one.
pub struct SecondOrderAdapter<'a> {
    inner: &'a dyn SecondOrderDifferentialEquations,
}

impl<'a> SecondOrderAdapter<'a> {
    pub fn new(inner: &'a dyn SecondOrderDifferentialEquations) -> Self {
        SecondOrderAdapter { inner }
    }
}

impl FirstOrderDifferentialEquations for SecondOrderAdapter<'_> {
    fn dimension(&self) -> usize {
        2 * self.inner.dimension()
    }

    fn compute_derivatives(&self, t: f64, y: &[f64], y_dot: &mut [f64]) {
        let n = self.inner.dimension();
        let (y_part, ydot_part) = y.split_at(n);
        let (d_y, d_ydot) = y_dot.split_at_mut(n);
        d_y.copy_from_slice(ydot_part);
        self.inner
            .compute_second_derivatives(t, y_part, ydot_part, d_ydot);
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

    let adapter = SecondOrderAdapter::new(equations);
    FirstOrderIntegrator::integrate(integrator, &adapter, t0, &y0_ext, t, &mut y_ext)?;

    y.copy_from_slice(&y_ext[..n]);
    y_dot.copy_from_slice(&y_ext[n..]);
    Ok(())
}
