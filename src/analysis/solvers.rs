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

use crate::ode::OdeError;

/// Default relative accuracy used by the solvers.
pub const DEFAULT_RELATIVE_ACCURACY: f64 = 1.0e-12;

/// Side of the exact root where the solution should lie.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllowedSolution {
    AnySide,
    LeftSide,
    RightSide,
}

/// A univariate real solver for root-finding.
///
/// Rust adaptation of the Java `UnivariateSolver` hierarchy: the
/// `BracketedUnivariateSolver` / `PegasusSolver` / `UnivariateSolverUtils`
/// distinction is folded into `solve_with_side`, whose default implementation
/// simply ignores the requested side. Implementations that can honor a side
/// (bracketing solvers) should override it. The function passed to the solver
/// returns `Result` and solvers must propagate its errors.
pub trait UnivariateSolver {
    fn solve(
        &mut self,
        max_iteration_count: i32,
        f: &mut dyn FnMut(f64) -> Result<f64, OdeError>,
        min: f64,
        max: f64,
    ) -> Result<f64, OdeError> {
        self.solve_with_side(max_iteration_count, f, min, max, AllowedSolution::AnySide)
    }

    fn solve_with_side(
        &mut self,
        max_iteration_count: i32,
        f: &mut dyn FnMut(f64) -> Result<f64, OdeError>,
        min: f64,
        max: f64,
        allowed: AllowedSolution,
    ) -> Result<f64, OdeError>;

    fn absolute_accuracy(&self) -> f64;
    fn relative_accuracy(&self) -> f64;
    fn evaluations(&self) -> i32;
}

/// Bisection root finder with side selection.
///
/// This is NOT a port of `BracketingNthOrderBrentSolver` (not provided); it is
/// a simple, correct stand-in used as the default event solver. After
/// convergence the root is known to lie in `[a, b]`, so `RightSide` returns
/// `b` (at or past the root) and `LeftSide` returns `a`.
pub struct BisectionSolver {
    absolute_accuracy: f64,
    relative_accuracy: f64,
    evaluations: i32,
}

impl BisectionSolver {
    pub fn new(absolute_accuracy: f64, relative_accuracy: f64) -> Self {
        BisectionSolver {
            absolute_accuracy,
            relative_accuracy,
            evaluations: 0,
        }
    }
}

impl UnivariateSolver for BisectionSolver {
    fn solve_with_side(
        &mut self,
        max_iteration_count: i32,
        f: &mut dyn FnMut(f64) -> Result<f64, OdeError>,
        min: f64,
        max: f64,
        allowed: AllowedSolution,
    ) -> Result<f64, OdeError> {
        let (mut a, mut b) = (min, max);
        let mut fa = f(a)?;
        let fb = f(b)?;
        self.evaluations += 2;

        if fa == 0.0 {
            return Ok(a);
        }
        if fb == 0.0 {
            return Ok(b);
        }
        if fa.signum() == fb.signum() {
            return Err(OdeError::NoBracketing(format!(
                "function values at {} and {} have the same sign",
                a, b
            )));
        }

        for _ in 0..max_iteration_count {
            let mid = 0.5 * (a + b);
            let fm = f(mid)?;
            self.evaluations += 1;

            if fm == 0.0 {
                return Ok(mid);
            }
            if fa.signum() != fm.signum() {
                b = mid;
            } else {
                a = mid;
                fa = fm;
            }
            let tol = self
                .absolute_accuracy
                .max(self.relative_accuracy * mid.abs());
            if (b - a).abs() <= tol {
                break;
            }
        }

        Ok(match allowed {
            AllowedSolution::RightSide => b,
            AllowedSolution::LeftSide => a,
            AllowedSolution::AnySide => 0.5 * (a + b),
        })
    }

    fn absolute_accuracy(&self) -> f64 {
        self.absolute_accuracy
    }
    fn relative_accuracy(&self) -> f64 {
        self.relative_accuracy
    }
    fn evaluations(&self) -> i32 {
        self.evaluations
    }
}
