use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ode_rust::ode::nonstiff::interpolator::DormandPrince853StepInterpolator;
use ode_rust::ode::nonstiff::DormandPrince853Integrator;
use ode_rust::ode::sampling::StepInterpolator;
use ode_rust::ode::{ExpandableStatefulODE, FirstOrderDifferentialEquations};

/// y' = -y, y(0) = 1.
struct ExponentialDecay;

impl FirstOrderDifferentialEquations for ExponentialDecay {
    fn dimension(&self) -> usize {
        1
    }
    fn compute_derivatives(&self, _t: f64, y: &[f64], y_dot: &mut [f64]) {
        y_dot[0] = -y[0];
    }
}

/// Build an interpolator over one step of size h = 0.1 from t = 0, y = 1,
/// using the real integrator stage computation and the real interpolator.
fn make_interpolator(
    equations: &mut ExpandableStatefulODE,
) -> DormandPrince853StepInterpolator {
    let integrator = DormandPrince853Integrator::new(1e-10, 1.0, 1e-12, 1e-12);
    let h = 0.1;
    let y0 = vec![1.0];
    let mut y_dot_k = vec![vec![0.0; 1]; 13];
    let y1 = integrator.rk_step(equations.primary(), 0.0, &y0, h, &mut y_dot_k);

    let mut interpolator = DormandPrince853StepInterpolator::new();
    interpolator.reinitialize(
        &y0,
        Rc::new(RefCell::new(y_dot_k)),
        true,
        *equations.primary_mapper(),
        &equations.secondary_mappers(),
        Rc::new(Cell::new(0)),
        Rc::new(Cell::new(i32::MAX)),
    );
    interpolator.store_time(0.0);
    interpolator.shift();
    interpolator.set_current_state(&y1);
    interpolator.store_time(h);
    interpolator
}

#[test]
fn dense_output_matches_analytic_solution() {
    let decay = ExponentialDecay;
    let mut equations = ExpandableStatefulODE::new(&decay);
    equations.set_time(0.0);
    equations.set_primary_state(&[1.0]).unwrap();

    let mut interp = make_interpolator(&mut equations);

    // t = 0 -> exactly the previous state, derivative = f(t0, y0) = -1.
    interp.set_interpolated_time(0.0);
    let state = interp.interpolated_state(&mut equations).unwrap();
    assert_eq!(state[0], 1.0);
    let derivatives = interp.interpolated_derivatives(&mut equations).unwrap();
    assert!(
        (derivatives[0] + 1.0).abs() < 1e-12,
        "derivative at t=0: {}",
        derivatives[0]
    );

    // t = 0.05 -> theta = 0.5 (previous-state branch).
    interp.set_interpolated_time(0.05);
    let expected = (-0.05f64).exp();
    let state = interp.interpolated_state(&mut equations).unwrap();
    assert!(
        (state[0] - expected).abs() < 1e-9,
        "state at t=0.05: {}, expected {}",
        state[0],
        expected
    );
    let derivatives = interp.interpolated_derivatives(&mut equations).unwrap();
    assert!(
        (derivatives[0] + expected).abs() < 1e-9,
        "derivative at t=0.05: {}, expected {}",
        derivatives[0],
        -expected
    );

    // t = 0.075 -> theta = 0.75 (current-state branch, vectors cached).
    interp.set_interpolated_time(0.075);
    let expected = (-0.075f64).exp();
    let state = interp.interpolated_state(&mut equations).unwrap();
    assert!(
        (state[0] - expected).abs() < 1e-9,
        "state at t=0.075: {}, expected {}",
        state[0],
        expected
    );
    let derivatives = interp.interpolated_derivatives(&mut equations).unwrap();
    assert!(
        (derivatives[0] + expected).abs() < 1e-9,
        "derivative at t=0.075: {}, expected {}",
        derivatives[0],
        -expected
    );

    // t = 0.1 -> exactly the current state.
    interp.set_interpolated_time(0.1);
    let state = interp.interpolated_state(&mut equations).unwrap();
    let y1 = (-0.1f64).exp();
    assert!(
        (state[0] - y1).abs() < 1e-12,
        "state at t=0.1: {}, expected {}",
        state[0],
        y1
    );
}

#[test]
fn copy_is_independent() {
    let decay = ExponentialDecay;
    let mut equations = ExpandableStatefulODE::new(&decay);
    equations.set_time(0.0);
    equations.set_primary_state(&[1.0]).unwrap();

    let mut interp = make_interpolator(&mut equations);
    interp.set_interpolated_time(0.05);
    let mut copied = interp.copy(&mut equations).unwrap();

    // the copy keeps its interpolated time; the original can move on
    let expected = (-0.05f64).exp();
    let state = copied.interpolated_state(&mut equations).unwrap();
    assert!((state[0] - expected).abs() < 1e-9);

    interp.set_interpolated_time(0.075);
    let state = interp.interpolated_state(&mut equations).unwrap();
    let expected = (-0.075f64).exp();
    assert!((state[0] - expected).abs() < 1e-9);

    let state = copied.interpolated_state(&mut equations).unwrap();
    let expected = (-0.05f64).exp();
    assert!((state[0] - expected).abs() < 1e-9);
}
