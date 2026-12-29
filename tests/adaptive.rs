use ode_rust::ode::integrator::HasControl;
use ode_rust::ode::nonstiff::embedded::EmbeddedRungeKuttaIntegrator;
use ode_rust::ode::nonstiff::DormandPrince853Integrator;
use ode_rust::ode::{
    ExpandableStatefulODE, FirstOrderDifferentialEquations, FirstOrderIntegrator, OdeError,
    ODEIntegrator,
};

/// y' = -y.
struct ExponentialDecay;

impl FirstOrderDifferentialEquations for ExponentialDecay {
    fn dimension(&self) -> usize {
        1
    }
    fn compute_derivatives(&self, _t: f64, y: &[f64], y_dot: &mut [f64]) {
        y_dot[0] = -y[0];
    }
}

fn make_equations(decay: &ExponentialDecay) -> ExpandableStatefulODE<'_> {
    let mut equations = ExpandableStatefulODE::new(decay);
    equations.set_time(0.0);
    equations.set_primary_state(&[1.0]).unwrap();
    equations
}

#[test]
fn constructor_resets_internal_state() {
    let integrator = DormandPrince853Integrator::new(0.01, 0.5, 1e-8, 1e-8);
    let control = integrator.control();
    assert!(control.step_start.is_nan());
    assert_eq!(control.step_size, (0.01f64 * 0.5).sqrt());
    assert_eq!(control.initial_step, -1.0);
    assert_eq!(integrator.min_step(), 0.01);
    assert_eq!(integrator.max_step(), 0.5);
}

#[test]
fn filter_step_bounds() {
    let integrator = DormandPrince853Integrator::new(0.01, 0.5, 1e-8, 1e-8);

    assert_eq!(integrator.filter_step(0.1, true, false).unwrap(), 0.1);
    assert_eq!(integrator.filter_step(-0.1, false, false).unwrap(), -0.1);
    // below the minimal step: silently increased when accept_small
    assert_eq!(integrator.filter_step(0.001, true, true).unwrap(), 0.01);
    assert_eq!(integrator.filter_step(0.001, false, true).unwrap(), -0.01);
    // above the maximal step: clamped
    assert_eq!(integrator.filter_step(1.0, true, false).unwrap(), 0.5);
    assert_eq!(integrator.filter_step(-1.0, false, false).unwrap(), -0.5);
    // below the minimal step and not accepted: exception
    assert!(matches!(
        integrator.filter_step(0.001, true, false),
        Err(OdeError::NumberIsTooSmall(_))
    ));
}

#[test]
fn initialize_step_automatic() {
    let mut integrator = DormandPrince853Integrator::new(1e-10, 1.0, 1e-10, 1e-10);
    let decay = ExponentialDecay;
    let mut equations = make_equations(&decay);

    let y0 = [1.0];
    let y_dot0 = [-1.0];
    let scale = [2e-10]; // absTol + relTol * |y|
    let mut y1 = [0.0];
    let mut y_dot1 = [0.0];

    let h = integrator
        .initialize_step(&mut equations, true, 8, &scale, 0.0, &y0, &y_dot0, &mut y1, &mut y_dot1)
        .unwrap();
    assert!(h > 0.0 && h <= 1.0 && h >= 1e-10, "h = {}", h);
    // The Euler step uses the rough first guess h = 0.01 * ||y/scale|| /
    // ||y'/scale|| = 0.01 here (both norms are equal); the returned step is
    // then refined and clamped, so it differs from the Euler step.
    assert!((y1[0] - 0.99).abs() < 1e-15, "y1 = {}", y1[0]);
    assert!((y_dot1[0] + y1[0]).abs() < 1e-15);
    assert_eq!(integrator.evaluations(), 1);

    // backward integration gives a negative step
    let h = integrator
        .initialize_step(&mut equations, false, 8, &scale, 0.0, &y0, &y_dot0, &mut y1, &mut y_dot1)
        .unwrap();
    assert!(h < 0.0, "h = {}", h);
}

#[test]
fn initialize_step_user_supplied() {
    let mut integrator = DormandPrince853Integrator::new(1e-10, 1.0, 1e-10, 1e-10);
    let decay = ExponentialDecay;
    let mut equations = make_equations(&decay);

    integrator.set_initial_step_size(0.05);
    let mut y1 = [0.0];
    let mut y_dot1 = [0.0];
    let h = integrator
        .initialize_step(
            &mut equations,
            true,
            8,
            &[2e-10],
            0.0,
            &[1.0],
            &[-1.0],
            &mut y1,
            &mut y_dot1,
        )
        .unwrap();
    assert_eq!(h, 0.05);
    // no derivative evaluation when the user step is used
    assert_eq!(integrator.evaluations(), 0);

    let h = integrator
        .initialize_step(
            &mut equations,
            false,
            8,
            &[2e-10],
            0.0,
            &[1.0],
            &[-1.0],
            &mut y1,
            &mut y_dot1,
        )
        .unwrap();
    assert_eq!(h, -0.05);

    // out-of-range user step is ignored
    integrator.set_initial_step_size(10.0);
    assert_eq!(integrator.control().initial_step, -1.0);
}

#[test]
fn sanity_checks_span_and_tolerances() {
    let mut integrator = DormandPrince853Integrator::new(1e-10, 1.0, 1e-10, 1e-10);
    let decay = ExponentialDecay;
    let equations = make_equations(&decay);

    integrator.sanity_checks(&equations, 1.0).unwrap();
    assert_eq!(integrator.control().main_set_dimension, 1);

    // zero-length integration span
    assert!(matches!(
        integrator.sanity_checks(&equations, 0.0),
        Err(OdeError::NumberIsTooSmall(_))
    ));

    // vector tolerances of the wrong dimension
    let mut integrator =
        DormandPrince853Integrator::new_vec(1e-10, 1.0, vec![1e-8, 1e-8], vec![1e-8, 1e-8]);
    assert!(matches!(
        integrator.sanity_checks(&equations, 1.0),
        Err(OdeError::DimensionMismatch(_))
    ));
}

#[test]
fn evaluations_counter_and_limit() {
    let mut integrator = DormandPrince853Integrator::new(1e-10, 1.0, 1e-10, 1e-10);
    let decay = ExponentialDecay;
    let mut equations = make_equations(&decay);
    let mut y_dot = [0.0];

    integrator
        .compute_derivatives(&mut equations, 0.0, &[1.0], &mut y_dot)
        .unwrap();
    assert_eq!(y_dot[0], -1.0);
    assert_eq!(integrator.evaluations(), 1);

    integrator.set_max_evaluations(1);
    assert!(matches!(
        integrator.compute_derivatives(&mut equations, 0.0, &[1.0], &mut y_dot),
        Err(OdeError::MaxCountExceeded(_))
    ));

    // negative values mean almost unlimited evaluations
    integrator.set_max_evaluations(-1);
    assert_eq!(integrator.max_evaluations(), i32::MAX);
}

#[test]
fn ivp_wrapper_dimension_checks() {
    let mut integrator = DormandPrince853Integrator::new(1e-10, 1.0, 1e-10, 1e-10);
    let decay = ExponentialDecay;

    let mut y = [0.0];
    assert!(matches!(
        FirstOrderIntegrator::integrate(&mut integrator, &decay, 0.0, &[1.0, 2.0], 1.0, &mut y),
        Err(OdeError::DimensionMismatch(_))
    ));
    assert!(matches!(
        FirstOrderIntegrator::integrate(&mut integrator, &decay, 0.0, &[1.0], 1.0, &mut [0.0; 2]),
        Err(OdeError::DimensionMismatch(_))
    ));
}
