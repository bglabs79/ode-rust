use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ode_rust::ode::events::{Action, EventHandler};
use ode_rust::ode::nonstiff::euler::{
    EulerIntegrator, EulerStepInterpolator, STATIC_A, STATIC_B, STATIC_C,
};
use ode_rust::ode::nonstiff::runge_kutta::RungeKuttaIntegrator;
use ode_rust::ode::sampling::StepInterpolator;
use ode_rust::ode::{
    ExpandableStatefulODE, FirstOrderDifferentialEquations, FirstOrderIntegrator, ODEIntegrator,
    SecondOrderDifferentialEquations, SecondOrderIntegrator,
};

struct ExponentialDecay;

impl FirstOrderDifferentialEquations for ExponentialDecay {
    fn dimension(&self) -> usize {
        1
    }

    fn compute_derivatives(&self, _t: f64, y: &[f64], y_dot: &mut [f64]) {
        y_dot[0] = -y[0];
    }
}

struct LinearTime;

impl FirstOrderDifferentialEquations for LinearTime {
    fn dimension(&self) -> usize {
        1
    }

    fn compute_derivatives(&self, _t: f64, _y: &[f64], y_dot: &mut [f64]) {
        y_dot[0] = 1.0;
    }
}

struct ZeroAcceleration;

struct StopAt055;

impl EventHandler for StopAt055 {
    fn init(&mut self, _t0: f64, _y0: &[f64], _t: f64) {}

    fn g(&self, _t: f64, y: &[f64]) -> f64 {
        y[0] - 0.55
    }

    fn event_occurred(&mut self, _t: f64, _y: &[f64], _increasing: bool) -> Action {
        Action::Stop
    }

    fn reset_state(&mut self, _t: f64, _y: &mut [f64]) {}
}

impl SecondOrderDifferentialEquations for ZeroAcceleration {
    fn dimension(&self) -> usize {
        1
    }

    fn compute_second_derivatives(&self, _t: f64, _y: &[f64], _y_dot: &[f64], y_ddot: &mut [f64]) {
        y_ddot[0] = 0.0;
    }
}

#[test]
fn tableau_and_single_step_match_euler() {
    let integrator = EulerIntegrator::new(-0.1);
    assert_eq!(integrator.step, 0.1);
    assert_eq!(integrator.order(), 1);
    assert_eq!(integrator.stages(), 1);
    assert!(STATIC_C.is_empty());
    assert!(STATIC_A.is_empty());
    assert_eq!(STATIC_B, [1.0]);

    let decay = ExponentialDecay;
    let forward = integrator.single_step(&decay, 0.0, &[1.0], 0.1);
    assert!((forward[0] - 0.9).abs() < 1e-15);
    let backward = integrator.single_step(&decay, 0.1, &[1.0], 0.0);
    assert!((backward[0] - 1.1).abs() < 1e-15);
}

#[test]
fn integrate_forward_and_backward() {
    let decay = ExponentialDecay;
    let mut integrator = EulerIntegrator::new(0.1);
    let mut y = [0.0];
    let t =
        FirstOrderIntegrator::integrate(&mut integrator, &decay, 0.0, &[1.0], 1.0, &mut y).unwrap();
    assert!((t - 1.0).abs() < 1e-15);
    let expected = 0.9f64.powi(10);
    assert!((y[0] - expected).abs() < 1e-12);

    let linear = LinearTime;
    let mut backward_integrator = EulerIntegrator::new(0.1);
    let mut backward_y = [0.0];
    let t = FirstOrderIntegrator::integrate(
        &mut backward_integrator,
        &linear,
        1.0,
        &[1.0],
        0.0,
        &mut backward_y,
    )
    .unwrap();
    assert!(t.abs() < 1e-15);
    assert!(backward_y[0].abs() < 1e-12);
}

fn make_interpolator(equations: &mut ExpandableStatefulODE) -> EulerStepInterpolator {
    let y0 = vec![1.0];
    let y1 = vec![0.9];
    let mut interpolator = EulerStepInterpolator::new();
    interpolator.reinitialize(
        &y0,
        Rc::new(RefCell::new(vec![vec![-1.0]])),
        true,
        *equations.primary_mapper(),
        &equations.secondary_mappers(),
        Rc::new(Cell::new(0)),
        Rc::new(Cell::new(i32::MAX)),
    );
    interpolator.store_time(0.0);
    interpolator.shift();
    interpolator.set_current_state(&y1);
    interpolator.store_time(0.1);
    interpolator
}

#[test]
fn dense_output_uses_linear_interpolation() {
    let decay = ExponentialDecay;
    let mut equations = ExpandableStatefulODE::new(&decay);
    equations.set_time(0.0);
    equations.set_primary_state(&[1.0]).unwrap();
    let mut interpolator = make_interpolator(&mut equations);

    for (time, expected) in [(0.0, 1.0), (0.05, 0.95), (0.075, 0.925), (0.1, 0.9)] {
        interpolator.set_interpolated_time(time);
        let state = interpolator.interpolated_state(&mut equations).unwrap();
        assert!((state[0] - expected).abs() < 1e-15);
        let derivatives = interpolator
            .interpolated_derivatives(&mut equations)
            .unwrap();
        assert!((derivatives[0] + 1.0).abs() < 1e-15);
    }
}

#[test]
fn dense_output_copy_is_independent() {
    let decay = ExponentialDecay;
    let mut equations = ExpandableStatefulODE::new(&decay);
    equations.set_time(0.0);
    equations.set_primary_state(&[1.0]).unwrap();
    let mut interpolator = make_interpolator(&mut equations);
    interpolator.set_interpolated_time(0.05);
    let mut copied = interpolator.copy(&mut equations).unwrap();

    interpolator.set_interpolated_time(0.075);
    let state = interpolator.interpolated_state(&mut equations).unwrap();
    assert!((state[0] - 0.925).abs() < 1e-15);
    let copied_state = copied.interpolated_state(&mut equations).unwrap();
    assert!((copied_state[0] - 0.95).abs() < 1e-15);
}

#[test]
fn events_use_linear_dense_output() {
    let linear = LinearTime;
    let mut integrator = EulerIntegrator::new(0.2);
    integrator.add_event_handler(Box::new(StopAt055), 0.1, 1e-10, 100);
    let mut y = [0.0];
    let t = FirstOrderIntegrator::integrate(&mut integrator, &linear, 0.0, &[0.0], 1.0, &mut y)
        .unwrap();
    assert!((t - 0.55).abs() < 1e-8);
    assert!((y[0] - 0.55).abs() < 1e-8);
}

#[test]
fn second_order_integration_uses_converter() {
    let equations = ZeroAcceleration;
    let mut integrator = EulerIntegrator::new(0.1);
    let mut y = [0.0];
    let mut y_dot = [0.0];
    SecondOrderIntegrator::integrate(
        &mut integrator,
        &equations,
        0.0,
        &[1.0],
        &[2.0],
        1.0,
        &mut y,
        &mut y_dot,
    )
    .unwrap();
    assert!((y[0] - 3.0).abs() < 1e-12);
    assert!((y_dot[0] - 2.0).abs() < 1e-12);

    let mut backward_integrator = EulerIntegrator::new(0.1);
    let mut backward_y = [0.0];
    let mut backward_y_dot = [0.0];
    SecondOrderIntegrator::integrate(
        &mut backward_integrator,
        &equations,
        1.0,
        &[3.0],
        &[2.0],
        0.0,
        &mut backward_y,
        &mut backward_y_dot,
    )
    .unwrap();
    assert!((backward_y[0] - 1.0).abs() < 1e-12);
    assert!((backward_y_dot[0] - 2.0).abs() < 1e-12);
}
