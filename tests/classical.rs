use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ode_rust::ode::events::{Action, EventHandler};
use ode_rust::ode::nonstiff::classical::{
    ClassicalRungeKuttaIntegrator, ClassicalRungeKuttaStepInterpolator, STATIC_A, STATIC_B,
    STATIC_C,
};
use ode_rust::ode::nonstiff::runge_kutta::RungeKuttaIntegrator;
use ode_rust::ode::sampling::StepInterpolator;
use ode_rust::ode::{
    ExpandableStatefulODE, FirstOrderDifferentialEquations, FirstOrderIntegrator, ODEIntegrator,
};

/// y' = -y, y(0) = 1, exact solution y(t) = exp(-t).
struct ExponentialDecay;

impl FirstOrderDifferentialEquations for ExponentialDecay {
    fn dimension(&self) -> usize {
        1
    }
    fn compute_derivatives(&self, _t: f64, y: &[f64], y_dot: &mut [f64]) {
        y_dot[0] = -y[0];
    }
}

#[test]
fn butcher_tableau_is_consistent() {
    let integrator = ClassicalRungeKuttaIntegrator::new(0.01);
    assert_eq!(integrator.step, 0.01);
    assert_eq!(integrator.order(), 4);
    assert_eq!(integrator.stages(), 4);

    // Propagation weights sum to 1 (consistency of the RK method).
    let sum_b: f64 = STATIC_B.iter().sum();
    assert!((sum_b - 1.0).abs() < 1e-15, "sum(b) = {}", sum_b);

    // Each internal-weights row sums to the corresponding time step c
    // (row-sum condition of the Butcher tableau).
    for (row, &c) in STATIC_A.iter().zip(STATIC_C.iter()) {
        let sum: f64 = row.iter().sum();
        assert!((sum - c).abs() < 1e-15, "row sum {} != c {}", sum, c);
    }
}

#[test]
fn single_step_matches_stability_polynomial() {
    let integrator = ClassicalRungeKuttaIntegrator::new(0.01);
    let decay = ExponentialDecay;

    // One step of size h: RK4 applies the stability polynomial
    // R(h) = 1 - h + h^2/2 - h^3/6 + h^4/24 to y' = -y.
    let h = 0.1;
    let y = integrator.single_step(&decay, 0.0, &[1.0], h);
    let expected = 1.0 - h + h * h / 2.0 - h * h * h / 6.0 + h * h * h * h / 24.0;
    assert!(
        (y[0] - expected).abs() < 1e-15,
        "single step = {}, expected {}",
        y[0],
        expected
    );

    // backward step: h < 0
    let y = integrator.single_step(&decay, 0.1, &[1.0], 0.0);
    let h = -0.1;
    let expected = 1.0 - h + h * h / 2.0 - h * h * h / 6.0 + h * h * h * h / 24.0;
    assert!((y[0] - expected).abs() < 1e-15);
}

#[test]
fn integrate_without_events() {
    let mut integrator = ClassicalRungeKuttaIntegrator::new(0.01);
    let decay = ExponentialDecay;
    let mut y = [0.0];
    let t = FirstOrderIntegrator::integrate(&mut integrator, &decay, 0.0, &[1.0], 1.0, &mut y)
        .unwrap();
    assert!((t - 1.0).abs() < 1e-15, "stop time = {}", t);
    let expected = (-1.0f64).exp();
    assert!(
        (y[0] - expected).abs() < 1e-6,
        "y(1) = {}, expected {}",
        y[0],
        expected
    );
}

/// Event: y crosses 0.5 (t = ln 2), stop integration.
struct StopAtHalf;

impl EventHandler for StopAtHalf {
    fn init(&mut self, _t0: f64, _y0: &[f64], _t: f64) {}
    fn g(&self, _t: f64, y: &[f64]) -> f64 {
        y[0] - 0.5
    }
    fn event_occurred(&mut self, _t: f64, _y: &[f64], _increasing: bool) -> Action {
        Action::Stop
    }
    fn reset_state(&mut self, _t: f64, _y: &mut [f64]) {}
}

#[test]
fn integrate_with_stop_event() {
    let mut integrator = ClassicalRungeKuttaIntegrator::new(0.01);
    integrator.add_event_handler(Box::new(StopAtHalf), 0.1, 1e-10, 100);
    let decay = ExponentialDecay;
    let mut y = [0.0];
    let t = FirstOrderIntegrator::integrate(&mut integrator, &decay, 0.0, &[1.0], 1.0, &mut y)
        .unwrap();
    let expected_t = 2.0f64.ln();
    assert!(
        (t - expected_t).abs() < 1e-4,
        "stop time = {}, expected {}",
        t,
        expected_t
    );
    assert!((y[0] - 0.5).abs() < 1e-4, "y at stop = {}", y[0]);
}

/// Compute the RK4 stages of one step, for driving the interpolator directly.
fn rk4_stages(t0: f64, y0: &[f64], h: f64) -> (Vec<f64>, Vec<Vec<f64>>) {
    let decay = ExponentialDecay;
    let dim = y0.len();
    let mut y_dot_k = vec![vec![0.0; dim]; 4];
    let mut y_tmp = y0.to_vec();
    decay.compute_derivatives(t0, y0, &mut y_dot_k[0]);
    for k in 1..4 {
        for j in 0..dim {
            let mut sum = STATIC_A[k - 1][0] * y_dot_k[0][j];
            for l in 1..k {
                sum += STATIC_A[k - 1][l] * y_dot_k[l][j];
            }
            y_tmp[j] = y0[j] + h * sum;
        }
        decay.compute_derivatives(t0 + STATIC_C[k - 1] * h, &y_tmp, &mut y_dot_k[k]);
    }
    let mut y1 = y0.to_vec();
    for j in 0..dim {
        let mut sum = STATIC_B[0] * y_dot_k[0][j];
        for l in 1..4 {
            sum += STATIC_B[l] * y_dot_k[l][j];
        }
        y1[j] += h * sum;
    }
    (y1, y_dot_k)
}

#[test]
fn dense_output_matches_analytic_solution() {
    let decay = ExponentialDecay;
    let mut equations = ExpandableStatefulODE::new(&decay);
    equations.set_time(0.0);
    equations.set_primary_state(&[1.0]).unwrap();

    let h = 0.1;
    let y0 = vec![1.0];
    let (y1, y_dot_k) = rk4_stages(0.0, &y0, h);

    let mut interp = ClassicalRungeKuttaStepInterpolator::new();
    interp.reinitialize(
        &y0,
        Rc::new(RefCell::new(y_dot_k)),
        true,
        *equations.primary_mapper(),
        &equations.secondary_mappers(),
        Rc::new(Cell::new(0)),
        Rc::new(Cell::new(i32::MAX)),
    );
    interp.store_time(0.0);
    interp.shift();
    interp.set_current_state(&y1);
    interp.store_time(h);

    // t = 0 -> exactly the previous state, derivative = f(t0, y0) = -1.
    interp.set_interpolated_time(0.0);
    let state = interp.interpolated_state(&mut equations).unwrap();
    assert_eq!(state[0], 1.0);
    let derivatives = interp.interpolated_derivatives(&mut equations).unwrap();
    assert!((derivatives[0] + 1.0).abs() < 1e-12);

    // t = 0.05 -> theta = 0.5 (previous-state branch).
    // The exact value of the interpolation formula for these stages is
    // 913179/960000 = 0.951228125 (verified by hand from the Java formulas);
    // the gap to exp(-0.05) is the genuine RK4 dense-output error at h = 0.1.
    interp.set_interpolated_time(0.05);
    let state = interp.interpolated_state(&mut equations).unwrap();
    assert!(
        (state[0] - 0.951228125).abs() < 1e-12,
        "state at t=0.05: {}, expected 0.951228125",
        state[0]
    );
    assert!(
        (state[0] - (-0.05f64).exp()).abs() < 1e-5,
        "state at t=0.05: {}, expected {}",
        state[0],
        (-0.05f64).exp()
    );
    let derivatives = interp.interpolated_derivatives(&mut equations).unwrap();
    assert!(
        (derivatives[0] + 0.95125).abs() < 1e-12,
        "derivative at t=0.05: {}, expected -0.95125",
        derivatives[0]
    );

    // t = 0.075 -> theta = 0.75 (current-state branch); exact formula value
    // 7125060/7680000 = 0.9277421875.
    interp.set_interpolated_time(0.075);
    let state = interp.interpolated_state(&mut equations).unwrap();
    assert!(
        (state[0] - 0.9277421875).abs() < 1e-12,
        "state at t=0.075: {}, expected 0.9277421875",
        state[0]
    );
    assert!(
        (state[0] - (-0.075f64).exp()).abs() < 1e-5,
        "state at t=0.075: {}, expected {}",
        state[0],
        (-0.075f64).exp()
    );

    // t = 0.1 -> exactly the current state.
    interp.set_interpolated_time(0.1);
    let state = interp.interpolated_state(&mut equations).unwrap();
    assert_eq!(state[0], y1[0]);
}
