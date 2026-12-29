use ode_rust::ode::events::{Action, EventHandler};
use ode_rust::ode::nonstiff::DormandPrince853Integrator;
use ode_rust::ode::{FirstOrderDifferentialEquations, FirstOrderIntegrator, ODEIntegrator};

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
fn integrate_without_events() {
    let mut integrator = DormandPrince853Integrator::new(1e-12, 1.0, 1e-10, 1e-10);
    let decay = ExponentialDecay;
    let mut y = [0.0];
    let t = FirstOrderIntegrator::integrate(&mut integrator, &decay, 0.0, &[1.0], 1.0, &mut y)
        .unwrap();
    assert!((t - 1.0).abs() < 1e-15, "stop time = {}", t);
    let expected = (-1.0f64).exp();
    assert!(
        (y[0] - expected).abs() < 1e-8,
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
    let mut integrator = DormandPrince853Integrator::new(1e-12, 1.0, 1e-10, 1e-10);
    integrator.add_event_handler(Box::new(StopAtHalf), 0.1, 1e-10, 100);
    let decay = ExponentialDecay;
    let mut y = [0.0];
    let t = FirstOrderIntegrator::integrate(&mut integrator, &decay, 0.0, &[1.0], 1.0, &mut y)
        .unwrap();
    let expected_t = 2.0f64.ln();
    assert!(
        (t - expected_t).abs() < 1e-6,
        "stop time = {}, expected {}",
        t,
        expected_t
    );
    assert!((y[0] - 0.5).abs() < 1e-6, "y at stop = {}", y[0]);
}

/// Event: y crosses 0.5, integration continues.
struct ContinueAtHalf;

impl EventHandler for ContinueAtHalf {
    fn init(&mut self, _t0: f64, _y0: &[f64], _t: f64) {}
    fn g(&self, _t: f64, y: &[f64]) -> f64 {
        y[0] - 0.5
    }
    fn event_occurred(&mut self, _t: f64, _y: &[f64], _increasing: bool) -> Action {
        Action::Continue
    }
    fn reset_state(&mut self, _t: f64, _y: &mut [f64]) {}
}

#[test]
fn integrate_with_continue_event() {
    let mut integrator = DormandPrince853Integrator::new(1e-12, 1.0, 1e-10, 1e-10);
    integrator.add_event_handler(Box::new(ContinueAtHalf), 0.1, 1e-10, 100);
    let decay = ExponentialDecay;
    let mut y = [0.0];
    let t = FirstOrderIntegrator::integrate(&mut integrator, &decay, 0.0, &[1.0], 1.0, &mut y)
        .unwrap();
    assert!((t - 1.0).abs() < 1e-15, "stop time = {}", t);
    let expected = (-1.0f64).exp();
    assert!(
        (y[0] - expected).abs() < 1e-8,
        "y(1) = {}, expected {}",
        y[0],
        expected
    );
}

/// Backward integration: y' = -y from t = 1, y = e^-1 back to t = 0.
#[test]
fn integrate_backward() {
    let mut integrator = DormandPrince853Integrator::new(1e-12, 1.0, 1e-10, 1e-10);
    let decay = ExponentialDecay;
    let mut y = [0.0];
    let t = FirstOrderIntegrator::integrate(
        &mut integrator,
        &decay,
        1.0,
        &[(-1.0f64).exp()],
        0.0,
        &mut y,
    )
    .unwrap();
    assert!(t.abs() < 1e-15, "stop time = {}", t);
    assert!(
        (y[0] - 1.0).abs() < 1e-8,
        "y(0) = {}, expected 1",
        y[0]
    );
}
