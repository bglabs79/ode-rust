use ode_rust::ode::nonstiff::classical::ClassicalRungeKuttaIntegrator;
use ode_rust::ode::nonstiff::DormandPrince853Integrator;
use ode_rust::ode::{SecondOrderDifferentialEquations, SecondOrderIntegrator};

/// Harmonic oscillator: y'' = -y. With y(0) = 1, y'(0) = 0 the exact
/// solution is y(t) = cos(t), y'(t) = -sin(t).
struct HarmonicOscillator;

impl SecondOrderDifferentialEquations for HarmonicOscillator {
    fn dimension(&self) -> usize {
        1
    }
    fn compute_second_derivatives(&self, _t: f64, y: &[f64], _y_dot: &[f64], y_ddot: &mut [f64]) {
        y_ddot[0] = -y[0];
    }
}

#[test]
fn second_order_dp853_forward() {
    let mut integrator = DormandPrince853Integrator::new(1e-12, 1.0, 1e-10, 1e-10);
    let osc = HarmonicOscillator;
    let mut y = [0.0];
    let mut y_dot = [0.0];
    SecondOrderIntegrator::integrate(
        &mut integrator,
        &osc,
        0.0,
        &[1.0],
        &[0.0],
        1.0,
        &mut y,
        &mut y_dot,
    )
    .unwrap();
    assert!(
        (y[0] - 1.0f64.cos()).abs() < 1e-8,
        "y(1) = {}, expected {}",
        y[0],
        1.0f64.cos()
    );
    assert!(
        (y_dot[0] + 1.0f64.sin()).abs() < 1e-8,
        "y'(1) = {}, expected {}",
        y_dot[0],
        -1.0f64.sin()
    );
}

#[test]
fn second_order_dp853_backward() {
    let mut integrator = DormandPrince853Integrator::new(1e-12, 1.0, 1e-10, 1e-10);
    let osc = HarmonicOscillator;
    let mut y = [0.0];
    let mut y_dot = [0.0];
    SecondOrderIntegrator::integrate(
        &mut integrator,
        &osc,
        1.0,
        &[1.0f64.cos()],
        &[-1.0f64.sin()],
        0.0,
        &mut y,
        &mut y_dot,
    )
    .unwrap();
    assert!((y[0] - 1.0).abs() < 1e-8, "y(0) = {}", y[0]);
    assert!(y_dot[0].abs() < 1e-8, "y'(0) = {}", y_dot[0]);
}

#[test]
fn second_order_rk4_forward() {
    let mut integrator = ClassicalRungeKuttaIntegrator::new(0.001);
    let osc = HarmonicOscillator;
    let mut y = [0.0];
    let mut y_dot = [0.0];
    SecondOrderIntegrator::integrate(
        &mut integrator,
        &osc,
        0.0,
        &[1.0],
        &[0.0],
        1.0,
        &mut y,
        &mut y_dot,
    )
    .unwrap();
    assert!(
        (y[0] - 1.0f64.cos()).abs() < 1e-6,
        "y(1) = {}, expected {}",
        y[0],
        1.0f64.cos()
    );
    assert!(
        (y_dot[0] + 1.0f64.sin()).abs() < 1e-6,
        "y'(1) = {}, expected {}",
        y_dot[0],
        -1.0f64.sin()
    );
}
