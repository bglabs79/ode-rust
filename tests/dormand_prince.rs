use ode_rust::ode::nonstiff::embedded::EmbeddedRungeKuttaIntegrator;
use ode_rust::ode::nonstiff::DormandPrince853Integrator;
use ode_rust::ode::FirstOrderDifferentialEquations;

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
fn fixed_step_exponential_decay() {
    let integrator = DormandPrince853Integrator::new(1e-10, 1.0, 1e-12, 1e-12);
    let equations = ExponentialDecay;

    let mut t = 0.0;
    let mut y = vec![1.0];
    let h = 0.01;
    let mut y_dot_k: Vec<Vec<f64>> = (0..13).map(|_| vec![0.0; 1]).collect();

    while t < 1.0 - 1e-15 {
        let y1 = integrator.rk_step(&equations, t, &y, h, &mut y_dot_k);
        let err = integrator.estimate_error(&y_dot_k, &y, &y1, h);
        assert!(err.is_finite() && err >= 0.0);
        y = y1;
        t += h;
    }

    let expected = (-1.0f64).exp();
    assert!(
        (y[0] - expected).abs() < 1e-10,
        "y(1) = {}, expected {}",
        y[0],
        expected
    );
}

#[test]
fn butcher_tableau_shapes() {
    use ode_rust::ode::nonstiff::{STATIC_A, STATIC_B, STATIC_C};
    assert_eq!(STATIC_C.len(), 12);
    assert_eq!(STATIC_A.len(), 12);
    assert!(STATIC_A.iter().all(|r| r.len() == 12));
    assert_eq!(STATIC_B.len(), 13);
    // Propagation weights must sum to 1 (consistency of the RK method).
    let sum: f64 = STATIC_B.iter().sum();
    assert!((sum - 1.0).abs() < 1e-12, "sum(b) = {}", sum);
}
