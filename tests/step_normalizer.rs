use std::cell::RefCell;
use std::rc::Rc;

use ode_rust::ode::nonstiff::classical::ClassicalRungeKuttaIntegrator;
use ode_rust::ode::nonstiff::DormandPrince853Integrator;
use ode_rust::ode::sampling::{
    FixedStepHandler, StepNormalizer, StepNormalizerBounds, StepNormalizerMode,
};
use ode_rust::ode::{FirstOrderDifferentialEquations, FirstOrderIntegrator, ODEIntegrator};

#[derive(Debug)]
struct RecordedStep {
    t: f64,
    y: Vec<f64>,
    y_dot: Vec<f64>,
    is_last: bool,
}

#[derive(Default)]
struct Log {
    inits: Vec<(f64, Vec<f64>, f64)>,
    steps: Vec<RecordedStep>,
}

struct Recorder(Rc<RefCell<Log>>);

impl FixedStepHandler for Recorder {
    fn init(&mut self, t0: f64, y0: &[f64], t: f64) {
        self.0.borrow_mut().inits.push((t0, y0.to_vec(), t));
    }

    fn handle_step(&mut self, t: f64, y: &[f64], y_dot: &[f64], is_last: bool) {
        self.0.borrow_mut().steps.push(RecordedStep {
            t,
            y: y.to_vec(),
            y_dot: y_dot.to_vec(),
            is_last,
        });
    }
}

struct TimeEquation;

impl FirstOrderDifferentialEquations for TimeEquation {
    fn dimension(&self) -> usize {
        1
    }

    fn compute_derivatives(&self, _t: f64, _y: &[f64], y_dot: &mut [f64]) {
        y_dot[0] = 1.0;
    }
}

fn run(
    start: f64,
    end: f64,
    integrator_step: f64,
    normalized_step: f64,
    mode: StepNormalizerMode,
    bounds: StepNormalizerBounds,
) -> Rc<RefCell<Log>> {
    let log = Rc::new(RefCell::new(Log::default()));
    let normalizer = StepNormalizer::with_mode_and_bounds(
        normalized_step,
        Recorder(Rc::clone(&log)),
        mode,
        bounds,
    );
    let mut integrator = ClassicalRungeKuttaIntegrator::new(integrator_step);
    integrator.add_step_handler(Box::new(normalizer));
    let mut y = [start];
    FirstOrderIntegrator::integrate(&mut integrator, &TimeEquation, start, &[start], end, &mut y)
        .unwrap();
    log
}

fn assert_times(log: &Rc<RefCell<Log>>, expected: &[f64]) {
    let log = log.borrow();
    assert_eq!(
        log.steps.len(),
        expected.len(),
        "recorded steps: {:?}",
        log.steps
    );
    for (step, expected) in log.steps.iter().zip(expected) {
        assert!(
            (step.t - expected).abs() < 1e-8,
            "time {} != expected {}; all steps: {:?}",
            step.t,
            expected,
            log.steps
        );
    }
    assert_eq!(
        log.steps.iter().filter(|step| step.is_last).count(),
        1,
        "exactly one final callback expected: {:?}",
        log.steps
    );
    assert!(log.steps.last().unwrap().is_last);
}

fn check_cases(
    start: f64,
    end: f64,
    mode: StepNormalizerMode,
    cases: &[(StepNormalizerBounds, &[f64])],
) {
    for &(bounds, expected) in cases {
        let log = run(start, end, 0.7, 0.5, mode, bounds);
        assert_times(&log, expected);
    }
}

#[test]
fn increment_forward_bounds_match_java_examples() {
    check_cases(
        0.3,
        3.1,
        StepNormalizerMode::Increment,
        &[
            (StepNormalizerBounds::Neither, &[0.8, 1.3, 1.8, 2.3, 2.8]),
            (StepNormalizerBounds::First, &[0.3, 0.8, 1.3, 1.8, 2.3, 2.8]),
            (StepNormalizerBounds::Last, &[0.8, 1.3, 1.8, 2.3, 2.8, 3.1]),
            (
                StepNormalizerBounds::Both,
                &[0.3, 0.8, 1.3, 1.8, 2.3, 2.8, 3.1],
            ),
        ],
    );
}

#[test]
fn multiples_forward_bounds_match_java_examples() {
    check_cases(
        0.3,
        3.1,
        StepNormalizerMode::Multiples,
        &[
            (
                StepNormalizerBounds::Neither,
                &[0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
            ),
            (
                StepNormalizerBounds::First,
                &[0.3, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
            ),
            (
                StepNormalizerBounds::Last,
                &[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.1],
            ),
            (
                StepNormalizerBounds::Both,
                &[0.3, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.1],
            ),
        ],
    );
}

#[test]
fn increment_backward_bounds_match_java_examples() {
    check_cases(
        3.1,
        0.3,
        StepNormalizerMode::Increment,
        &[
            (StepNormalizerBounds::Neither, &[2.6, 2.1, 1.6, 1.1, 0.6]),
            (StepNormalizerBounds::First, &[3.1, 2.6, 2.1, 1.6, 1.1, 0.6]),
            (StepNormalizerBounds::Last, &[2.6, 2.1, 1.6, 1.1, 0.6, 0.3]),
            (
                StepNormalizerBounds::Both,
                &[3.1, 2.6, 2.1, 1.6, 1.1, 0.6, 0.3],
            ),
        ],
    );
}

#[test]
fn multiples_backward_bounds_match_java_examples() {
    check_cases(
        3.1,
        0.3,
        StepNormalizerMode::Multiples,
        &[
            (
                StepNormalizerBounds::Neither,
                &[3.0, 2.5, 2.0, 1.5, 1.0, 0.5],
            ),
            (
                StepNormalizerBounds::First,
                &[3.1, 3.0, 2.5, 2.0, 1.5, 1.0, 0.5],
            ),
            (
                StepNormalizerBounds::Last,
                &[3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.3],
            ),
            (
                StepNormalizerBounds::Both,
                &[3.1, 3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.3],
            ),
        ],
    );
}

#[test]
fn aligned_final_time_is_not_duplicated() {
    check_cases(
        0.0,
        3.0,
        StepNormalizerMode::Increment,
        &[
            (
                StepNormalizerBounds::Neither,
                &[0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
            ),
            (
                StepNormalizerBounds::First,
                &[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
            ),
            (StepNormalizerBounds::Last, &[0.5, 1.0, 1.5, 2.0, 2.5, 3.0]),
            (
                StepNormalizerBounds::Both,
                &[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
            ),
        ],
    );
}

#[test]
fn default_normalizer_works_with_adaptive_integrator() {
    let log = Rc::new(RefCell::new(Log::default()));
    let normalizer = StepNormalizer::new(0.5, Box::new(Recorder(Rc::clone(&log))));
    let mut integrator = DormandPrince853Integrator::new(1e-12, 0.7, 1e-10, 1e-10);
    integrator.add_step_handler(Box::new(normalizer));
    let mut y = [0.3];
    FirstOrderIntegrator::integrate(&mut integrator, &TimeEquation, 0.3, &[0.3], 3.1, &mut y)
        .unwrap();
    assert_times(&log, &[0.3, 0.8, 1.3, 1.8, 2.3, 2.8]);
}

#[test]
fn callbacks_receive_interpolated_values_and_initialization() {
    let log = run(
        0.3,
        3.1,
        0.7,
        0.5,
        StepNormalizerMode::Multiples,
        StepNormalizerBounds::Both,
    );
    let log = log.borrow();
    assert_eq!(log.inits.len(), 1);
    assert_eq!(log.inits[0].0, 0.3);
    assert_eq!(log.inits[0].1, vec![0.3]);
    assert_eq!(log.inits[0].2, 3.1);
    for step in &log.steps {
        assert!((step.y[0] - step.t).abs() < 1e-8);
        assert!((step.y_dot[0] - 1.0).abs() < 1e-8);
    }
}
