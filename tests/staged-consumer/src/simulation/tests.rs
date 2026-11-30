//! Meaningful public-facade checks against the established arithmetic contract.
use crate::{Precision, SeriesSimulation, SeriesTotal, SeriesValues};
use staged_compute::ExecutionContext;

#[test]
fn simulation_prepares_without_filling_and_starts_independent_runs() {
    let execution_context = ExecutionContext::cpu().unwrap();
    let series_simulation = SeriesSimulation::define(vec![0.0, -2.0, 7.0]).unwrap();
    let prepared_simulation = series_simulation.prepare(&execution_context).unwrap();
    assert_eq!(execution_context.resident_bytes(), 0);
    let mut first_simulation = prepared_simulation.start().unwrap();
    let second_simulation = prepared_simulation.start().unwrap();
    assert_eq!(first_simulation.precision(), Precision::F32);
    let initial_snapshot = first_simulation.observe(SeriesValues).unwrap();
    first_simulation.advance_to_iteration(5).unwrap();
    assert_eq!(first_simulation.iteration(), 5);
    assert_eq!(
        first_simulation.observe(SeriesValues).unwrap(),
        vec![5.0, 3.0, 12.0]
    );
    assert_eq!(
        second_simulation.observe(SeriesValues).unwrap(),
        initial_snapshot
    );
    assert!(first_simulation.advance_to_iteration(4).is_err());
    assert_eq!(first_simulation.iteration(), 5);
}

#[test]
fn precision_is_fixed_once_and_preserves_each_precision_result() {
    let execution_context = ExecutionContext::cpu().unwrap();
    let series_simulation = SeriesSimulation::define(vec![16_777_216.0]).unwrap();
    let mut single_precision_run = series_simulation.start(&execution_context).unwrap();
    let mut double_precision_run = series_simulation
        .start_with_precision(&execution_context, Precision::F64)
        .unwrap();
    single_precision_run.advance().unwrap();
    double_precision_run.advance().unwrap();
    assert_eq!(
        single_precision_run.observe(SeriesValues).unwrap(),
        vec![16_777_216.0]
    );
    assert_eq!(
        double_precision_run.observe(SeriesValues).unwrap(),
        vec![16_777_217.0]
    );
    assert_eq!(single_precision_run.precision(), Precision::F32);
    assert_eq!(double_precision_run.precision(), Precision::F64);
}

#[test]
fn typed_total_reduces_on_backend_without_mutating_resident_values() {
    let execution_context = ExecutionContext::cpu().unwrap();
    for precision in [Precision::F32, Precision::F64] {
        for initial_conditions in [vec![], vec![1.0], vec![0.25, -2.0, 7.0, 0.5, -0.25]] {
            let series_simulation = SeriesSimulation::define(initial_conditions.clone()).unwrap();
            let mut running_simulation = series_simulation
                .start_with_precision(&execution_context, precision)
                .unwrap();
            running_simulation.advance_to_iteration(3).unwrap();
            let expected_values = initial_conditions
                .iter()
                .map(|initial| initial + 3.0)
                .collect::<Vec<_>>();
            let resident_bytes = execution_context.resident_bytes();
            assert_eq!(
                running_simulation.observe(SeriesTotal).unwrap(),
                expected_values.iter().sum::<f64>()
            );
            assert_eq!(execution_context.resident_bytes(), resident_bytes);
            assert_eq!(
                running_simulation.observe(SeriesValues).unwrap(),
                expected_values
            );
        }
    }
}
