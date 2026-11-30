//! Bounded release diagnostic: explicitly GPU-selected arithmetic fixture.
//! Synthetic profile inputs force the candidate; timings never validate those estimates.
#[path = "../tests/support/gpu.rs"]
mod support;

use staged_compute::{Bindings, Definition, ExecutionTarget, Host, Input};
use staged_consumer::{Precision, SeriesTotal};
use std::time::Instant;

fn main() {
    let arguments = std::env::args().skip(1).collect::<Vec<_>>();
    assert_eq!(arguments.len(), 2, "expected length and f32/f64");
    let length = arguments[0].parse::<usize>().unwrap();
    assert!(length > 0 && length <= 1_048_576);
    let precision = match arguments[1].as_str() {
        "f32" => Precision::F32,
        "f64" => Precision::F64,
        _ => panic!("expected f32 or f64"),
    };
    let element_bytes = if precision == Precision::F32 { 4 } else { 8 };
    let started = Instant::now();
    let context = support::mixed();
    let profile = support::estimate(precision, length * element_bytes, true);
    let definition = Definition::input(Input::owned(Host::new(vec![0.0; length])))
        .then(support::QualifiedUpload {
            len: length,
            profile: profile.clone(),
        })
        .with_transition(support::QualifiedStep {
            profile,
            edit_first: None,
        });
    let mut instance = definition
        .initialize_with(&context, Bindings::new().with(precision))
        .unwrap();
    let initialization_ns = started.elapsed().as_secs_f64() * 1e9;
    assert_eq!(instance.placement_report().target, ExecutionTarget::Gpu);
    assert_eq!(instance.observe().unwrap(), vec![0.0; length]);
    let started = Instant::now();
    instance.execute().unwrap();
    let first_dispatch_ns = started.elapsed().as_secs_f64() * 1e9;
    for _ in 0..8 {
        instance.execute().unwrap();
    }
    let batch = 32;
    let mut samples = Vec::new();
    for _ in 0..11 {
        let started = Instant::now();
        for _ in 0..batch {
            instance.execute().unwrap();
        }
        samples.push(started.elapsed().as_secs_f64() * 1e9 / f64::from(batch));
    }
    let expected = f64::from(1 + 8 + 11 * batch);
    let started = Instant::now();
    let snapshot = instance.observe().unwrap();
    let full_observation_ns = started.elapsed().as_secs_f64() * 1e9;
    assert_eq!(snapshot, vec![expected; length]);
    let before_scalar = context.report().transfers.download_bytes;
    let total = instance.observe_with(SeriesTotal).unwrap();
    // This fixture preserves ordered accumulation, including native f32 rounding.
    let expected_total = match precision {
        Precision::F32 => f64::from((0..length).fold(0_f32, |sum, _| sum + expected as f32)),
        Precision::F64 => (0..length).fold(0_f64, |sum, _| sum + expected),
    };
    assert_eq!(total, expected_total);
    assert_eq!(
        context.report().transfers.download_bytes - before_scalar,
        element_bytes as u64
    );
    let report = context.report();
    drop(instance);
    assert_eq!(context.resident_bytes(), 0);
    println!(
        "{}",
        serde_json::json!({
            "format":"staged.cuda-latency.v1", "selection":"explicitly GPU-selected qualification fixture; synthetic cost inputs",
            "precision":arguments[1],"length":length,"gpu":report.gpu.unwrap().to_string(),
            "initialization_ns":initialization_ns,"first_dispatch_ns":first_dispatch_ns,
            "execution_samples_ns":samples,"full_observation_ns":full_observation_ns,
            "upload_bytes":report.transfers.upload_bytes,"download_bytes":report.transfers.download_bytes,
            "scalar_readback_bytes":element_bytes,"exact_checks":3,"payload_after_drop":context.resident_bytes()
        })
    );
}
