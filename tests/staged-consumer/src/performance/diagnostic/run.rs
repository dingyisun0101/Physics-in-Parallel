//! Fixed-configuration, equal-warmup execution with all batch samples retained.
use super::super::{
    measurement::{self, Memory, Timing},
    state::Kind,
};
use super::{instance, options::Options};
use serde::Serialize;
use std::time::Instant;

/// Raw retained timings for one independently owned object.
#[derive(Serialize)]
struct Measurement {
    /// Ordinary implementation name, with a separate index for native pairs.
    implementation: &'static str,
    /// Unambiguous position in the resident object set.
    instance: usize,
    /// Unmodified per-call batch means in nanoseconds.
    execution: Timing,
}

/// Diagnostic envelope; not a replacement for the historical qualification data.
#[derive(Serialize)]
struct Report {
    /// Versioned standalone diagnostic schema.
    format: &'static str,
    /// Every explicitly selected experimental control.
    options: Options,
    /// Whole visible CPU grant, unchanged by fixed primitive launch width.
    cpu_capacity: usize,
    /// Fresh context/source/plan/buffer construction, separate from execution.
    initialization_ns: f64,
    /// First calls include JIT and optional plan-local calibration, without snapshots.
    first_dispatch_ns: Vec<f64>,
    /// Actual completed warmups, including the recorded minimum-time settling period.
    warmup_calls: Vec<usize>,
    /// Selected primitive launch; absent for native-only controls.
    configuration: Option<super::super::kernel::Configuration>,
    /// Every calibration sample; empty for fixed launches and native controls.
    calibration: serde_json::Value,
    /// Arrays touched by the arithmetic, excluding retained but unused storage.
    active_array_bytes: usize,
    /// Independent initial/final output comparisons.
    exact_checks: usize,
    /// Original per-instance retained execution samples.
    measurements: Vec<Measurement>,
    /// Resident process totals, not a hard memory bound or cache measurement.
    process_memory: Memory,
    /// Checked staged payload after all measured instances have been dropped.
    staged_payload_after_drop: usize,
}

/// Runs only a requested bounded fixture in a fresh process, without autotuning.
pub(in crate::performance) fn run() {
    let options = Options::read();
    let spec = options.spec();
    let cpu_capacity = std::thread::available_parallelism().unwrap().get();
    let start = Instant::now();
    let (context, mut instances, kernel) = instance::create(&options, spec);
    let initialization_ns = start.elapsed().as_secs_f64() * 1e9;
    let count = instances.len();
    let mut first_dispatch_ns = Vec::new();
    for instance in &mut instances {
        let start = Instant::now();
        instance.execute();
        first_dispatch_ns.push(start.elapsed().as_secs_f64() * 1e9);
        assert_eq!(instance.observe(), spec.expected(), "initial exact check");
    }
    // All validation allocations/observations precede these equal warmups.
    let mut warmup_calls = Vec::new();
    for instance in &mut instances {
        let start = Instant::now();
        let mut calls = 0;
        let block = options.warmup.min(32);
        while calls < options.warmup
            || start.elapsed() < std::time::Duration::from_millis(options.minimum_warmup_ms)
        {
            for _ in 0..block {
                instance.execute();
            }
            calls += block;
        }
        warmup_calls.push(calls);
    }
    let mut samples = vec![Vec::new(); count];
    for round in 0..options.samples {
        for offset in 0..count {
            let index = (round + offset) % count;
            samples[index].push(measurement::batch(options.batch, || {
                instances[index].execute()
            }));
        }
    }
    let measurements = instances
        .iter_mut()
        .enumerate()
        .zip(samples)
        .map(|((index, instance), values)| {
            assert_eq!(instance.observe(), spec.expected(), "final exact check");
            Measurement {
                implementation: instance.name(),
                instance: index,
                execution: Timing::new(values),
            }
        })
        .collect();
    let process_memory = Memory::now();
    let elements = match spec.kind {
        Kind::Stencil => 2 * spec.len,
        Kind::Sum => spec.len + spec.partials() + 1,
        Kind::SeparateChain => 4 * spec.len,
        Kind::Add | Kind::Chain => 3 * spec.len,
    };
    let active_array_bytes = count * elements * spec.width();
    let configuration = kernel.as_ref().map(|kernel| kernel.selected());
    let calibration = kernel.as_ref().map_or_else(
        || serde_json::json!([]),
        |kernel| serde_json::to_value(kernel.trials()).unwrap(),
    );
    drop(instances);
    let staged_payload_after_drop = context
        .as_ref()
        .map_or(0, |context| context.resident_bytes());
    assert_eq!(staged_payload_after_drop, 0);
    println!(
        "{}",
        serde_json::to_string_pretty(&Report {
            format: "staged.cpu-cache-diagnostic.v2",
            options,
            cpu_capacity,
            initialization_ns,
            first_dispatch_ns,
            warmup_calls,
            configuration,
            calibration,
            active_array_bytes,
            exact_checks: count * 2,
            measurements,
            process_memory,
            staged_payload_after_drop,
        })
        .unwrap()
    );
}
