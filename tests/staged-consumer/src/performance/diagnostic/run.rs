//! Fixed-configuration, equal-warmup execution with all batch samples retained.
use super::super::{
    measurement::{self, Memory, Timing},
    state::Kind,
};
use super::{instance, options::Options};
use serde::Serialize;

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
    let (context, mut instances) = instance::create(&options, spec);
    let count = instances.len();
    for instance in &mut instances {
        instance.execute();
        assert_eq!(instance.observe(), spec.expected(), "initial exact check");
    }
    // All validation allocations/observations precede these equal warmups.
    for instance in &mut instances {
        for _ in 0..options.warmup {
            instance.execute();
        }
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
    let arrays = if spec.kind == Kind::Stencil { 2 } else { 3 };
    let active_array_bytes = count * arrays * spec.len * spec.width();
    drop(instances);
    let staged_payload_after_drop = context
        .as_ref()
        .map_or(0, |context| context.resident_bytes());
    assert_eq!(staged_payload_after_drop, 0);
    println!(
        "{}",
        serde_json::to_string_pretty(&Report {
            format: "staged.cpu-cache-diagnostic.v1",
            options,
            cpu_capacity,
            active_array_bytes,
            exact_checks: count * 2,
            measurements,
            process_memory,
            staged_payload_after_drop,
        })
        .unwrap()
    );
}
