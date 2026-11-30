//! Bounded opt-in release runner with exact arithmetic checks and JSON evidence.
use super::{
    measurement::{self, Memory, SAMPLES, Timing},
    state::{self, Kind, Raw, Source, Spec},
};
use crate::Precision;
use serde::Serialize;
use staged_compute::ExecutionContext;
use std::{hint::black_box, sync::Arc, time::Instant};

/// Lifecycle and retained execution measurements for a single dtype/shape/law.
#[derive(Serialize)]
struct Case {
    /// Human-readable workload/precision/size identity.
    name: String,
    /// Repeated calls per measured retained batch.
    iterations: usize,
    /// Source construction and typed byte packing; not hidden in execution.
    packing: Timing,
    /// Staged graph binding/lowering; no arithmetic kernel dispatch.
    preparation: Timing,
    /// Reusable prepared plan allocating/uploading a fresh independent state.
    staged_initialization: Timing,
    /// Equivalent raw CubeCL buffer creation/upload/completion.
    raw_initialization: Timing,
    /// First dispatch order; both use the same process compilation cache.
    first_dispatch_order: Vec<String>,
    /// First raw dispatch includes JIT only if this kernel was not cached yet.
    first_raw_ns: f64,
    /// First staged dispatch includes JIT only if this kernel was not cached yet.
    first_staged_ns: f64,
    /// Identical shared CubeCL kernels plus raw completion.
    raw_execution: Timing,
    /// Same kernels plus checked retained lifecycle.
    staged_execution: Timing,
    /// Raw owned host snapshot including read/completion/decode.
    raw_observation: Timing,
    /// Checked owned host snapshot including read/completion/decode.
    staged_observation: Timing,
    /// Exact logical resident payload, including input/output/scratch.
    staged_payload_bytes: usize,
    /// Each implementation checked against independently computed expected values.
    exact_checks: usize,
    /// Process state while both backend instances are live, without a Rayon pool.
    process_memory: Memory,
    /// Selected once by CubeCL on first dispatch, shared by raw and staged paths.
    configuration: super::kernel::Configuration,
    /// All candidate medians/samples from the checked caller-thread path.
    calibration: serde_json::Value,
}

/// Portable result envelope; invocation wrapper records machine/build/source metadata.
#[derive(Serialize)]
struct Report {
    /// Versioned machine-readable schema.
    format: &'static str,
    /// Whole visible CPU capacity accepted by the backend.
    cpu_capacity: usize,
    /// Optional primitive launch tuning, bounded by the same accepted CPU grant.
    launch_unit_limit: usize,
    /// Shared contiguous elements per independent CubeCL work unit.
    tile: usize,
    /// ExecutionContext/client creation, separate from per-case preparation.
    context_creation_ns: f64,
    /// Process state before backend initialization.
    memory_before: Memory,
    /// Per-case lifecycle and steady-state evidence.
    cases: Vec<Case>,
    /// All resident values dropped; upstream pools/caches can remain allocated.
    memory_after: Memory,
}

/// Measures a bounded CPU matrix; only invoked by the --run benchmark binary.
// Debug builds must compile for checks/tests, but must refuse timed execution.
#[allow(clippy::assertions_on_constants)]
pub fn run_performance() {
    assert!(
        !cfg!(debug_assertions),
        "performance measurements require --release"
    );
    if std::env::args().any(|arg| arg == "--diagnostic") {
        super::diagnostic::run();
        return;
    }
    if std::env::args().any(|arg| arg == "--native-only") {
        super::native_run::run();
        return;
    }
    let memory_before = Memory::now();
    let start = Instant::now();
    let context = ExecutionContext::cpu().unwrap();
    let context_creation_ns = start.elapsed().as_secs_f64() * 1e9;
    let cpu_capacity = context.resources().capacity();
    let arguments: Vec<_> = std::env::args().collect();
    let launch_unit_limit = arguments
        .iter()
        .position(|arg| arg == "--units")
        .map(|index| arguments[index + 1].parse::<usize>().unwrap())
        .unwrap_or(cpu_capacity);
    assert!((1..=cpu_capacity).contains(&launch_unit_limit));
    let client = cubecl::Device::cpu().unwrap().client();
    let raw_stream = cubecl_environment::stream::Stream::new();
    let mut cases = Vec::new();
    for precision in [Precision::F32, Precision::F64] {
        for kind in [
            Kind::Add,
            Kind::Sum,
            Kind::Stencil,
            Kind::Chain,
            Kind::SeparateChain,
        ] {
            for len in [256, 65_536, 1_048_576] {
                let spec = Spec {
                    len,
                    precision,
                    kind,
                    workers: launch_unit_limit,
                };
                let name = format!("{kind:?}/{precision:?}/{len}");
                eprintln!("measuring {name}");
                let packing = measurement::created(|| Source::new(spec));
                let source = Arc::new(Source::new(spec));
                let kernel = Arc::new(super::kernel::PreparedKernel::new(None));
                let definition = state::definition(spec, Arc::clone(&source), Arc::clone(&kernel));
                let preparation = measurement::created(|| definition.prepare(&context).unwrap());
                let plan = definition.prepare(&context).unwrap();
                let staged_initialization = measurement::created(|| plan.initialize().unwrap());
                let raw_initialization = measurement::created(|| {
                    Raw::new(
                        client.clone(),
                        raw_stream,
                        spec,
                        &source,
                        Arc::clone(&kernel),
                    )
                });
                let mut staged = plan.initialize().unwrap();
                let mut raw = Raw::new(
                    client.clone(),
                    raw_stream,
                    spec,
                    &source,
                    Arc::clone(&kernel),
                );
                let first_raw_ns;
                let first_staged_ns;
                let first_dispatch_order;
                if cases.len() % 2 == 0 {
                    first_raw_ns = measurement::batch(1, || raw.execute());
                    first_staged_ns = measurement::batch(1, || staged.execute().unwrap());
                    first_dispatch_order = vec!["raw".into(), "staged".into()];
                } else {
                    first_staged_ns = measurement::batch(1, || staged.execute().unwrap());
                    first_raw_ns = measurement::batch(1, || raw.execute());
                    first_dispatch_order = vec!["staged".into(), "raw".into()];
                }
                let expected = spec.expected();
                assert_eq!(raw.observe(), expected, "raw {name}");
                assert_eq!(staged.observe().unwrap(), expected, "staged {name}");
                for _ in 0..3 {
                    raw.execute();
                    staged.execute().unwrap();
                }
                let iterations = if len == 256 { 32 } else { 8 };
                let mut samples: [Vec<f64>; 2] = Default::default();
                for round in 0..SAMPLES {
                    for offset in 0..2 {
                        let implementation = (round + offset) % 2;
                        samples[implementation].push(match implementation {
                            0 => measurement::batch(iterations, || raw.execute()),
                            _ => measurement::batch(iterations, || staged.execute().unwrap()),
                        });
                    }
                }
                let [raw_samples, staged_samples] = samples;
                let raw_execution = Timing::new(raw_samples);
                let staged_execution = Timing::new(staged_samples);
                let raw_observation = measurement::created(|| black_box(raw.observe()));
                let staged_observation =
                    measurement::created(|| black_box(staged.observe().unwrap()));
                assert_eq!(raw.observe(), expected, "final raw {name}");
                assert_eq!(staged.observe().unwrap(), expected, "final staged {name}");
                let staged_payload_bytes = context.resident_bytes();
                let configuration = kernel.selected();
                assert_eq!(configuration, raw.configuration());
                assert_eq!(staged_payload_bytes, spec.sizes().iter().sum::<usize>());
                eprintln!(
                    "{name}: raw={:.0}ns staged={:.0}ns",
                    raw_execution.median_ns, staged_execution.median_ns
                );
                cases.push(Case {
                    name,
                    iterations,
                    packing,
                    preparation,
                    staged_initialization,
                    raw_initialization,
                    first_dispatch_order,
                    first_raw_ns,
                    first_staged_ns,
                    raw_execution,
                    staged_execution,
                    raw_observation,
                    staged_observation,
                    staged_payload_bytes,
                    exact_checks: 4,
                    process_memory: Memory::now(),
                    configuration,
                    calibration: serde_json::to_value(kernel.trials()).unwrap(),
                });
                drop((staged, raw, plan));
                assert_eq!(context.resident_bytes(), 0);
            }
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&Report {
            format: "staged.cpu-performance.v3",
            cpu_capacity,
            launch_unit_limit,
            tile: super::kernel::TILE,
            context_creation_ns,
            memory_before,
            cases,
            memory_after: Memory::now()
        })
        .unwrap()
    );
}
