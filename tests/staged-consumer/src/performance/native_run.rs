//! Native measurements in a separate fresh process, without CubeCL workers/JIT.
use super::{
    measurement::{self, Memory, SAMPLES, Timing},
    native::Native,
    state::{Kind, Spec},
};
use crate::Precision;
use serde::Serialize;
use std::hint::black_box;

/// Native lifecycle and timing samples for one matching backend case.
#[derive(Serialize)]
struct Case {
    /// Matching arithmetic/precision/shape identity.
    name: String,
    /// Calls in each retained batch.
    iterations: usize,
    /// Existing native constructors, allocations and binding.
    initialization: Timing,
    /// Existing native retained arithmetic, without observation.
    execution: Timing,
    /// Owned host snapshot copied outside execution.
    observation: Timing,
    /// Initial and final exact output checks.
    exact_checks: usize,
    /// Native-only process totals while the object is live.
    process_memory: Memory,
}

/// Native-only envelope; no backend client is created in this process.
#[derive(Serialize)]
struct Report {
    /// Versioned independent native report.
    format: &'static str,
    /// Same whole visible CPU capacity as the backend process.
    cpu_capacity: usize,
    /// Before native pool and values are created.
    memory_before: Memory,
    /// Matching operation/precision/shape matrix.
    cases: Vec<Case>,
    /// After native values are dropped, with the pool retained.
    memory_after: Memory,
}

/// Runs the native-only matrix; called before any CubeCL initialization.
pub(super) fn run() {
    let memory_before = Memory::now();
    let cpu_capacity = std::thread::available_parallelism().unwrap().get();
    rayon::ThreadPoolBuilder::new()
        .num_threads(cpu_capacity)
        .build_global()
        .unwrap();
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
                    workers: cpu_capacity,
                };
                let name = format!("{kind:?}/{precision:?}/{len}");
                let initialization = measurement::created(|| Native::new(spec));
                let mut native = Native::new(spec);
                native.execute();
                let expected = spec.expected();
                assert_eq!(native.observe(), expected, "native {name}");
                for _ in 0..3 {
                    native.execute();
                }
                let iterations = if len == 256 { 32 } else { 8 };
                let execution = Timing::new(
                    (0..SAMPLES)
                        .map(|_| measurement::batch(iterations, || native.execute()))
                        .collect(),
                );
                let observation = measurement::created(|| black_box(native.observe()));
                assert_eq!(native.observe(), expected, "final native {name}");
                eprintln!("{name}: native={:.0}ns", execution.median_ns);
                cases.push(Case {
                    name,
                    iterations,
                    initialization,
                    execution,
                    observation,
                    exact_checks: 2,
                    process_memory: Memory::now(),
                });
            }
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&Report {
            format: "staged.native-performance.v1",
            cpu_capacity,
            memory_before,
            cases,
            memory_after: Memory::now()
        })
        .unwrap()
    );
}
