//! Raw sample collection, lifecycle timing and Linux process-memory evidence.
use serde::Serialize;
use std::{hint::black_box, time::Instant};

/// Number of bounded measured batches, rotated by implementation each round.
pub(super) const SAMPLES: usize = 9;

/// Unmodified observations plus convenient descriptive statistics.
#[derive(Serialize)]
pub(super) struct Timing {
    /// Individual nanoseconds per call; includes required completion.
    pub(super) samples_ns: Vec<f64>,
    /// Middle ordered sample, with no subtraction or outlier removal.
    pub(super) median_ns: f64,
    /// Smallest measured batch mean.
    pub(super) min_ns: f64,
    /// Largest measured batch mean.
    pub(super) max_ns: f64,
}
impl Timing {
    /// Summarizes all original observations without dropping any sample.
    pub(super) fn new(samples_ns: Vec<f64>) -> Self {
        let mut sorted = samples_ns.clone();
        sorted.sort_by(f64::total_cmp);
        Self {
            median_ns: sorted[sorted.len() / 2],
            min_ns: sorted[0],
            max_ns: sorted[sorted.len() - 1],
            samples_ns,
        }
    }
}

/// Times creation only; drops are deliberately outside the measured region.
pub(super) fn created<T>(mut create: impl FnMut() -> T) -> Timing {
    let mut samples = Vec::new();
    for _ in 0..SAMPLES {
        let start = Instant::now();
        let value = black_box(create());
        samples.push(start.elapsed().as_secs_f64() * 1e9);
        drop(value);
    }
    Timing::new(samples)
}

/// Measures a bounded batch with compiler-visible results retained by its owner.
pub(super) fn batch(iterations: usize, mut work: impl FnMut()) -> f64 {
    let start = Instant::now();
    for _ in 0..iterations {
        work();
    }
    start.elapsed().as_secs_f64() * 1e9 / iterations as f64
}

/// Selected process totals; these are distinct from live payload accounting.
#[derive(Serialize)]
pub(super) struct Memory {
    /// Linux /proc/self/status values, including historical high-water mark.
    pub(super) status: Vec<String>,
}
impl Memory {
    /// Captures RSS, peak RSS, virtual address space and worker thread count.
    pub(super) fn now() -> Self {
        let status = std::fs::read_to_string("/proc/self/status").unwrap();
        Self {
            status: status
                .lines()
                .filter(|line| {
                    [
                        "VmRSS:",
                        "VmHWM:",
                        "VmSize:",
                        "Threads:",
                        "Cpus_allowed_list:",
                    ]
                    .iter()
                    .any(|prefix| line.starts_with(prefix))
                })
                .map(str::to_owned)
                .collect(),
        }
    }
}
