//! Plan-local CPU latency selection through the ordinary scoped execution path.
use super::{
    super::{
        measurement::{self, Timing},
        state::{Kind, Spec},
    },
    launch_configured,
};
use cubecl::{client::Client, server::Handle};
use cubecl_environment::future::block_on;
use serde::Serialize;
use std::{fmt, sync::OnceLock};

/// One immutable primitive launch selected once, independently of scalar binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub(in crate::performance) struct Configuration {
    /// Independent CPU units, never above the caller's accepted limit.
    pub(in crate::performance) units: usize,
    /// Explicit SIMD lanes, legalized by CubeCL for the actual host CPU.
    pub(in crate::performance) lanes: usize,
}
impl fmt::Display for Configuration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}u-{}v", self.units, self.lanes)
    }
}

/// A measured candidate, retaining all checked launch/completion batch means.
#[derive(Serialize)]
pub(in crate::performance) struct Trial {
    /// Legal candidate configuration.
    configuration: Configuration,
    /// Original measurements; never ranked by one minimum observation.
    timing: Timing,
}

/// Immutable first-dispatch result, shared only by this prepared primitive plan.
struct Selection {
    /// Candidate with the smallest median checked CPU call latency.
    configuration: Configuration,
    /// Full calibration evidence, excluding compilation warmup.
    trials: Vec<Trial>,
}

/// Shared immutable plan policy; no client, handle or numerical state is cached.
pub(in crate::performance) struct PreparedKernel {
    /// First dispatch resolves once for all independent instances of this plan.
    selected: OnceLock<Selection>,
    /// Correctness-only explicit configuration, never a different resource grant.
    fixed: Option<Configuration>,
}
impl PreparedKernel {
    /// Creates a pure recipe; numerical trials wait until initialized execution.
    pub(in crate::performance) fn new(fixed: Option<Configuration>) -> Self {
        Self {
            selected: OnceLock::new(),
            fixed,
        }
    }
    /// Returns the selected immutable launch after first execution.
    pub(in crate::performance) fn selected(&self) -> Configuration {
        self.selected
            .get()
            .expect("kernel has not executed")
            .configuration
    }
    /// Borrows calibration evidence outside timed execution.
    pub(in crate::performance) fn trials(&self) -> &[Trial] {
        &self.selected.get().expect("kernel has not executed").trials
    }
    /// Resolves once, then dispatches with no selector lookup inside element loops.
    pub(in crate::performance) fn execute(&self, client: &Client, handles: &[Handle], spec: Spec) {
        let selected = self.selected.get_or_init(|| match self.fixed {
            Some(configuration) => Selection {
                configuration,
                trials: Vec::new(),
            },
            None => calibrate(client, handles, spec),
        });
        launch_configured(client, handles, spec, selected.configuration);
    }
}

/// Measures caller-thread CPU latency, including buffer-aware completion.
/// Candidates only overwrite declared outputs; no trial mutates an input.
fn calibrate(client: &Client, handles: &[Handle], spec: Spec) -> Selection {
    // The synchronous CPU path has a caller and a device-control thread in
    // addition to workers. Reserve their scheduling headroom rather than
    // forcing a full-width launch to compete for every logical CPU.
    const CONTROL_THREADS: usize = 2;
    let capacity = client
        .properties()
        .hardware
        .num_cpu_cores
        .map_or(spec.workers, |n| n as usize);
    let limit = spec
        .workers
        .min(capacity.saturating_sub(CONTROL_THREADS).max(1))
        .min(spec.len.max(1).div_ceil(super::TILE));
    let mut widths: Vec<_> = std::iter::successors(Some(1_usize), |n| n.checked_mul(2))
        .take_while(|n| *n <= limit)
        .collect();
    if !widths.contains(&limit) {
        widths.push(limit);
    }
    let mut candidates = Vec::new();
    for units in widths {
        for lanes in [1, 2, 4, 8] {
            if spec.kind == Kind::Sum && lanes != 1 {
                continue;
            }
            candidates.push(Configuration { units, lanes });
        }
    }
    // Compile and complete each legal variant before any candidate is measured.
    let execute = |configuration| {
        launch_configured(client, handles, spec, configuration);
        block_on(client.sync_buffers(handles.iter()))
            .expect("CPU candidate failed checked completion");
    };
    for &configuration in &candidates {
        execute(configuration);
    }
    let mut samples = vec![Vec::new(); candidates.len()];
    // Rotating batches expose scheduling/dispatch costs that device-thread
    // profiling does not predict for ordinary checked CPU calls.
    for round in 0..5 {
        for offset in 0..candidates.len() {
            let index = (round + offset) % candidates.len();
            samples[index].push(measurement::batch(8, || execute(candidates[index])));
        }
    }
    let trials: Vec<_> = candidates
        .into_iter()
        .zip(samples)
        .map(|(configuration, samples)| Trial {
            configuration,
            timing: Timing::new(samples),
        })
        .collect();
    let configuration = trials
        .iter()
        .min_by(|a, b| a.timing.median_ns.total_cmp(&b.timing.median_ns))
        .expect("CPU candidate set must be nonempty")
        .configuration;
    Selection {
        configuration,
        trials,
    }
}
