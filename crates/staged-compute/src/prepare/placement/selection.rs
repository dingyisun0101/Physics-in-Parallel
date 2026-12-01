use super::{ExecutionProfile, PlacementReport};
use crate::{ExecutionContext, ExecutionTarget};
use std::time::Duration;
impl ExecutionContext {
    /// Resolves an implementation owner's connected profile using the same
    /// admission/capability policy as a complete prepared graph. No work runs.
    pub fn placement_for(&self, profile: ExecutionProfile) -> PlacementReport {
        select(self, std::iter::once(profile))
    }
}
/// Selects once from complete connected work, never by element count alone.
pub(in crate::prepare) fn select(
    context: &ExecutionContext,
    profiles: impl Iterator<Item = ExecutionProfile>,
) -> PlacementReport {
    let mut report = PlacementReport {
        target: ExecutionTarget::Cpu,
        reason: String::new(),
        estimated_cpu: Duration::ZERO,
        estimated_gpu: Duration::ZERO,
        estimate_sources: Vec::new(),
    };
    let mut peak = 0_usize;
    let mut formats = Vec::new();
    let mut portable = false;
    let mut cpu_only = false;
    for profile in profiles {
        match profile {
            ExecutionProfile::Cpu => cpu_only = true,
            ExecutionProfile::Control => {}
            ExecutionProfile::Portable(estimate) => {
                portable = true;
                report.estimated_cpu = report.estimated_cpu.saturating_add(estimate.cpu);
                report.estimated_gpu = report.estimated_gpu.saturating_add(estimate.gpu);
                peak = peak.saturating_add(estimate.gpu_memory_bytes);
                formats.extend(estimate.formats);
                report.estimate_sources.push(estimate.provenance);
            }
        }
    }
    report.reason = if context.report().gpu.is_none() {
        "no eligible GPU in this context".into()
    } else if cpu_only {
        "connected group contains CPU-only or unestimated numerical work".into()
    } else if !portable {
        "host control requires no GPU work".into()
    } else if context
        .gpu_payload_limit()
        .is_some_and(|limit| peak > limit)
    {
        "conservative device working set exceeds the admitted payload budget".into()
    } else if !context.gpu_capabilities().is_some_and(|caps| {
        formats
            .iter()
            .all(|format| caps.scalar_formats.contains(format))
    }) {
        "required kernel representation is unsupported on the selected GPU".into()
    } else if report.estimated_gpu >= report.estimated_cpu {
        "complete estimated CPU cost is no greater than GPU cost".into()
    } else if report.estimated_gpu.is_zero()
        || report
            .estimate_sources
            .iter()
            .any(|source| source.trim().is_empty())
    {
        "GPU cost or its provenance is unspecified".into()
    } else {
        report.target = ExecutionTarget::Gpu;
        "complete estimated GPU cost is lower and the working set is admissible".into()
    };
    report
}
