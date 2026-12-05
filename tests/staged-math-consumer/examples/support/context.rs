//! Benchmark-only environment selection through the public mathematical API.
use staged_math::execution::{BindingReport, CpuResources, ExecutionContext, ExecutionMode};
/// Uses the requested mode without exposing a backend or moving user data manually.
#[allow(
    dead_code,
    reason = "resource-budgeted benchmark families use with_resources"
)]
pub(super) fn benchmark_context() -> ExecutionContext {
    with_resources(CpuResources::process().unwrap())
}
/// Preserves predeclared CPU admission budgets in lifecycle benchmarks.
pub(super) fn with_resources(resources: CpuResources) -> ExecutionContext {
    let mut builder = ExecutionContext::builder().cpu_resources(resources);
    if std::env::var("STAGED_BENCHMARK_MODE").as_deref() == Ok("mixed") {
        builder = builder
            .mode(ExecutionMode::Mixed)
            .require_gpu()
            .gpu_memory_limit_bytes(6 * 1024 * 1024 * 1024);
    }
    let environment = builder.build().unwrap();
    let report = environment.report();
    eprintln!(
        "STAGED_BENCHMARK_ENV mode={:?} gpu={:?} cpu_capacity={}",
        report.mode, report.gpu, report.cpu_capacity
    );
    environment
}
/// Records actual prepared placement independently of human-readable variant names.
#[allow(
    dead_code,
    reason = "only graph-based benchmark families inspect a preparation report"
)]
pub(super) fn record_bindings(label: &str, report: &BindingReport) {
    eprintln!(
        "STAGED_BENCHMARK_BINDINGS label={label} placements={:?}",
        report.placements
    );
}
