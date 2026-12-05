//! Device choice over admitted operands; no numerical representation changes here.
use crate::object::PreparedPrimitive;
use crate::preparation::value::{ObjectMetadata, ResidentValue};
use staged_compute::{
    CudaLibrary, ExecutionProfile, ExecutionTarget, ImplementationEstimate, ScalarFormat,
};
use std::time::Duration;
/// Conservative first-use setup of a newly prepared numerical provider, in seconds.
const COLD_PROVIDER_SETUP_SECONDS: f64 = 0.050;
/// Existing checked device dispatch floor, before transfer or numerical work.
const CHECKED_DISPATCH_SECONDS: f64 = 0.000075;
/// The default native pointwise provider rate, in scalar operations per second.
const POINTWISE_CPU_OPERATIONS_PER_SECOND: f64 = 5e9;
/// A lowered numerical provider carries its runtime prerequisites and workload.
/// The execution layer owns placement; the primitive owns mathematical work.
pub(crate) struct PreparedCudaPrimitive {
    execute: PreparedPrimitive,
    library: Vec<CudaLibrary>,
    operations_per_output: usize,
    workspace_bytes: usize,
    /// Cold setup is paid once per prepared provider, never assumed away merely
    /// because the device was discovered. Completed launches establish reuse.
    warmed: std::sync::atomic::AtomicBool,
    serial_terms: usize,
    cpu_operations_per_second: f64,
}
impl From<PreparedPrimitive> for PreparedCudaPrimitive {
    fn from(execute: PreparedPrimitive) -> Self {
        Self {
            execute,
            library: Vec::new(),
            operations_per_output: 1,
            workspace_bytes: 0,
            warmed: std::sync::atomic::AtomicBool::new(false),
            serial_terms: 0,
            cpu_operations_per_second: POINTWISE_CPU_OPERATIONS_PER_SECOND,
        }
    }
}
impl PreparedCudaPrimitive {
    /// Shape-only prerequisites for preparation reports; no runtime is loaded here.
    pub(in crate::preparation) fn libraries(&self) -> &[CudaLibrary] {
        &self.library
    }
    /// Executes a provider selected by its mathematical owning layer. Every
    /// allocation and numerical check remains inside compute's admitted scope.
    #[cfg(any(feature = "algorithms", test))]
    pub(crate) fn run(
        &self,
        context: &staged_compute::KernelContext<'_>,
        inputs: &[&ResidentValue],
    ) -> staged_compute::Result<crate::preparation::runtime::ResidentStorage> {
        if self
            .library
            .iter()
            .any(|&library| !context.cuda_library_available(library))
        {
            return Err(staged_compute::Error::new(
                staged_compute::Phase::Backend,
                "the selected CUDA numerical runtime is unavailable",
            ));
        }
        let result = context.on_target(ExecutionTarget::Gpu, |context| {
            (self.execute)(context, inputs)
        });
        if result.is_ok() {
            self.warmed
                .store(true, std::sync::atomic::Ordering::Release);
        }
        result
    }
    /// A vendor provider can run only if its native library is loadable.
    #[cfg(feature = "tensor")]
    pub(crate) fn requiring(mut self, library: CudaLibrary) -> Self {
        self.library.push(library);
        self
    }
    #[cfg(feature = "tensor")]
    pub(crate) fn with_workspace(mut self, bytes: usize) -> Self {
        self.workspace_bytes = bytes;
        self
    }
    /// Ordered folds have a serial dependency per output; independent outputs
    /// do not make a single long summation a high-throughput parallel reduction.
    #[cfg(feature = "tensor")]
    pub(crate) fn with_serial_terms(mut self, terms: usize) -> Self {
        self.serial_terms = terms;
        self
    }
    /// CPU provider throughput differs from a checked scalar recurrence. This
    /// estimate is private to the implementation, never a mathematical setting.
    #[cfg(feature = "tensor")]
    pub(crate) fn with_cpu_rate(mut self, rate: f64) -> Self {
        self.cpu_operations_per_second = rate;
        self
    }
    /// Work per result, including folded source terms; never changes precision.
    #[cfg(feature = "tensor")]
    pub(crate) fn with_work(mut self, operations: usize) -> Self {
        self.operations_per_output = operations;
        self
    }
}
/// Preserves the original native CPU closure; device choices include current
/// residency and crossings. A GPU-bound parent region retains its selected target.
pub(crate) fn select(
    output: &ObjectMetadata,
    gpu: PreparedCudaPrimitive,
    cpu: PreparedPrimitive,
) -> PreparedPrimitive {
    let (width, format) = native_format(output.representation);
    let bytes = output
        .axes
        .iter()
        .fold(width, |n, a| n.saturating_mul(a.len()));
    Box::new(move |context, values: &[&ResidentValue]| {
        if context.gpu_payload_limit().is_none() {
            return cpu(context, values);
        }
        let mut crossings = 0usize;
        let mut cpu_crossings = 0usize;
        let mut actual_source_bytes = 0usize;
        for value in values {
            let logical = value
                .metadata
                .axes
                .iter()
                .fold(native_format(value.metadata.representation).0, |n, a| {
                    n.saturating_mul(a.len())
                });
            let (traffic, upload, download) =
                super::device::transfer_cost(context, value, logical)?;
            actual_source_bytes = actual_source_bytes.saturating_add(traffic);
            crossings = crossings.saturating_add(upload);
            cpu_crossings = cpu_crossings.saturating_add(download);
        }
        let source_bytes = actual_source_bytes;
        let cold = if gpu.warmed.load(std::sync::atomic::Ordering::Acquire) {
            0.0
        } else {
            COLD_PROVIDER_SETUP_SECONDS
        };
        let traffic = bytes.saturating_add(source_bytes) as f64;
        let cpu_seconds = estimated_cpu_seconds(
            width,
            bytes,
            source_bytes,
            gpu.operations_per_output,
            gpu.cpu_operations_per_second,
            cpu_crossings,
        );
        let dispatch_floor = cold + CHECKED_DISPATCH_SECONDS;
        // This is the same cost model's dominance proof, before allocating its
        // full placement report. Host-current operands need no restoration; a
        // GPU-bound parent or a device payload still follows the complete path.
        if cpu_crossings == 0
            && context.target() == ExecutionTarget::Cpu
            && cpu_seconds <= dispatch_floor
            && values
                .iter()
                .all(|value| value.storage.payload.device_read().is_none())
        {
            return cpu(context, values);
        }
        if gpu
            .library
            .iter()
            .any(|&library| !context.cuda_library_available(library))
        {
            return cpu(context, values);
        }
        let profile=ExecutionProfile::Portable(ImplementationEstimate{
            cpu:Duration::from_secs_f64(cpu_seconds),
            // Include one complete observation conservatively when future consumers
            // are unknown. Retained device inputs still avoid repeated uploads.
            gpu:Duration::from_secs_f64(dispatch_floor+(traffic/100e9).max(gpu.serial_terms as f64/2e8)+crossings as f64/8e9+bytes as f64/8e9),
            gpu_memory_bytes:bytes.saturating_mul(3).saturating_add(source_bytes.saturating_mul(2).max(crossings)).saturating_add(gpu.workspace_bytes).saturating_add(4096),
            formats:vec![format,ScalarFormat::Uint32],
            provenance:"conservative primitive model: 50 ms first-provider setup, 75 us checked dispatch, 50 GB/s small-footprint or 20 GB/s streaming CPU traffic, 100 GB/s GPU traffic, 8 GB/s physical-owner crossings and one full result observation; completed provider reuse removes setup; ordered lanes limited to 200 million terms/s".into(),
        });
        if context.target() == ExecutionTarget::Gpu
            || context.placement_for(profile).target == ExecutionTarget::Gpu
        {
            let result = context.on_target(ExecutionTarget::Gpu, |context| {
                (gpu.execute)(context, values)
            });
            if result.is_ok() {
                gpu.warmed.store(true, std::sync::atomic::Ordering::Release);
            }
            result
        } else {
            context.on_cpu(|context| cpu(context, values))
        }
    })
}

/// A fresh ready pointwise provider has the default work/rate and starts cold.
/// Prove the same CPU choice before constructing its device closure. No direct
/// device value or stale host mirror is eligible for this preparation shortcut.
#[cfg(feature = "tensor")]
pub(in crate::preparation) fn host_pointwise_is_cheaper(
    context: &staged_compute::KernelContext<'_>,
    output: &ObjectMetadata,
    values: &[&ResidentValue],
) -> staged_compute::Result<bool> {
    if context.target() != ExecutionTarget::Cpu
        || !matches!(output.representation, "f32" | "f64")
        || values.iter().any(|value| {
            value.metadata.representation != output.representation
                || value.storage.payload.device_read().is_some()
        })
    {
        return Ok(false);
    }
    let width = native_format(output.representation).0;
    let bytes = output
        .axes
        .iter()
        .fold(width, |n, axis| n.saturating_mul(axis.len()));
    let mut source_bytes = 0usize;
    for value in values {
        let logical = value
            .metadata
            .axes
            .iter()
            .fold(width, |n, axis| n.saturating_mul(axis.len()));
        if !match output.representation {
            "f32" => host_mirror_current::<f32>(context, value)?,
            "f64" => host_mirror_current::<f64>(context, value)?,
            _ => unreachable!("pointwise host proof admitted only native real fields"),
        } {
            return Ok(false);
        }
        source_bytes = source_bytes.saturating_add(logical);
    }
    Ok(estimated_cpu_seconds(
        width,
        bytes,
        source_bytes,
        1,
        POINTWISE_CPU_OPERATIONS_PER_SECOND,
        0,
    ) <= COLD_PROVIDER_SETUP_SECONDS + CHECKED_DISPATCH_SECONDS)
}

/// Native real owners expose mirror authority without locking a device cache or
/// reading numerical entries. The actual CPU borrow rechecks coherence later.
#[cfg(feature = "tensor")]
fn host_mirror_current<R: 'static>(
    context: &staged_compute::KernelContext<'_>,
    value: &ResidentValue,
) -> staged_compute::Result<bool> {
    let Some((owner, _)) = value.storage.payload.native_read() else {
        return Ok(false);
    };
    let Some(owner) = owner.downcast_ref::<std::sync::Arc<
        staged_compute::HostAllocation<crate::preparation::native_data::NativeData<R>>,
    >>() else {
        return Ok(false);
    };
    Ok(context.host(owner)?.host_is_current())
}

/// Shared CPU estimate in seconds for placement and immediate preparation. Rates
/// describe backend costs only and never affect numerical values or precision.
#[inline]
fn estimated_cpu_seconds(
    width: usize,
    bytes: usize,
    source_bytes: usize,
    operations_per_output: usize,
    operations_per_second: f64,
    restoration_bytes: usize,
) -> f64 {
    let traffic = bytes.saturating_add(source_bytes) as f64;
    // Qualified hot native fields exceed 50 GB/s; use the streaming rate once
    // their footprint leaves the bounded small-array regime.
    let bandwidth = if traffic <= 8.0 * 1024.0 * 1024.0 {
        50e9
    } else {
        20e9
    };
    (traffic / bandwidth)
        .max(bytes as f64 / width as f64 * operations_per_output as f64 / operations_per_second)
        + restoration_bytes as f64 / 8e9
}

/// Storage widths are part of the closed mathematical registry; opaque 128-bit
/// copies require byte arithmetic, while complex kernels require their components.
fn native_format(representation: &str) -> (usize, ScalarFormat) {
    use ScalarFormat::*;
    match representation {
        "i8" => (1, Int8),
        "i16" => (2, Int16),
        "i32" => (4, Int32),
        "i64" | "isize" => (8, Int64),
        "u8" | "bool" => (1, Uint8),
        "u16" => (2, Uint16),
        "u32" => (4, Uint32),
        "u64" | "usize" => (8, Uint64),
        "f32" => (4, Float32),
        "f64" => (8, Float64),
        "i128" | "u128" => (16, Uint8),
        r if r == std::any::type_name::<crate::scalar::ComplexValue<f32>>() => (8, Float32),
        r if r == std::any::type_name::<crate::scalar::ComplexValue<f64>>() => (16, Float64),
        _ => unreachable!("unregistered device representation"),
    }
}
