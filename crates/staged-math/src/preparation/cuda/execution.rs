//! Device choice over admitted operands; no numerical representation changes here.
use crate::object::PreparedPrimitive;
use crate::preparation::value::{ObjectMetadata, ResidentValue};
use staged_compute::{
    CudaLibrary, ExecutionProfile, ExecutionTarget, ImplementationEstimate, ScalarFormat,
};
use std::time::Duration;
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
            cpu_operations_per_second: 5e9,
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
    inputs: &[ObjectMetadata],
    gpu: PreparedCudaPrimitive,
    cpu: PreparedPrimitive,
) -> PreparedPrimitive {
    let (width, format) = native_format(output.representation);
    let bytes = output
        .axes
        .iter()
        .fold(width, |n, a| n.saturating_mul(a.len()));
    let source_bytes = inputs
        .iter()
        .map(|m| {
            m.axes
                .iter()
                .fold(native_format(m.representation).0, |n, a| {
                    n.saturating_mul(a.len())
                })
        })
        .fold(0usize, usize::saturating_add);
    Box::new(move |context, values: &[&ResidentValue]| {
        if context.gpu_capabilities().is_none() {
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
        if bytes.saturating_add(source_bytes) < 16_384
            && cpu_crossings == 0
            && context.target() == ExecutionTarget::Cpu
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
        let source_bytes = actual_source_bytes;
        let cold = if gpu.warmed.load(std::sync::atomic::Ordering::Acquire) {
            0.0
        } else {
            0.050
        };
        let traffic = bytes.saturating_add(source_bytes) as f64;
        // The bounded hot-array measurements exceed 50 GB/s for native fields;
        // use a lower streaming rate once the footprint leaves that small regime.
        let cpu_bandwidth = if traffic <= 8.0 * 1024.0 * 1024.0 {
            50e9
        } else {
            20e9
        };
        let profile=ExecutionProfile::Portable(ImplementationEstimate{
            cpu:Duration::from_secs_f64((traffic/cpu_bandwidth).max(bytes as f64 / width as f64 * gpu.operations_per_output as f64 / gpu.cpu_operations_per_second)+cpu_crossings as f64/8e9),
            // Include one complete observation conservatively when future consumers
            // are unknown. Retained device inputs still avoid repeated uploads.
            gpu:Duration::from_secs_f64(cold+0.000075+(traffic/100e9).max(gpu.serial_terms as f64/2e8)+crossings as f64/8e9+bytes as f64/8e9),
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
