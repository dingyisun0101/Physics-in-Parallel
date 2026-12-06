//! Opt-in source-matched complete-call samples; never used by placement policy.
use crate::{
    object::{BinaryArithmetic, PreparedPrimitive, Primitive, UnaryArithmetic},
    preparation::{
        cuda::PreparedCudaPrimitive,
        value::{ObjectMetadata, ResidentValue},
    },
};
use staged_compute::{ExecutionContext, Instance};
use std::{hint::black_box, sync::Arc, time::Instant};
/// The caller supplies each owning module's real CPU and device implementations.
/// Timed calls include admission, allocation, validation and checked completion;
/// observations are a separate complete-cost variant. Forced placement isolates
/// providers and is never presented as an automatic placement measurement.
pub(crate) fn compare(
    context: &ExecutionContext,
    source: &Instance<ResidentValue>,
    metadata: ObjectMetadata,
    cpu: PreparedPrimitive,
    gpu: PreparedCudaPrimitive,
    arity: usize,
    operation: &str,
) {
    compare_sources(context, source, None, metadata, cpu, gpu, arity, operation)
}
/// Independent right-hand sides retain the same admission and timed lifecycle.
#[expect(
    clippy::too_many_arguments,
    reason = "One complete provider-comparison fixture; this helper is test-only."
)]
pub(crate) fn compare_sources(
    context: &ExecutionContext,
    source: &Instance<ResidentValue>,
    right: Option<&Instance<ResidentValue>>,
    metadata: ObjectMetadata,
    cpu: PreparedPrimitive,
    gpu: PreparedCudaPrimitive,
    arity: usize,
    operation: &str,
) {
    if std::env::var_os("STAGED_CUDA_MEASURE").is_none() {
        return;
    }
    let run = |device: bool, observe: bool| {
        let execute = |scope: &staged_compute::KernelContext<'_>,
                       source: &ResidentValue,
                       right: &ResidentValue| {
            let inputs = [source, right];
            let storage = if device {
                gpu.run(scope, &inputs[..arity])?
            } else {
                cpu(scope, &inputs[..arity])?
            };
            Ok(ResidentValue {
                metadata: metadata.clone(),
                storage,
            })
        };
        let result = if let Some(right) = right {
            source.derive_with(right, metadata.clone(), execute)
        } else {
            source.derive(metadata.clone(), |scope, source| {
                execute(scope, source, source)
            })
        }
        .unwrap();
        if observe {
            black_box(result.observe().unwrap());
        }
        black_box(result);
    };
    let before = context.report();
    let started = Instant::now();
    run(true, false);
    let first_gpu_ns = started.elapsed().as_nanos();
    let first = context.report();
    assert!(
        first.gpu_launches > before.gpu_launches,
        "a CPU fallback is not a GPU provider measurement"
    );
    run(false, false);
    for round in 1..=3 {
        for observe in [false, true] {
            let mut cpu_samples = Vec::new();
            let mut gpu_samples = Vec::new();
            for sample in 0..9 {
                for device in if sample % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                } {
                    let started = Instant::now();
                    run(device, observe);
                    let ns = started.elapsed().as_nanos() as f64;
                    if device {
                        gpu_samples.push(ns);
                    } else {
                        cpu_samples.push(ns);
                    }
                }
            }
            let report = context.report();
            println!(
                "CUDA_MEASUREMENT {{\"operation\":\"{operation}\",\"representation\":\"{}\",\"entries\":{},\"round\":{round},\"includes_observation\":{observe},\"forced_provider\":true,\"first_gpu_ns\":{first_gpu_ns},\"cpu_samples_ns\":{cpu_samples:?},\"gpu_samples_ns\":{gpu_samples:?},\"gpu_launches\":{},\"upload_bytes\":{},\"download_bytes\":{},\"cpu_retained_bytes\":{},\"gpu_retained_bytes\":{}}}",
                metadata.representation,
                crate::domain::validate_axes(&metadata.axes).unwrap(),
                report.gpu_launches - before.gpu_launches,
                report.transfers.upload_bytes - before.transfers.upload_bytes,
                report.transfers.download_bytes - before.transfers.download_bytes,
                report.cpu_resident_bytes,
                report.gpu_resident_bytes
            );
        }
    }
}
#[test]
#[ignore = "requires explicit partitioned CUDA performance qualification"]
fn complete_provider_costs_cover_native_domains_metrics_and_products() {
    if std::env::var_os("STAGED_CUDA_MEASURE").is_none() {
        return;
    }
    let context = ExecutionContext::builder()
        .mode(staged_compute::ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    let axes: Arc<[crate::domain::Axis]> =
        Arc::from([crate::domain::Axis::with_length(262144).unwrap()]);
    macro_rules! native {($($r:ty),*)=>{$({
        let definition=crate::input::fixed_width_values(vec![2 as $r;262144]).into_definition(axes.clone()).unwrap();let source=definition.prepare(&context).unwrap().compute.initialize().unwrap();let metadata=source.metadata();
        let op=crate::preparation::BinaryPrimitive{operation:BinaryArithmetic::Addition,scalar_right:false};let inputs=[metadata.clone(),metadata.clone()];let cpu=op.lower(&metadata,&inputs).unwrap();let gpu=op.cuda_lower(&metadata,&inputs).unwrap().unwrap();compare(&context,&source,metadata.clone(),cpu,gpu,2,"elementwise addition");
        drop(source);
    })*};}
    native!(i8, i16, i32, i64, u8, u16, u32, u64, f32, f64);
    macro_rules! real {
        ($r:ty) => {{
            let definition = crate::input::fixed_width_values(vec![2 as $r; 262144])
                .into_definition(axes.clone())
                .unwrap();
            let source = definition
                .prepare(&context)
                .unwrap()
                .compute
                .initialize()
                .unwrap();
            let metadata = source.metadata();
            let inputs = std::slice::from_ref(&metadata);
            for operation in [UnaryArithmetic::Negation, UnaryArithmetic::SquareRoot] {
                let op = crate::preparation::UnaryPrimitive(operation);
                compare(
                    &context,
                    &source,
                    metadata.clone(),
                    op.lower(&metadata, inputs).unwrap(),
                    op.cuda_lower(&metadata, inputs).unwrap().unwrap(),
                    1,
                    if matches!(operation, UnaryArithmetic::Negation) {
                        "elementwise negation"
                    } else {
                        "elementwise square root"
                    },
                );
            }
            let op = crate::preparation::CopyPrimitive;
            compare(
                &context,
                &source,
                metadata.clone(),
                op.lower(&metadata, inputs).unwrap(),
                op.cuda_lower(&metadata, inputs).unwrap().unwrap(),
                1,
                "native layout copy",
            );
            let mut output = metadata.clone();
            output.axes = Arc::from([]);
            let op = crate::preparation::MetricPrimitive {
                reduction: true,
                squared: false,
                maximum: false,
            };
            compare(
                &context,
                &source,
                output.clone(),
                op.lower(&output, inputs).unwrap(),
                op.cuda_lower(&output, inputs).unwrap().unwrap(),
                1,
                "scaled norm",
            );
            let matrix_axes: Arc<[crate::domain::Axis]> = Arc::from([
                crate::domain::Axis::with_length(256).unwrap(),
                crate::domain::Axis::with_length(256).unwrap(),
            ]);
            let definition = crate::input::fixed_width_values(vec![0.5 as $r; 256 * 256])
                .into_definition(matrix_axes)
                .unwrap();
            let matrix = definition
                .prepare(&context)
                .unwrap()
                .compute
                .initialize()
                .unwrap();
            let metadata = matrix.metadata();
            let inputs = [metadata.clone(), metadata.clone()];
            let op = crate::preparation::ProductPrimitive {
                native: None,
                preserve_matrix_structure: false,
                left: vec![0, 2],
                right: vec![2, 1],
                contracted: vec![256],
                conjugate_left: false,
            };
            compare(
                &context,
                &matrix,
                metadata.clone(),
                op.lower(&metadata, &inputs).unwrap(),
                op.cuda_lower(&metadata, &inputs).unwrap().unwrap(),
                2,
                "ordered matrix contraction",
            );
            compare(
                &context,
                &matrix,
                metadata.clone(),
                op.lower(&metadata, &inputs).unwrap(),
                super::matrix_product(&metadata, &inputs, 256)
                    .unwrap()
                    .unwrap(),
                2,
                "native cuBLAS product versus checked CPU core",
            );
            drop(matrix);
            drop(source);
        }};
    }
    real!(f32);
    real!(f64);
    assert_eq!(context.resident_bytes(), 0);
}
