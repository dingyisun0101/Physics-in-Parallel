//! GPU writeback must stay coherent with native owners, views and later CPU edits.
use super::elementwise_tests::device;
use crate::{
    domain::{Axis, Selection},
    input,
    object::UnaryArithmetic,
    preparation::value::NativeSnapshot,
};
use staged_compute::{ExecutionContext, ExecutionMode};
use std::sync::Arc;
#[test]
#[ignore = "requires explicit partitioned real CUDA qualification"]
fn native_owner_device_writes_preserve_unselected_values_and_cpu_edits() {
    let context = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    macro_rules! check {
        ($r:ty) => {{
            let axes: Arc<[Axis]> = Arc::from([Axis::with_length(4).unwrap()]);
            let definition = input::fixed_width_values(vec![10 as $r, 20., 30., 40.])
                .into_definition(Arc::clone(&axes))
                .unwrap();
            let mut destination = definition
                .prepare(&context)
                .unwrap()
                .compute
                .initialize()
                .unwrap();
            let selection = Selection::new()
                .select_progression(1, 2, 2, 2)
                .unwrap()
                .resolve(&axes)
                .unwrap();
            let source = input::fixed_width_values(vec![7 as $r, 8.])
                .into_definition(Arc::clone(&selection.axes))
                .unwrap();
            let result = device(
                source.unary(UnaryArithmetic::Conjugation).unwrap(),
                &context,
            )
            .unwrap();
            let before = context.report().transfers.download_bytes;
            destination
                .edit_using(&result, |scope, destination, result| {
                    let target = destination.storage.selected(&axes, &selection);
                    result.storage.copy_into(scope, &target, &result.metadata)
                })
                .unwrap();
            assert_eq!(
                context.report().transfers.download_bytes,
                before,
                "device assignment must not read back numerical state"
            );
            // The ready pointwise path sees a host owner whose current values
            // live on CUDA. Deferred alternative construction must still restore
            // its authoritative GPU edits before any selected native execution.
            {
                let metadata = destination.metadata();
                let negated = crate::preparation::ready::unary(
                    &destination,
                    &metadata,
                    metadata.clone(),
                    crate::preparation::operations::UnaryPrimitive(UnaryArithmetic::Negation),
                )
                .unwrap();
                assert_eq!(
                    negated
                        .observe()
                        .unwrap()
                        .values
                        .native_values::<$r>()
                        .unwrap(),
                    &[-10., -7., -30., -8.]
                );
            }
            assert_eq!(
                destination
                    .observe()
                    .unwrap()
                    .values
                    .native_values::<$r>()
                    .unwrap(),
                &[10., 7., 30., 8.]
            );
            // A subsequent partial CPU write must first preserve every GPU edit.
            let first = Selection::new()
                .fix_index(1, 1)
                .unwrap()
                .resolve(&axes)
                .unwrap();
            destination
                .edit_using(&result, |scope, destination, _| {
                    destination.storage.write_selection(
                        scope,
                        &axes,
                        &first,
                        &NativeSnapshot::new(vec![1 as $r]),
                    )
                })
                .unwrap();
            assert_eq!(
                destination
                    .observe()
                    .unwrap()
                    .values
                    .native_values::<$r>()
                    .unwrap(),
                &[1., 7., 30., 8.]
            );
            // A complete-input square proof must not survive a device write.
            let mut bounded = input::fixed_width_values(vec![2 as $r; 4])
                .into_definition(Arc::clone(&axes))
                .unwrap()
                .prepare(&context)
                .unwrap()
                .compute
                .initialize()
                .unwrap();
            let large = input::fixed_width_values(vec![<$r>::MAX; 4])
                .into_definition(Arc::clone(&axes))
                .unwrap();
            let large =
                device(large.unary(UnaryArithmetic::Conjugation).unwrap(), &context).unwrap();
            bounded
                .edit_using(&large, |scope, target, source| {
                    source
                        .storage
                        .copy_into(scope, &target.storage, &source.metadata)
                })
                .unwrap();
            let metadata = bounded.metadata();
            let error = crate::preparation::ready::unary(
                &bounded,
                &metadata,
                metadata.clone(),
                crate::preparation::operations::UnaryPrimitive(UnaryArithmetic::SquaredMagnitude),
            )
            .err()
            .expect("a GPU write must invalidate the native square proof");
            assert_eq!(error.kind(), crate::ErrorKind::Overflow);
            assert_eq!(
                bounded
                    .observe()
                    .unwrap()
                    .values
                    .native_values::<$r>()
                    .unwrap(),
                &[<$r>::MAX; 4]
            );
            drop(large);
            drop(bounded);
            drop(result);
            drop(destination);
        }};
    }
    check!(f32);
    check!(f64);
    assert_eq!(context.resident_bytes(), 0);
}
#[test]
#[ignore = "requires explicit partitioned real CUDA qualification"]
fn failed_gpu_calculation_does_not_poison_authoritative_native_inputs() {
    use crate::object::Primitive;
    let context = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    let axes: Arc<[Axis]> = Arc::from([Axis::with_length(2).unwrap()]);
    let input = input::fixed_width_values(vec![-1f32, 4.])
        .into_definition(axes)
        .unwrap();
    let source = input
        .prepare(&context)
        .unwrap()
        .compute
        .initialize()
        .unwrap();
    let metadata = source.metadata();
    let sqrt = crate::preparation::UnaryPrimitive(UnaryArithmetic::SquareRoot)
        .cuda_lower(&metadata, std::slice::from_ref(&metadata))
        .unwrap()
        .unwrap();
    let error = source
        .derive(metadata.clone(), move |scope, source| {
            Ok(crate::preparation::value::ResidentValue {
                metadata: source.metadata.clone(),
                storage: sqrt.run(scope, &[source])?,
            })
        })
        .err()
        .unwrap();
    assert!(error.to_string().contains("nonnegative"), "{error}");
    assert_eq!(
        source
            .observe()
            .unwrap()
            .values
            .native_values::<f32>()
            .unwrap(),
        &[-1., 4.]
    );
    let copy = crate::preparation::CopyPrimitive
        .cuda_lower(&metadata, std::slice::from_ref(&metadata))
        .unwrap()
        .unwrap();
    let result = source
        .derive(metadata, move |scope, source| {
            Ok(crate::preparation::value::ResidentValue {
                metadata: source.metadata.clone(),
                storage: copy.run(scope, &[source])?,
            })
        })
        .unwrap();
    assert_eq!(
        result
            .observe()
            .unwrap()
            .values
            .native_values::<f32>()
            .unwrap(),
        &[-1., 4.]
    );
    drop(result);
    drop(source);
    assert_eq!(context.resident_bytes(), 0);
}
#[test]
#[ignore = "requires explicit partitioned real CUDA qualification"]
fn rejected_write_workspace_preserves_the_native_destination() {
    let context = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .gpu_memory_limit_bytes(2070)
        .build()
        .unwrap();
    let axes: Arc<[Axis]> = Arc::from([Axis::with_length(256).unwrap()]);
    let selected = Selection::new()
        .select_progression(1, 2, 2, 128)
        .unwrap()
        .resolve(&axes)
        .unwrap();
    let input = input::fixed_width_values(vec![1f32; 256])
        .into_definition(Arc::clone(&axes))
        .unwrap();
    let mut destination = input
        .prepare(&context)
        .unwrap()
        .compute
        .initialize()
        .unwrap();
    // Construct an independent resident fixture without the unrelated source
    // evaluator's transient allocations consuming the tiny workspace budget.
    let metadata =
        crate::preparation::graph::bind(&[crate::preparation::collector::CapturedObject::new(
            input::fixed_width_values(vec![2f32; 128])
                .into_definition(Arc::clone(&selected.axes))
                .unwrap(),
        )])
        .unwrap()
        .metadata[0]
            .clone();
    let result_metadata = metadata.clone();
    let source = staged_compute::Definition::input(staged_compute::Input::deferred(
        metadata,
        move |scope| {
            scope.on_target(staged_compute::ExecutionTarget::Gpu, |scope| {
                Ok(crate::preparation::value::ResidentValue {
                    metadata: result_metadata.clone(),
                    storage: super::device::output::<f32>(
                        scope.upload(<f32 as super::device::DeviceElement>::native_bytes(
                            &[2f32; 128],
                        ))?,
                        &result_metadata.axes,
                    ),
                })
            })
        },
    ))
    .initialize(&context)
    .unwrap();
    let error = destination
        .edit_using(&source, |scope, destination, source| {
            let target = destination.storage.selected(&axes, &selected);
            source.storage.copy_into(scope, &target, &source.metadata)
        })
        .err()
        .unwrap();
    assert!(error.to_string().contains("budget exceeded"), "{error}");
    let downloaded = context.report().transfers.download_bytes;
    assert_eq!(
        destination
            .observe()
            .unwrap()
            .values
            .native_values::<f32>()
            .unwrap(),
        &[1f32; 256]
    );
    assert_eq!(
        context.report().transfers.download_bytes,
        downloaded,
        "rejected admission must not invalidate the authoritative host values"
    );
    drop(source);
    drop(destination);
    assert_eq!(context.resident_bytes(), 0);
}
