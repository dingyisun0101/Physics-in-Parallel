//! A sparse source never expands to a dense matrix for a device action.
use super::super::elementwise_tests::device;
use crate::{
    domain::Axis,
    input,
    object::{InferredDefinition, Storage},
    preparation::{CapturedObject, ProductPrimitive},
};
use staged_compute::{ExecutionContext, ExecutionMode};
use std::sync::Arc;
#[test]
#[ignore = "requires explicit partitioned real CUDA qualification"]
fn compressed_actions_use_only_stored_source_entries() {
    let context = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    macro_rules! check {
        ($r:ty) => {{
            let matrix = input::fixed_width_values(vec![2 as $r, 0., 3., 0., 4., 0.])
                .into_definition(Arc::from([
                    Axis::with_length(2).unwrap(),
                    Axis::with_length(3).unwrap(),
                ]))
                .unwrap()
                .with_storage(Storage::Sparse)
                .unwrap()
                .into_inferred();
            let right = input::fixed_width_values(vec![1 as $r, 2., 3.])
                .into_definition(Arc::from([Axis::with_length(3).unwrap()]))
                .unwrap()
                .into_inferred();
            let result = InferredDefinition::primitive(
                Arc::from([Axis::with_length(2).unwrap()]),
                vec![CapturedObject::new(matrix), CapturedObject::new(right)],
                ProductPrimitive {
                    native: None,
                    preserve_matrix_structure: false,
                    left: vec![0, 1],
                    right: vec![1],
                    contracted: vec![3],
                    conjugate_left: false,
                },
            )
            .unwrap()
            .with_storage(Storage::Dense)
            .unwrap();
            let state = device(result, &context).unwrap();
            assert_eq!(
                state
                    .observe()
                    .unwrap()
                    .values
                    .native_values::<$r>()
                    .unwrap(),
                &[11., 8.]
            );
            drop(state);
        }};
    }
    check!(f32);
    check!(f64);
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
#[ignore = "requires explicit partitioned CUDA performance qualification"]
fn measure_compressed_provider_costs() {
    if std::env::var_os("STAGED_CUDA_MEASURE").is_none() {
        return;
    }
    use crate::object::Primitive;
    let context = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    let n = 65536usize;
    macro_rules! check {
        ($r:ty) => {{
            let axes: Arc<[Axis]> =
                Arc::from([Axis::with_length(n).unwrap(), Axis::with_length(n).unwrap()]);
            let mut entries = Vec::with_capacity(2 * n);
            for row in 0..n {
                entries.push((row * n + row, 1 as $r));
                entries.push((row * n + (row + 1) % n, 2 as $r));
            }
            entries.sort_unstable_by_key(|(entry, _)| *entry);
            let definition = InferredDefinition::primitive(
                axes,
                Vec::new(),
                crate::preparation::IndexedNative {
                    entries: entries.into(),
                },
            )
            .unwrap()
            .with_representation::<$r>()
            .unwrap();
            let left = definition
                .prepare(&context)
                .unwrap()
                .compute
                .initialize()
                .unwrap();
            let definition = input::fixed_width_values(vec![1 as $r; n])
                .into_definition(Arc::from([Axis::with_length(n).unwrap()]))
                .unwrap();
            let right = definition
                .prepare(&context)
                .unwrap()
                .compute
                .initialize()
                .unwrap();
            let mut output = right.metadata();
            output.storage = Storage::Dense;
            let inputs = [left.metadata(), right.metadata()];
            let op = ProductPrimitive {
                native: None,
                preserve_matrix_structure: false,
                left: vec![0, 1],
                right: vec![1],
                contracted: vec![n],
                conjugate_left: false,
            };
            super::super::measurement::compare_sources(
                &context,
                &left,
                Some(&right),
                output.clone(),
                op.lower(&output, &inputs).unwrap(),
                op.cuda_lower(&output, &inputs).unwrap().unwrap(),
                2,
                "compressed sparse action",
            );
            drop(right);
            drop(left);
        }};
    }
    check!(f32);
    check!(f64);
    assert_eq!(context.resident_bytes(), 0);
}
