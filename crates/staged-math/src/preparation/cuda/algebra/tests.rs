//! Device tests verify actual resident payloads, independently of placement estimates.
use super::super::elementwise_tests::device;
use crate::{
    domain::Axis,
    input,
    object::{InferredDefinition, Primitive},
    preparation::{
        BroadcastPrimitive, CapturedObject, ProductPrimitive, ReductionPrimitive, TracePrimitive,
    },
};
use staged_compute::{ExecutionContext, ExecutionMode};
use std::sync::Arc;
fn axis(length: usize) -> Axis {
    Axis::with_length(length).unwrap()
}
fn definition(
    axes: Vec<Axis>,
    inputs: Vec<InferredDefinition>,
    operation: impl Primitive + 'static,
) -> InferredDefinition {
    InferredDefinition::primitive(
        axes.into(),
        inputs.into_iter().map(CapturedObject::new).collect(),
        operation,
    )
    .unwrap()
}
#[test]
#[ignore = "requires explicit partitioned real CUDA qualification"]
fn mapped_folds_and_native_matrix_products_remain_resident() {
    let context = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    macro_rules! check {
        ($r:ty) => {{
            let a = input::fixed_width_values(vec![1 as $r, 2., 3., 4., 5., 6.])
                .into_definition(Arc::from([axis(2), axis(3)]))
                .unwrap()
                .into_inferred();
            let b = input::fixed_width_values(vec![1 as $r, 2., 3., 4., 5., 6.])
                .into_definition(Arc::from([axis(3), axis(2)]))
                .unwrap()
                .into_inferred();
            let product = || ProductPrimitive {
                native: None,
                preserve_matrix_structure: false,
                left: vec![0, 2],
                right: vec![2, 1],
                contracted: vec![3],
                conjugate_left: false,
            };
            let result = definition(
                vec![axis(2), axis(2)],
                vec![a.clone(), b.clone()],
                product(),
            );
            let state = device(result, &context).unwrap();
            assert_eq!(
                state
                    .observe()
                    .unwrap()
                    .values
                    .native_values::<$r>()
                    .unwrap(),
                &[22., 28., 49., 64.]
            );
            drop(state);
            // A provider tag authorizes the established blocked matrix contract.
            fn provider(
                _: &crate::preparation::value::ObjectMetadata,
                _: &[crate::preparation::value::ObjectMetadata],
            ) -> Option<crate::Result<crate::object::PreparedPrimitive>> {
                None
            }
            let mut operation = product();
            operation.native = Some(provider);
            let result = definition(
                vec![axis(2), axis(2)],
                vec![a.clone(), b.clone()],
                operation,
            );
            let state = device(result, &context).unwrap();
            assert_eq!(
                state
                    .observe()
                    .unwrap()
                    .values
                    .native_values::<$r>()
                    .unwrap(),
                &[22., 28., 49., 64.]
            );
            drop(state);
            for (retained, reduced, expected) in [
                (vec![0], vec![1], vec![6 as $r, 15.]),
                (vec![1], vec![0], vec![5 as $r, 7., 9.]),
                (vec![], vec![0, 1], vec![21 as $r]),
            ] {
                let axes = retained.iter().map(|&i| a.axes()[i].clone()).collect();
                let reduction = ReductionPrimitive::new(a.axes(), retained, reduced).unwrap();
                let state = device(definition(axes, vec![a.clone()], reduction), &context).unwrap();
                assert_eq!(
                    state
                        .observe()
                        .unwrap()
                        .values
                        .native_values::<$r>()
                        .unwrap(),
                    expected
                );
                drop(state);
            }
            let square = input::fixed_width_values(vec![1 as $r, 2., 3., 4.])
                .into_definition(Arc::from([axis(2), axis(2)]))
                .unwrap()
                .into_inferred();
            let state = device(
                definition(vec![], vec![square], TracePrimitive(2)),
                &context,
            )
            .unwrap();
            assert_eq!(
                state
                    .observe()
                    .unwrap()
                    .values
                    .native_values::<$r>()
                    .unwrap(),
                &[5.]
            );
            drop(state);
            let vector = input::fixed_width_values(vec![-0 as $r, 2 as $r, 3 as $r])
                .into_definition(Arc::from([axis(3)]))
                .unwrap()
                .into_inferred();
            let state = device(
                definition(
                    vec![axis(2), axis(3)],
                    vec![vector],
                    BroadcastPrimitive(vec![1]),
                ),
                &context,
            )
            .unwrap();
            assert_eq!(
                state
                    .observe()
                    .unwrap()
                    .values
                    .native_values::<$r>()
                    .unwrap(),
                &[0., 2., 3., 0., 2., 3.]
            );
            drop(state);
        }};
    }
    check!(f32);
    check!(f64);
    assert_eq!(context.resident_bytes(), 0);
}
