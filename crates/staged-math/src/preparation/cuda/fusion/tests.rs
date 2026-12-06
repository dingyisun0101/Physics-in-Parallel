//! Fused regions preserve mathematical errors and retained graph boundaries.
use super::FusionPlan;
use crate::{
    domain::Axis,
    input,
    object::{BinaryArithmetic as Binary, UnaryArithmetic as Unary},
    preparation::{collector::CapturedObject, general::GeneralPlan, graph},
};
use std::sync::Arc;
#[test]
#[ignore = "requires explicit partitioned real CUDA qualification"]
fn exclusive_chains_preserve_precision_errors_and_shared_roots() {
    let context = staged_compute::ExecutionContext::builder()
        .mode(staged_compute::ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    macro_rules! check {
        ($r:ty) => {{
            let axes: Arc<[Axis]> =
                Arc::from([Axis::with_length(7).unwrap().with_name("entry").unwrap()]);
            let values: Vec<$r> = vec![-2., -0.5, -0., 0., 0.5, 2., <$r>::from_bits(1)];
            let source = input::fixed_width_values(values.clone())
                .into_definition(axes.clone())
                .unwrap();
            let parameter = input::fixed_width_values(vec![2 as $r])
                .into_definition(Arc::from([]))
                .unwrap();
            let scaled = source
                .binary(&parameter, Binary::Multiplication, true)
                .unwrap();
            let negative = scaled.unary(Unary::Negation).unwrap();
            let result = negative.unary(Unary::SquaredMagnitude).unwrap();
            let bound = graph::bind(&[CapturedObject::new(result.clone())]).unwrap();
            let (instructions, metadata) = bound.general.as_ref().unwrap();
            assert_eq!(
                FusionPlan::compile(instructions, metadata, &bound.report.outputs)
                    .unwrap()
                    .region_count(),
                1
            );
            let before = context.report().transfers.download_bytes;
            let actual = super::super::elementwise_tests::device(result.clone(), &context).unwrap();
            // Exactly one 4-byte status is observed for the whole numerical chain.
            assert_eq!(context.report().transfers.download_bytes - before, 4);
            let observed = actual.observe().unwrap();
            for (&value, &source) in observed
                .values
                .native_values::<$r>()
                .unwrap()
                .iter()
                .zip(&values)
            {
                let expected = -(source * 2.);
                assert_eq!(value.to_bits(), (expected * expected).to_bits());
            }
            let middle = bound.report.outputs[0] - 1;
            let end = bound.report.outputs[0];
            let middle_metadata = metadata[middle].clone();
            let final_metadata = metadata[end].clone();
            let program = Arc::new(GeneralPlan::compile(&bound).unwrap());
            let selection = program.select(vec![middle], &[]);
            let selected_program = Arc::clone(&program);
            let middle_state = actual
                .derive(middle_metadata, move |scope, _| {
                    scope.on_target(staged_compute::ExecutionTarget::Gpu, |scope| {
                        Ok(selection
                            .evaluate(&selected_program, scope, &[])?
                            .pop()
                            .unwrap())
                    })
                })
                .unwrap();
            let selection = program.select(vec![end], &[(middle, 0)]);
            let from_live = middle_state
                .derive(final_metadata, move |scope, live| {
                    scope.on_target(staged_compute::ExecutionTarget::Gpu, |scope| {
                        Ok(selection
                            .evaluate(&program, scope, std::slice::from_ref(live))?
                            .pop()
                            .unwrap())
                    })
                })
                .unwrap();
            assert_eq!(
                from_live
                    .observe()
                    .unwrap()
                    .values
                    .native_values::<$r>()
                    .unwrap(),
                observed.values.native_values::<$r>().unwrap()
            );
            drop(from_live);
            drop(middle_state);
            drop(actual);
            // An exposed intermediate is never absorbed into a private region.
            let shared =
                graph::bind(&[CapturedObject::new(negative), CapturedObject::new(result)]).unwrap();
            let (instructions, metadata) = shared.general.as_ref().unwrap();
            assert_eq!(
                FusionPlan::compile(instructions, metadata, &shared.report.outputs)
                    .unwrap()
                    .region_count(),
                1
            ); // multiplication + negation; final result is a separate root
            let bad = input::fixed_width_values(vec![-1 as $r, 4., 9., 16., 25., 36., 49.])
                .into_definition(axes)
                .unwrap()
                .unary(Unary::SquareRoot)
                .unwrap()
                .unary(Unary::Negation)
                .unwrap();
            let error = super::super::elementwise_tests::device(bad, &context)
                .err()
                .unwrap();
            assert!(error.to_string().contains("nonnegative"), "{error}");
            assert!(error.to_string().contains("entry=1"), "{error}");
        }};
    }
    check!(f32);
    check!(f64);
    // A scalar used as both recurrence input and parameter has a distinct slot.
    let scalar = input::fixed_width_values(vec![2f32])
        .into_definition(Arc::from([]))
        .unwrap();
    let result = scalar
        .binary(&scalar, Binary::Multiplication, true)
        .unwrap()
        .unary(Unary::Negation)
        .unwrap();
    let actual = super::super::elementwise_tests::device(result, &context).unwrap();
    assert_eq!(
        actual
            .observe()
            .unwrap()
            .values
            .native_values::<f32>()
            .unwrap(),
        &[-4.]
    );
    drop(actual);
    assert_eq!(context.resident_bytes(), 0);
}
