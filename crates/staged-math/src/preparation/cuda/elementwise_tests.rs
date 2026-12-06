//! Real-device cross-checks force kernel selection independently of cost estimates.
use crate::{
    domain::{Axis, Domain},
    input,
    object::{BinaryArithmetic, ObjectDefinition, UnaryArithmetic},
    preparation::{collector::CapturedObject, general::GeneralPlan, graph, value::ResidentValue},
};
use staged_compute::{
    Definition, ExecutionContext, ExecutionMode, ExecutionProfile, ExecutionTarget,
    ImplementationEstimate, Input,
};
use std::{sync::Arc, time::Duration};
/// A synthetic preference isolates device arithmetic; actual buffers enforce all
/// memory limits. The preference itself reserves no numerical workspace.
fn preference() -> ExecutionProfile {
    ExecutionProfile::Portable(ImplementationEstimate {
        cpu: Duration::from_secs(1),
        gpu: Duration::from_millis(1),
        gpu_memory_bytes: 1,
        formats: vec![],
        provenance: "explicit device correctness test, synthetic preference".into(),
    })
}
/// Uses the heterogeneous public primitive compiler and the actual device scope.
pub(crate) fn device<D: Domain>(
    definition: ObjectDefinition<D>,
    context: &ExecutionContext,
) -> staged_compute::Result<staged_compute::Instance<ResidentValue>> {
    let graph = graph::bind(&[CapturedObject::new(definition)])
        .map_err(crate::preparation::general::failure)?;
    let output = graph.metadata[0].clone();
    let program = GeneralPlan::compile(&graph).map_err(crate::preparation::general::failure)?;
    let source = Input::deferred(output, move |context| {
        let value = program.instantiate(context)?.pop().unwrap();
        assert!(
            value.storage.payload.device_read().is_some(),
            "a CPU fallback is not a device correctness pass"
        );
        Ok(value)
    })
    .with_execution(preference());
    Definition::input(source).initialize(context)
}
#[test]
#[ignore = "requires real CUDA under the explicit partitioned qualification"]
fn real_primitives_match_cpu_bits_and_report_failures_before_publication() {
    let context = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    macro_rules! check {
        ($r:ty) => {{
            let axes: Arc<[Axis]> = Arc::from([Axis::with_length(9)
                .and_then(|a| a.with_name("entry"))
                .unwrap()]);
            let data: Vec<$r> = vec![
                -2.5,
                -1.5,
                -0.5,
                -0.0,
                0.0,
                0.5,
                1.5,
                2.5,
                <$r>::from_bits(1),
            ];
            let source = input::fixed_width_values(data.clone())
                .into_definition(axes.clone())
                .unwrap();
            for operation in [
                UnaryArithmetic::Negation,
                UnaryArithmetic::Conjugation,
                UnaryArithmetic::AbsoluteValue,
                UnaryArithmetic::Floor,
                UnaryArithmetic::Ceiling,
                UnaryArithmetic::Truncation,
                UnaryArithmetic::NearestInteger,
                UnaryArithmetic::SquaredMagnitude,
            ] {
                let state = device(source.unary(operation).unwrap(), &context).unwrap();
                assert_eq!(state.placement_report().target, ExecutionTarget::Gpu);
                let observed = state.observe().unwrap();
                let actual = observed.values.native_values::<$r>().unwrap();
                for (&a, &b) in actual.iter().zip(&data) {
                    let expected = match operation {
                        UnaryArithmetic::Negation => -b,
                        UnaryArithmetic::AbsoluteValue => b.abs(),
                        UnaryArithmetic::Floor => b.floor(),
                        UnaryArithmetic::Ceiling => b.ceil(),
                        UnaryArithmetic::Truncation => b.trunc(),
                        UnaryArithmetic::NearestInteger => b.round_ties_even(),
                        UnaryArithmetic::SquaredMagnitude => b * b,
                        _ => b,
                    };
                    assert_eq!(a.to_bits(), expected.to_bits(), "{operation:?}: {b:?}");
                }
            }
            let right = input::fixed_width_values(vec![2 as $r; 9])
                .into_definition(axes.clone())
                .unwrap();
            for operation in [
                BinaryArithmetic::Addition,
                BinaryArithmetic::Subtraction,
                BinaryArithmetic::Multiplication,
                BinaryArithmetic::Division,
            ] {
                let state =
                    device(source.binary(&right, operation, false).unwrap(), &context).unwrap();
                let observed = state.observe().unwrap();
                for (&a, &b) in observed
                    .values
                    .native_values::<$r>()
                    .unwrap()
                    .iter()
                    .zip(&data)
                {
                    let expected = match operation {
                        BinaryArithmetic::Addition => b + 2.,
                        BinaryArithmetic::Subtraction => b - 2.,
                        BinaryArithmetic::Multiplication => b * 2.,
                        _ => b / 2.,
                    };
                    assert_eq!(a.to_bits(), expected.to_bits(), "{operation:?}: {b:?}");
                }
            }
            let error = device(source.unary(UnaryArithmetic::SquareRoot).unwrap(), &context)
                .err()
                .unwrap();
            assert!(error.to_string().contains("nonnegative"), "{error}");
            assert!(error.to_string().contains("entry=1"), "{error}");
            let maximum = input::fixed_width_values(vec![<$r>::MAX; 9])
                .into_definition(axes)
                .unwrap();
            let error = device(
                maximum
                    .binary(&right, BinaryArithmetic::Multiplication, false)
                    .unwrap(),
                &context,
            )
            .err()
            .unwrap();
            assert!(error.to_string().contains("nonfinite"), "{error}");
        }};
    }
    check!(f32);
    check!(f64);
    assert_eq!(context.resident_bytes(), 0);
}
