//! Mathematical oracles include extreme scales, empty vectors and explicit axes.
use super::super::elementwise_tests::device;
use crate::{
    domain::Axis,
    input,
    object::InferredDefinition,
    preparation::{AxisMetric, CapturedObject, MetricPrimitive, Normalization},
};
use staged_compute::{ExecutionContext, ExecutionMode};
use std::sync::Arc;
#[test]
#[ignore = "requires explicit partitioned real CUDA qualification"]
fn scaled_norms_and_normalization_cover_both_real_precisions() {
    let context = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    macro_rules! check {
        ($r:ty) => {{
            let axes: Arc<[Axis]> =
                Arc::from([Axis::with_length(2).unwrap(), Axis::with_length(2).unwrap()]);
            let source = input::fixed_width_values(vec![3 as $r, 4., 5., 12.])
                .into_definition(axes.clone())
                .unwrap()
                .into_inferred();
            for squared in [false, true] {
                let result = InferredDefinition::primitive(
                    Arc::from([axes[0].clone()]),
                    vec![CapturedObject::new(source.clone())],
                    AxisMetric { axis: 1, squared },
                )
                .unwrap();
                let state = device(result, &context).unwrap();
                let observed = state.observe().unwrap();
                let expected = if squared {
                    [25 as $r, 169.]
                } else {
                    [5 as $r, 13.]
                };
                for (&a, b) in observed
                    .values
                    .native_values::<$r>()
                    .unwrap()
                    .iter()
                    .zip(expected)
                {
                    assert!((a - b).abs() <= 64 as $r * <$r>::EPSILON * b);
                }
            }
            let result = InferredDefinition::primitive(
                axes.clone(),
                vec![CapturedObject::new(source.clone())],
                Normalization(Some(1)),
            )
            .unwrap();
            let state = device(result, &context).unwrap();
            let observed = state.observe().unwrap();
            for (&a, b) in observed.values.native_values::<$r>().unwrap().iter().zip([
                3 as $r / 5.,
                4 as $r / 5.,
                5 as $r / 13.,
                12 as $r / 13.,
            ]) {
                assert!((a - b).abs() <= 64 as $r * <$r>::EPSILON);
            }
            drop(observed);
            drop(state);
            let extreme = input::fixed_width_values(vec![<$r>::MAX / 4 as $r; 2])
                .into_definition(Arc::from([Axis::with_length(2).unwrap()]))
                .unwrap()
                .into_inferred();
            let result = InferredDefinition::primitive(
                extreme.axes().into(),
                vec![CapturedObject::new(extreme.clone())],
                Normalization(None),
            )
            .unwrap();
            let state = device(result, &context).unwrap();
            let observed = state.observe().unwrap();
            for &a in observed.values.native_values::<$r>().unwrap() {
                assert!((a - (0.5 as $r).sqrt()).abs() <= 64 as $r * <$r>::EPSILON);
            }
            drop(observed);
            drop(state);
            let empty = input::fixed_width_values(Vec::<$r>::new())
                .into_definition(Arc::from([Axis::with_length(0).unwrap()]))
                .unwrap()
                .into_inferred();
            let result = InferredDefinition::primitive(
                Arc::from([]),
                vec![CapturedObject::new(empty)],
                MetricPrimitive {
                    reduction: true,
                    squared: false,
                    maximum: false,
                },
            )
            .unwrap();
            let state = device(result, &context).unwrap();
            assert_eq!(
                state
                    .observe()
                    .unwrap()
                    .values
                    .native_values::<$r>()
                    .unwrap(),
                &[0.]
            );
            drop(state);
            let zero = input::fixed_width_values(vec![0 as $r; 2])
                .into_definition(Arc::from([Axis::with_length(2).unwrap()]))
                .unwrap()
                .into_inferred();
            let result = InferredDefinition::primitive(
                zero.axes().into(),
                vec![CapturedObject::new(zero)],
                Normalization(None),
            )
            .unwrap();
            let error = device(result, &context).err().unwrap();
            assert!(error.to_string().contains("zero vector"), "{error}");
        }};
    }
    check!(f32);
    check!(f64);
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
#[ignore = "requires explicit partitioned real CUDA qualification"]
fn complex_metrics_cover_moduli_maxima_scaling_and_empty_errors() {
    use crate::scalar::ComplexValue;
    let context = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    macro_rules! check {
        ($r:ty) => {{
            let axes: Arc<[Axis]> = Arc::from([Axis::with_length(2).unwrap()]);
            let source = input::fixed_width_values(vec![
                ComplexValue::new(3 as $r, 4.),
                ComplexValue::new(5 as $r, 12.),
            ])
            .into_definition(axes.clone())
            .unwrap()
            .into_inferred();
            for (reduction, maximum, expected) in [
                (false, false, vec![5 as $r, 13.]),
                (true, true, vec![13 as $r]),
                (true, false, vec![(194 as $r).sqrt()]),
            ] {
                let output = if reduction {
                    Arc::from([])
                } else {
                    axes.clone()
                };
                let result = InferredDefinition::primitive(
                    output,
                    vec![CapturedObject::new(source.clone())],
                    MetricPrimitive {
                        reduction,
                        squared: false,
                        maximum,
                    },
                )
                .unwrap();
                let result = device(result, &context).unwrap();
                let observed = result.observe().unwrap();
                for (&a, b) in observed
                    .values
                    .native_values::<$r>()
                    .unwrap()
                    .iter()
                    .zip(expected)
                {
                    assert!((a - b).abs() <= 128 as $r * <$r>::EPSILON * b);
                }
            }
            let empty = input::fixed_width_values(Vec::<ComplexValue<$r>>::new())
                .into_definition(Arc::from([Axis::with_length(0).unwrap()]))
                .unwrap()
                .into_inferred();
            let result = InferredDefinition::primitive(
                Arc::from([]),
                vec![CapturedObject::new(empty)],
                MetricPrimitive {
                    reduction: true,
                    squared: false,
                    maximum: true,
                },
            )
            .unwrap();
            let error = device(result, &context).err().unwrap();
            assert!(error.to_string().contains("empty"), "{error}");
        }};
    }
    check!(f32);
    check!(f64);
    assert_eq!(context.resident_bytes(), 0);
}
