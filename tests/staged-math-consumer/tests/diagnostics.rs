#![cfg(feature = "scalar-cpu")]
use staged_math::{
    ErrorKind, NewObject, WriteResultTo, execution::ExecutionContext, input, real, scalar::Scalar,
};

#[test]
fn literal_binding_preserves_nonzero_magnitude_or_explains_the_failed_requirement() {
    let context = ExecutionContext::cpu().unwrap();
    let tiny = real!(1e-100);
    let prepared = tiny.prepare(&context).unwrap();
    assert_eq!(
        prepared
            .binding_report()
            .objects
            .last()
            .unwrap()
            .representation,
        "f64"
    );
    assert_eq!(
        prepared
            .initialize()
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        1e-100_f64
    );
    assert_eq!(
        tiny.with_representation::<f32>()
            .unwrap()
            .prepare(&context)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Representation
    );
    let unavailable = real!(1e-9999).prepare(&context).err().unwrap();
    assert_eq!(unavailable.kind(), ErrorKind::Representation);
    assert!(unavailable.to_string().contains("underflows"));
    assert_eq!(
        real!(0e-9999)
            .initialize(&context)
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        0.0
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn deferred_scalar_failures_preserve_the_numerical_category_and_operation() {
    let context = ExecutionContext::cpu().unwrap();
    let maximum = Scalar::from_initializer(input::native_value(f64::MAX)).unwrap();
    let total = (&maximum)
        .write_result_to(NewObject)
        .scalar_addition(&maximum)
        .unwrap();
    for _ in 0..2 {
        let error = total.initialize(&context).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Overflow);
        let text = error.to_string();
        for detail in ["addition", "object", "f64", "entry []"] {
            assert!(text.contains(detail), "{text}");
        }
        assert_eq!(context.resident_bytes(), 0);
    }
    let invalid = Scalar::from_initializer(input::native_value(f32::NAN)).unwrap();
    assert_eq!(
        invalid.initialize(&context).err().unwrap().kind(),
        ErrorKind::NonFinite
    );
}

#[cfg(feature = "cpu")]
#[test]
fn deferred_tensor_failures_identify_original_logical_labels_and_partial_sum() {
    use staged_math::{
        scalar::IntegerBounds,
        tensor::{Axis, Selection, Tensor},
    };
    let context = ExecutionContext::cpu().unwrap();
    let axes = [
        Axis::with_integer_indices("site", -2..=0).unwrap(),
        Axis::with_labels("component", ["x", "y"]).unwrap(),
    ];
    let values = Tensor::from_initializer(
        axes,
        input::native_values(vec![1_f32, 1.0, 1.0, f32::MAX, 1.0, f32::MAX]),
    )
    .unwrap();
    let component = values
        .view(Selection::new().fix_index("component", "y").unwrap())
        .unwrap();
    let total = (&component).write_result_to(NewObject).summation().unwrap();
    let error = total.initialize(&context).err().unwrap();
    assert_eq!(error.kind(), ErrorKind::Overflow);
    assert!(error.to_string().contains("summation partial sum"));
    assert!(error.to_string().contains("site=0"));
    let combined = (&values)
        .write_result_to(NewObject)
        .tensor_addition(&values)
        .unwrap();
    let error = combined.initialize(&context).err().unwrap();
    assert_eq!(error.kind(), ErrorKind::Overflow);
    assert!(error.to_string().contains("site=-1, component=\"y\""));
    let invalid = Tensor::from_initializer(
        [Axis::with_integer_indices("site", -5..=-3).unwrap()],
        input::native_values(vec![0_i16, 101, 0]),
    )
    .unwrap()
    .with_integer_bounds(IntegerBounds::inclusive(0..=100).unwrap())
    .unwrap();
    let error = invalid.initialize(&context).err().unwrap();
    assert_eq!(error.kind(), ErrorKind::Domain);
    assert!(error.to_string().contains("site=-4"));
    assert!(error.to_string().contains("101"));
    assert_eq!(context.resident_bytes(), 0);
}

#[cfg(feature = "cpu")]
#[test]
fn impossible_payload_capacity_returns_an_error_without_publishing_state() {
    use staged_math::{
        domain::Boolean,
        initialization,
        tensor::{Axis, Tensor},
    };
    let context = ExecutionContext::cpu().unwrap();
    let impossible = Tensor::<Boolean>::from_initializer(
        [Axis::with_length("site", usize::MAX).unwrap()],
        initialization::zeros(),
    )
    .unwrap();
    let error = impossible.initialize(&context).err().unwrap();
    assert_eq!(error.kind(), ErrorKind::Execution);
    assert!(error.to_string().contains("Resource"), "{error}");
    assert_eq!(context.resident_bytes(), 0);
}
