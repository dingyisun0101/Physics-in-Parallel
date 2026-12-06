#![cfg(feature = "scalar-cpu")]
use staged_math::{
    ErrorKind, NewObject, WriteResultTo,
    domain::{Complex, Real},
    execution::{ExecutionContext, ObjectCollection},
    input,
    scalar::{ComplexValue, IntegerBounds, Scalar},
};

#[test]
fn integer_field_results_remain_unbound_until_joint_preparation() {
    let context = ExecutionContext::cpu().unwrap();
    let mut numerator = staged_math::scalar::Scalar::declare().unwrap();
    numerator
        .with_initializer(staged_math::integer!(3))
        .unwrap();
    let numerator = numerator
        .with_integer_bounds(IntegerBounds::inclusive(0..=10).unwrap())
        .unwrap();
    let mut denominator = staged_math::scalar::Scalar::declare().unwrap();
    denominator
        .with_initializer(staged_math::integer!(2))
        .unwrap();
    let denominator = denominator
        .with_integer_bounds(IntegerBounds::inclusive(1..=10).unwrap())
        .unwrap();
    let quotient = (&numerator)
        .write_result_to(NewObject.codomain::<Real>())
        .scalar_division(&denominator)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&numerator)
        .include(&quotient)
        .prepare(&context)
        .unwrap();
    assert_eq!(prepared.representation_of(&numerator).unwrap(), "u8");
    assert_eq!(prepared.representation_of(&quotient).unwrap(), "f32");
    assert_eq!(
        prepared
            .instantiate()
            .unwrap()
            .observe(&quotient)
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        1.5
    );
    let wide = quotient.with_representation::<f64>().unwrap();
    assert_eq!(
        wide.instantiate(&context)
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        1.5
    );

    let mut negative = staged_math::scalar::Scalar::declare().unwrap();
    negative
        .with_initializer(staged_math::integer!(-4))
        .unwrap();
    let negative = negative
        .with_integer_bounds(IntegerBounds::inclusive(-10..=0).unwrap())
        .unwrap();
    let root = (&negative)
        .write_result_to(NewObject.codomain::<Complex>())
        .square_root()
        .unwrap();
    let wide = root.with_representation::<ComplexValue<f64>>().unwrap();
    assert_eq!(
        wide.instantiate(&context)
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<ComplexValue<f64>>()
            .unwrap(),
        ComplexValue::new(0.0, 2.0)
    );
    assert_eq!(
        (&negative)
            .write_result_to(NewObject.codomain::<Real>())
            .square_root()
            .unwrap()
            .instantiate(&context)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Domain
    );
}

#[test]
fn field_component_width_propagates_through_explicit_embeddings_without_rebinding_sources() {
    let context = ExecutionContext::cpu().unwrap();
    let mut integer = Scalar::declare().unwrap();
    integer
        .with_initializer(input::native_values(vec![3_i16]))
        .unwrap();
    let mut real = Scalar::declare().unwrap();
    real.with_initializer(input::native_values(vec![0.25_f64]))
        .unwrap();
    let sum = (&integer)
        .write_result_to(NewObject.codomain::<Real>())
        .scalar_addition(&real)
        .unwrap();
    assert_eq!(
        sum.instantiate(&context)
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        3.25
    );
    let complex = (&real)
        .write_result_to(NewObject.codomain::<Complex>())
        .domain_embedding()
        .unwrap();
    let sum = (&integer)
        .write_result_to(NewObject.codomain::<Complex>())
        .scalar_addition(&complex)
        .unwrap();
    assert_eq!(
        sum.instantiate(&context)
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<ComplexValue<f64>>()
            .unwrap(),
        ComplexValue::new(3.25, 0.0)
    );
    assert!(
        complex
            .with_representation::<ComplexValue<f32>>()
            .unwrap()
            .prepare(&context)
            .is_err()
    );

    let mut real_state = real.instantiate(&context).unwrap();
    let integer_state = integer.instantiate(&context).unwrap();
    let sum = (&integer_state)
        .write_result_to(NewObject.codomain::<Real>())
        .scalar_addition(&real_state)
        .unwrap();
    assert_eq!(sum.observe().unwrap().native_value::<f64>().unwrap(), 3.25);
    real_state.write_native_value(7.5_f64).unwrap();
    assert_eq!(sum.observe().unwrap().native_value::<f64>().unwrap(), 3.25);
    assert_eq!(integer_state.representation_name(), "i16");
    let mut narrow = Scalar::declare().unwrap();
    narrow
        .with_initializer(input::native_values(vec![1_f32]))
        .unwrap();
    let narrow = narrow.instantiate(&context).unwrap();
    assert_eq!(
        (&real_state)
            .write_result_to(NewObject.codomain::<Complex>())
            .scalar_addition(&narrow)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Representation
    );
    let failure = integer_state
        .write_result_to(NewObject.codomain::<Real>())
        .scalar_division(
            &Scalar::declare()
                .and_then(|mut declaration| {
                    declaration.with_initializer(input::native_values(vec![0_f64]))?;
                    Ok(declaration)
                })
                .unwrap()
                .instantiate(&context)
                .unwrap(),
        )
        .err()
        .unwrap();
    assert_eq!(failure.error().kind(), ErrorKind::Domain);
    assert_eq!(
        failure
            .into_source()
            .observe()
            .unwrap()
            .native_value::<i16>()
            .unwrap(),
        3
    );
}

#[cfg(feature = "tensor")]
#[test]
fn tensor_embeddings_preserve_labels_and_integer_widths_while_binding_field_results_once() {
    use staged_math::tensor::{Axis, Tensor};
    let context = ExecutionContext::cpu().unwrap();
    let axes = [Axis::with_integer_indices(-1..=0)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()];
    let mut left = Tensor::declare(axes.clone()).unwrap();
    left.with_initializer(input::native_values(vec![3_i128, 5]))
        .unwrap();
    let mut right = Tensor::declare(axes.clone()).unwrap();
    right
        .with_initializer(input::native_values(vec![2_u8, 2]))
        .unwrap();
    let quotient = (&left)
        .write_result_to(NewObject.codomain::<Real>())
        .entrywise_division(&right)
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    assert_eq!(quotient.axes(), &axes);
    assert_eq!(
        quotient
            .instantiate(&context)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[1.5, 2.5]
    );
    let left = left.instantiate(&context).unwrap();
    let right = right.instantiate(&context).unwrap();
    let quotient = left
        .write_result_to(NewObject.codomain::<Real>())
        .entrywise_division(&right)
        .unwrap();
    assert_eq!(
        quotient.observe().unwrap().native_values::<f32>().unwrap(),
        &[1.5, 2.5]
    );
}

#[cfg(feature = "tensor")]
#[test]
fn explicit_integer_metrics_and_ranked_embeddings_share_the_field_algorithms() {
    use staged_math::tensor::{Axis, Matrix, Tensor, Vector};
    let context = ExecutionContext::cpu().unwrap();
    let mut vector = Vector::declare(
        Axis::with_labels(["x", "y"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap();
    vector
        .with_initializer(input::native_values(vec![3_i16, 4]))
        .unwrap();
    let complex = (&vector)
        .write_result_to(NewObject.codomain::<Complex>())
        .domain_embedding()
        .unwrap()
        .with_representation::<ComplexValue<f64>>()
        .unwrap();
    assert_eq!(
        complex
            .instantiate(&context)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<ComplexValue<f64>>()
            .unwrap(),
        &[ComplexValue::new(3.0, 0.0), ComplexValue::new(4.0, 0.0)]
    );
    let norm = vector
        .as_tensor()
        .write_result_to(NewObject.codomain::<Real>())
        .euclidean_norm()
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    assert_eq!(
        norm.instantiate(&context)
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        5.0
    );
    let ready = vector.instantiate(&context).unwrap();
    assert_eq!(
        ready
            .as_tensor()
            .write_result_to(NewObject.codomain::<Real>())
            .euclidean_norm()
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        5.0
    );

    let mut matrix = Matrix::declare(
        Axis::with_length(1)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    )
    .unwrap();
    matrix
        .with_initializer(input::native_values(vec![9_u8, 16]))
        .unwrap();
    let root = matrix
        .write_result_to(NewObject.codomain::<Real>())
        .square_root()
        .unwrap();
    let ready = root.instantiate(&context).unwrap();
    assert_eq!(
        ready.observe().unwrap().native_values::<f32>().unwrap(),
        &[3.0, 4.0]
    );
    let complex = ready
        .write_result_to(NewObject.codomain::<Complex>())
        .domain_embedding()
        .unwrap();
    assert_eq!(
        complex
            .observe()
            .unwrap()
            .native_values::<ComplexValue<f32>>()
            .unwrap(),
        &[ComplexValue::new(3.0, 0.0), ComplexValue::new(4.0, 0.0)]
    );

    let mut widest = Tensor::declare([Axis::with_length(1)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap();
    widest
        .with_initializer(input::native_values(vec![u128::MAX]))
        .unwrap();
    let norm = (&widest)
        .write_result_to(NewObject.codomain::<Real>())
        .euclidean_norm()
        .unwrap();
    assert_eq!(
        norm.clone().instantiate(&context).err().unwrap().kind(),
        ErrorKind::Overflow
    );
    assert_eq!(
        norm.with_representation::<f64>()
            .unwrap()
            .instantiate(&context)
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        u128::MAX as f64
    );

    let mut complex = Scalar::declare().unwrap();
    complex
        .with_initializer(input::native_values(vec![ComplexValue::new(3_f64, 4.0)]))
        .unwrap();
    let complex = complex.instantiate(&context).unwrap();
    assert_eq!(
        complex
            .write_result_to(NewObject.codomain::<Real>())
            .squared_magnitude()
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        25.0
    );
}
