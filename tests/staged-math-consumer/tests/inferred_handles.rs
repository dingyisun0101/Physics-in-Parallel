//! Public objects retain mathematical roles while launch sources determine domains.
#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject,
    domain::Real,
    execution::ExecutionContext,
    initialization,
    scalar::{ComplexValue, Scalar},
    tensor::{Axis, Tensor, Vector},
};

#[test]
fn one_declaration_accepts_independent_integer_real_complex_and_boolean_runs() {
    let context = ExecutionContext::cpu().unwrap();
    let values: Vector = Vector::declare(Axis::with_length(2).unwrap()).unwrap();
    let integer = values
        .clone()
        .with_representation::<i16>()
        .unwrap()
        .prepare_from(vec![3_i16, -4], &context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let real = values
        .clone()
        .with_representation::<f64>()
        .unwrap()
        .prepare_from(vec![3_f64, -4.], &context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let complex = values
        .prepare_from(
            vec![ComplexValue::new(3_f32, 4.), ComplexValue::new(0., -1.)],
            &context,
        )
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let boolean = values
        .prepare_from(vec![true, false], &context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        integer.observe().unwrap().native_values::<i16>().unwrap(),
        [3, -4]
    );
    assert_eq!(
        real.observe().unwrap().native_values::<f64>().unwrap(),
        [3., -4.]
    );
    assert_eq!(
        complex
            .observe()
            .unwrap()
            .native_values::<ComplexValue<f32>>()
            .unwrap()[0],
        ComplexValue::new(3., 4.)
    );
    assert_eq!(
        boolean.observe().unwrap().native_values::<bool>().unwrap(),
        [true, false]
    );
    assert!(values.prepare(&context).is_err());
}

#[test]
fn supplied_magnitude_uses_real_destination_precision_in_deferred_and_ready_forms() {
    let context = ExecutionContext::cpu().unwrap();
    // This value distinguishes a direct f64 inclusion from an accidental f32 intermediate.
    let source: Scalar = Scalar::declare()
        .and_then(|declaration| {
            let mut declaration = declaration.with_representation::<i64>()?;
            declaration.with_initializer(-16_777_217_i64)?;
            Ok(declaration)
        })
        .unwrap();
    let mut target: Scalar = Scalar::declare()
        .and_then(|declaration| {
            let mut declaration = declaration.with_representation::<f64>()?;
            declaration.with_initializer(0_f64)?;
            Ok(declaration)
        })
        .unwrap();
    let update = (&source)
        .absolute_value()
        .write_result_to(&mut target)
        .unwrap();
    let mut run = update
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    run.execute().unwrap();
    assert_eq!(
        run.observe().unwrap().native_value::<f64>().unwrap(),
        16_777_217.
    );

    let source = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut target = target
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&source)
        .absolute_value()
        .write_result_to(&mut target)
        .unwrap();
    assert_eq!(
        target.observe().unwrap().native_value::<f64>().unwrap(),
        16_777_217.
    );

    let mut squared = Scalar::declare()
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    squared.with_initializer(0_f64).unwrap();
    let mut source = Scalar::declare()
        .unwrap()
        .with_representation::<i64>()
        .unwrap();
    source.with_initializer(-16_777_217_i64).unwrap();
    let update = (&source)
        .squared_magnitude()
        .write_result_to(&mut squared)
        .unwrap();
    let mut run = update
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    run.execute().unwrap();
    assert_eq!(
        run.observe().unwrap().native_value::<f64>().unwrap(),
        16_777_217_f64 * 16_777_217_f64
    );
}

#[test]
fn polymorphic_supplied_magnitudes_preserve_integer_domain_and_existing_width() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Vector::declare(Axis::with_length(2).unwrap())
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    source.with_initializer(vec![-3_i16, 4]).unwrap();
    let mut target = Vector::declare(Axis::with_length(2).unwrap()).unwrap();
    target.with_initializer(initialization::zeros()).unwrap();
    let update = (&source)
        .squared_magnitude()
        .write_result_to(&mut target)
        .unwrap();
    let mut run = update
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    run.execute().unwrap();
    assert_eq!(
        run.observe().unwrap().native_values::<i16>().unwrap(),
        [9, 16]
    );
}

#[test]
fn complex_magnitude_requires_a_real_destination_and_preserves_component_width() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Scalar::declare()
        .unwrap()
        .with_representation::<staged_math::scalar::ComplexValue<f64>>()
        .unwrap();
    source
        .with_initializer(ComplexValue::new(3_f64, 4.))
        .unwrap();
    let mut target = Scalar::declare().unwrap();
    target.with_initializer(initialization::zeros()).unwrap();
    let update = (&source)
        .absolute_value()
        .write_result_to(&mut target)
        .unwrap();
    let mut run = update
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    run.execute().unwrap();
    assert_eq!(run.observe().unwrap().native_value::<f64>().unwrap(), 5.);

    let source = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut too_narrow = Scalar::declare()
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    too_narrow.with_initializer(7_f32).unwrap();
    let mut too_narrow = too_narrow
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&source)
            .absolute_value()
            .write_result_to(&mut too_narrow)
            .unwrap_err()
            .kind(),
        ErrorKind::Representation
    );
    assert_eq!(
        too_narrow.observe().unwrap().native_value::<f32>().unwrap(),
        7.
    );
}

#[test]
fn integer_real_metrics_share_kernels_and_reject_boolean_even_when_empty() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([Axis::with_length(2).unwrap()])
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    source.with_initializer(vec![3_i16, 4]).unwrap();
    let norm = (&source)
        .euclidean_norm()
        .write_result_to(NewObject.codomain::<Real>())
        .unwrap();
    assert_eq!(
        norm.prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        5.
    );
    let ready = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut destination = Scalar::declare()
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    destination.with_initializer(0_f64).unwrap();
    let mut destination = destination
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&ready)
        .euclidean_norm()
        .write_result_to(&mut destination)
        .unwrap();
    assert_eq!(
        destination
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        5.
    );

    let mut boolean = Tensor::declare([Axis::with_length(0).unwrap()])
        .unwrap()
        .with_representation::<bool>()
        .unwrap();
    boolean.with_initializer(Vec::<bool>::new()).unwrap();
    let invalid = (&boolean)
        .squared_magnitude()
        .write_result_to(NewObject.codomain::<Real>())
        .unwrap();
    assert_eq!(
        invalid.prepare(&context).err().unwrap().kind(),
        ErrorKind::Domain
    );
    let ready = boolean
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&ready)
            .euclidean_norm()
            .write_result_to(NewObject.codomain::<Real>())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Domain
    );
}
