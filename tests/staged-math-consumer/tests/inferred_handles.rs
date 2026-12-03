//! Public objects retain mathematical roles while launch sources determine domains.
#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind, NewObject, WriteResultTo,
    domain::Real,
    execution::ExecutionContext,
    initialization, input,
    scalar::{ComplexValue, Scalar},
    tensor::{Axis, Tensor, Vector},
};

#[test]
fn one_declaration_accepts_independent_integer_real_complex_and_boolean_runs() {
    let context = ExecutionContext::cpu().unwrap();
    let values: Vector = Vector::on_axis(Axis::with_length(2).unwrap())
        .declare()
        .unwrap();
    let integer = values
        .initialize_from(input::native_values(vec![3_i16, -4]), &context)
        .unwrap();
    let real = values
        .initialize_from(input::native_values(vec![3_f64, -4.]), &context)
        .unwrap();
    let complex = values
        .initialize_from(
            input::native_values(vec![
                ComplexValue::new(3_f32, 4.),
                ComplexValue::new(0., -1.),
            ]),
            &context,
        )
        .unwrap();
    let boolean = values
        .initialize_from(input::native_values(vec![true, false]), &context)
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
    let source: Scalar = Scalar::from_initializer(input::native_value(-16_777_217_i64)).unwrap();
    let mut target: Scalar = Scalar::from_initializer(input::native_value(0_f64)).unwrap();
    let update = (&source)
        .write_result_to(&mut target)
        .absolute_value()
        .unwrap();
    let mut run = update.initialize(&context).unwrap();
    run.execute().unwrap();
    assert_eq!(
        run.observe().unwrap().native_value::<f64>().unwrap(),
        16_777_217.
    );

    let source = source.initialize(&context).unwrap();
    let mut target = target.initialize(&context).unwrap();
    (&source)
        .write_result_to(&mut target)
        .absolute_value()
        .unwrap();
    assert_eq!(
        target.observe().unwrap().native_value::<f64>().unwrap(),
        16_777_217.
    );

    let mut squared = Scalar::from_initializer(input::native_value(0_f64)).unwrap();
    let source = Scalar::from_initializer(input::native_value(-16_777_217_i64)).unwrap();
    let update = (&source)
        .write_result_to(&mut squared)
        .squared_magnitude()
        .unwrap();
    let mut run = update.initialize(&context).unwrap();
    run.execute().unwrap();
    assert_eq!(
        run.observe().unwrap().native_value::<f64>().unwrap(),
        16_777_217_f64 * 16_777_217_f64
    );
}

#[test]
fn polymorphic_supplied_magnitudes_preserve_integer_domain_and_existing_width() {
    let context = ExecutionContext::cpu().unwrap();
    let source = Vector::on_axis(Axis::with_length(2).unwrap())
        .with_initializer(input::native_values(vec![-3_i16, 4]))
        .unwrap();
    let mut target = Vector::on_axis(Axis::with_length(2).unwrap())
        .with_initializer(initialization::zeros())
        .unwrap();
    let update = (&source)
        .write_result_to(&mut target)
        .squared_magnitude()
        .unwrap();
    let mut run = update.initialize(&context).unwrap();
    run.execute().unwrap();
    assert_eq!(
        run.observe().unwrap().native_values::<i16>().unwrap(),
        [9, 16]
    );
}

#[test]
fn complex_magnitude_requires_a_real_destination_and_preserves_component_width() {
    let context = ExecutionContext::cpu().unwrap();
    let source =
        Scalar::from_initializer(input::native_value(ComplexValue::new(3_f64, 4.))).unwrap();
    let mut target = Scalar::from_initializer(initialization::zeros()).unwrap();
    let update = (&source)
        .write_result_to(&mut target)
        .absolute_value()
        .unwrap();
    let mut run = update.initialize(&context).unwrap();
    run.execute().unwrap();
    assert_eq!(run.observe().unwrap().native_value::<f64>().unwrap(), 5.);

    let source = source.initialize(&context).unwrap();
    let mut too_narrow = Scalar::from_initializer(input::native_value(7_f32))
        .unwrap()
        .initialize(&context)
        .unwrap();
    assert_eq!(
        (&source)
            .write_result_to(&mut too_narrow)
            .absolute_value()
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
    let source = Tensor::on_axes([Axis::with_length(2).unwrap()])
        .with_initializer(input::native_values(vec![3_i16, 4]))
        .unwrap();
    let norm = (&source)
        .write_result_to(NewObject.codomain::<Real>())
        .euclidean_norm()
        .unwrap();
    assert_eq!(
        norm.initialize(&context)
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        5.
    );
    let ready = source.initialize(&context).unwrap();
    let mut destination = Scalar::from_initializer(input::native_value(0_f64))
        .unwrap()
        .initialize(&context)
        .unwrap();
    (&ready)
        .write_result_to(&mut destination)
        .euclidean_norm()
        .unwrap();
    assert_eq!(
        destination
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        5.
    );

    let boolean = Tensor::on_axes([Axis::with_length(0).unwrap()])
        .with_initializer(input::native_values(Vec::<bool>::new()))
        .unwrap();
    let invalid = (&boolean)
        .write_result_to(NewObject.codomain::<Real>())
        .squared_magnitude()
        .unwrap();
    assert_eq!(
        invalid.prepare(&context).err().unwrap().kind(),
        ErrorKind::Domain
    );
    let ready = boolean.initialize(&context).unwrap();
    assert_eq!(
        (&ready)
            .write_result_to(NewObject.codomain::<Real>())
            .euclidean_norm()
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Domain
    );
}
