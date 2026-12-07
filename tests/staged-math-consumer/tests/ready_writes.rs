#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind,
    execution::{CpuResources, ExecutionContext},
    real,
    scalar::IntegerBounds,
    tensor::{Axis, Selection, Tensor},
};

#[test]
fn object_conversions_preserve_full_width_values_and_failed_consuming_ownership() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap()
    .with_representation::<u128>()
    .unwrap();
    source
        .with_initializer(vec![u128::MAX - 1, u128::MAX])
        .unwrap();
    let source = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut copy = source.try_clone().unwrap();
    copy.write_native_values(&[7_u128, 8]).unwrap();
    assert_eq!(
        source.observe().unwrap().native_values::<u128>().unwrap(),
        &[u128::MAX - 1, u128::MAX]
    );
    let failed = source.try_into_representation::<u64>().err().unwrap();
    assert_eq!(failed.error().kind(), ErrorKind::Overflow);
    let source = failed.into_source();
    assert_eq!(source.representation_name(), "u128");
    assert_eq!(
        source.try_clone_exact_as::<f64>().err().unwrap().kind(),
        ErrorKind::Inexact
    );
    let mut original = Tensor::declare([Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    original.with_initializer(vec![0.25_f64, -0.0]).unwrap();
    let original = original
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let converted = original.try_clone_exact_as::<f32>().unwrap();
    let values = converted.observe().unwrap();
    assert_eq!(
        values.native_values::<f32>().unwrap()[1].to_bits(),
        (-0_f32).to_bits()
    );
    assert_eq!(original.representation_name(), "f64");
    let mut scalar = staged_math::scalar::Scalar::declare().unwrap();
    scalar.with_initializer(real!(1.5)).unwrap();
    let scalar = scalar
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        scalar.try_clone_as::<i16>().err().unwrap().kind(),
        ErrorKind::Domain
    );
    assert_eq!(
        scalar
            .try_clone_exact_as::<f64>()
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        1.5
    );
}

#[test]
fn selected_writes_preserve_unselected_values_labels_and_independent_snapshots() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([
        Axis::with_integer_indices(-1..=0)
            .and_then(|declared_axis| declared_axis.with_name("site"))
            .unwrap(),
        Axis::with_labels(["x", "y", "z"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    ])
    .unwrap()
    .with_representation::<i16>()
    .unwrap();
    source.with_initializer(vec![1_i16, 2, 3, 4, 5, 6]).unwrap();
    let source = source
        .with_integer_bounds(IntegerBounds::inclusive(0..=9).unwrap())
        .unwrap();
    let plan = source.prepare(&context).unwrap();
    let mut first = plan.instantiate().unwrap();
    let second = plan.instantiate().unwrap();
    let before = first.observe().unwrap();
    assert_eq!(
        first.write_native_values(&[1_i8; 6]).unwrap_err().kind(),
        ErrorKind::Representation
    );
    assert_eq!(
        first.write_native_values(&[1_i16; 5]).unwrap_err().kind(),
        ErrorKind::Indices
    );
    assert_eq!(
        first
            .write_native_values(&[1_i16, 2, 3, 4, 5, 10])
            .unwrap_err()
            .kind(),
        ErrorKind::Domain
    );
    assert_eq!(
        first.observe().unwrap().native_values::<i16>().unwrap(),
        &[1, 2, 3, 4, 5, 6]
    );
    first
        .view_mut(Selection::new().fix_index("component", "y").unwrap())
        .unwrap()
        .write_native_values(&[7_i16, 8])
        .unwrap();
    assert_eq!(
        first.observe().unwrap().native_values::<i16>().unwrap(),
        &[1, 7, 3, 4, 8, 6]
    );
    let mut regions = first
        .split_views_mut([
            Selection::new().select_range("site", -1..=-1).unwrap(),
            Selection::new().select_range("site", 0..=0).unwrap(),
        ])
        .unwrap();
    regions[0].write_native_values(&[9_i16, 8, 7]).unwrap();
    regions[1].write_native_values(&[6_i16, 5, 4]).unwrap();
    drop(regions);
    assert_eq!(
        first.observe().unwrap().native_values::<i16>().unwrap(),
        &[9, 8, 7, 6, 5, 4]
    );
    assert_eq!(before.native_values::<i16>().unwrap(), &[1, 2, 3, 4, 5, 6]);
    assert_eq!(
        second.observe().unwrap().native_values::<i16>().unwrap(),
        before.native_values::<i16>().unwrap()
    );
    assert_eq!(first.axes(), source.axes());
    drop((first, second));
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn nonfinite_and_resource_failures_do_not_publish_partial_host_writes() {
    let context = ExecutionContext::builder()
        .cpu_resources(CpuResources::process().unwrap().with_memory_limit(16))
        .build()
        .unwrap();
    let mut source = Tensor::declare([Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    source.with_initializer(vec![1_f32, 1.]).unwrap();
    let mut state = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        state
            .write_native_values(&[2_f32, f32::NAN])
            .unwrap_err()
            .kind(),
        ErrorKind::NonFinite
    );
    assert_eq!(
        state.observe().unwrap().native_values::<f32>().unwrap(),
        &[1., 1.]
    );
    assert_eq!(context.resident_bytes(), 8);
    state.write_native_values(&[2_f32, 3.]).unwrap();
    assert_eq!(
        state.observe().unwrap().native_values::<f32>().unwrap(),
        &[2., 3.]
    );
    let other = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert!(state.write_native_values(&[4_f32, 5.]).is_err());
    assert_eq!(
        state.observe().unwrap().native_values::<f32>().unwrap(),
        &[2., 3.]
    );
    drop((state, other));
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn scalar_writes_retain_the_first_binding() {
    let context = ExecutionContext::cpu().unwrap();
    let mut scalar = staged_math::scalar::Scalar::declare().unwrap();
    scalar.with_initializer(real!(0.25)).unwrap();
    let mut scalar = scalar
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    scalar.write_native_value(0.5_f32).unwrap();
    assert_eq!(
        scalar.write_native_value(0.5_f64).unwrap_err().kind(),
        ErrorKind::Representation
    );
    assert_eq!(
        scalar.write_native_value(f32::INFINITY).unwrap_err().kind(),
        ErrorKind::NonFinite
    );
    assert_eq!(
        scalar.observe().unwrap().native_value::<f32>().unwrap(),
        0.5
    );
}

#[test]
fn ready_arithmetic_executes_destinations_without_rebinding_or_stale_bounds() {
    use staged_math::{MathematicalOperations, NewObject, ThisObject};
    let context = ExecutionContext::cpu().unwrap();
    let mut definition = Tensor::declare([Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    definition.with_initializer(vec![1f32, 2.]).unwrap();
    let mut left = definition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let right = definition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let independent = (&left)
        .tensor_addition(&left)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        independent
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[2., 4.]
    );
    (&mut left)
        .hadamard_product(&right)
        .write_result_to(ThisObject)
        .unwrap();
    assert_eq!(
        left.observe().unwrap().native_values::<f32>().unwrap(),
        &[1., 4.]
    );
    let mut destination = definition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&left)
        .tensor_subtraction(&right)
        .write_result_to(&mut destination)
        .unwrap();
    assert_eq!(
        destination
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[0., 2.]
    );
    left.write_native_values(&[f32::MAX, f32::MAX]).unwrap();
    assert_eq!(
        (&left)
            .hadamard_product(&right)
            .write_result_to(&mut destination)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Overflow
    );
    assert_eq!(
        destination
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[0., 2.]
    );
    let other_environment = ExecutionContext::cpu().unwrap();
    let foreign = definition
        .prepare(&other_environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert!(
        (&right)
            .tensor_addition(&foreign)
            .write_result_to(NewObject)
            .is_err()
    );
    let mut scalar = staged_math::scalar::Scalar::declare().unwrap();
    scalar.with_initializer(staged_math::real!(2.0)).unwrap();
    let mut scalar = scalar
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut factor = staged_math::scalar::Scalar::declare().unwrap();
    factor.with_initializer(staged_math::real!(3.0)).unwrap();
    let factor = factor
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&mut scalar)
        .scalar_multiplication(&factor)
        .write_result_to(ThisObject)
        .unwrap();
    assert_eq!(scalar.observe().unwrap().native_value::<f32>().unwrap(), 6.);
}

#[test]
fn consuming_operations_preserve_an_owner_on_failure_and_move_on_success() {
    use staged_math::{MathematicalOperations, NewObject, scalar::Scalar};
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap()
    .with_representation::<i8>()
    .unwrap();
    source.with_initializer(vec![i8::MAX, 1]).unwrap();
    let source = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut increments = Tensor::declare([Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap()
    .with_representation::<i8>()
    .unwrap();
    increments.with_initializer(vec![1i8, 2]).unwrap();
    let increments = increments
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let failure = source
        .tensor_addition(&increments)
        .write_result_to(NewObject)
        .err()
        .unwrap();
    assert_eq!(failure.error().kind(), ErrorKind::Overflow);
    let mut source = failure.into_source();
    assert_eq!(
        source.observe().unwrap().native_values::<i8>().unwrap(),
        &[i8::MAX, 1]
    );
    source.write_native_values(&[1i8, 2]).unwrap();
    let result = source
        .tensor_addition(&increments)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        result.observe().unwrap().native_values::<i8>().unwrap(),
        &[2, 4]
    );
    let mut scalar = Scalar::declare()
        .unwrap()
        .with_representation::<i8>()
        .unwrap();
    scalar.with_initializer(i8::MAX).unwrap();
    let scalar = scalar
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut one = Scalar::declare()
        .unwrap()
        .with_representation::<i8>()
        .unwrap();
    one.with_initializer(1_i8).unwrap();
    let one = one
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let failure = scalar
        .scalar_addition(&one)
        .write_result_to(NewObject)
        .err()
        .unwrap();
    assert_eq!(
        failure
            .into_source()
            .observe()
            .unwrap()
            .native_value::<i8>()
            .unwrap(),
        i8::MAX
    );
}

/// Reversed shared operands may be read concurrently without owner lock ordering.
#[test]
fn shared_ready_operands_allow_reversed_concurrent_reads() {
    use staged_math::{MathematicalOperations, NewObject};
    use std::sync::Barrier;
    let context = ExecutionContext::cpu().unwrap();
    let mut definition = Tensor::declare([Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    definition.with_initializer(vec![1_f32, 2.]).unwrap();
    let left = definition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let right = definition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let start = Barrier::new(2);
    std::thread::scope(|scope| {
        let first = scope.spawn(|| {
            start.wait();
            (&left)
                .tensor_addition(&right)
                .write_result_to(NewObject)
                .unwrap()
        });
        let second = scope.spawn(|| {
            start.wait();
            (&right)
                .tensor_addition(&left)
                .write_result_to(NewObject)
                .unwrap()
        });
        for result in [first.join().unwrap(), second.join().unwrap()] {
            assert_eq!(
                result.observe().unwrap().native_values::<f32>().unwrap(),
                &[2., 4.]
            );
        }
    });
    drop((left, right));
    assert_eq!(context.resident_bytes(), 0);
}
