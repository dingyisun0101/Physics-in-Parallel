#![cfg(feature = "scalar-cpu")]
use staged_math::{
    MathematicalOperations, NewObject,
    execution::ExecutionContext,
    initialization, integer, real,
    scalar::{IntegerBounds, Scalar},
};

#[test]
fn deferred_scalars_bind_once_and_initialize_independently_without_tensors() {
    let context = ExecutionContext::cpu().unwrap();
    let mut initial = staged_math::scalar::Scalar::declare().unwrap();
    initial.with_initializer(real!(0.1)).unwrap();
    let mut increment = staged_math::scalar::Scalar::declare().unwrap();
    increment.with_initializer(real!(0.25)).unwrap();
    assert!(real!(0.1).literal_descriptor().is_some());
    let combined = (&initial)
        .scalar_addition(&increment)
        .write_result_to(NewObject)
        .unwrap();
    assert!(combined.literal_descriptor().is_none());
    let prepared = combined.prepare(&context).unwrap();
    assert_eq!(context.resident_bytes(), 0);
    assert!(
        prepared
            .binding_report()
            .objects
            .iter()
            .all(|object| object.representation == "f32" && object.axes.is_empty())
    );
    let first = prepared.instantiate().unwrap();
    let second = prepared.instantiate().unwrap();
    assert_eq!(context.resident_bytes(), 8);
    assert_eq!(
        first.observe().unwrap().native_value::<f32>().unwrap(),
        0.35_f32
    );
    assert!(second.observe().unwrap().native_value::<f64>().is_err());
    assert_eq!(second.observe().unwrap().byte_len(), 4);
    drop((first, second));
    assert_eq!(context.resident_bytes(), 0);
    let double = combined
        .with_representation::<f64>()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(double.representation_name(), "f64");
    assert_eq!(
        double.observe().unwrap().native_value::<f64>().unwrap(),
        0.1_f64 + 0.25_f64
    );
}

#[test]
fn scalar_integer_bounds_and_typed_inputs_use_the_same_rules_as_containers() {
    let context = ExecutionContext::cpu().unwrap();
    let mut count = staged_math::scalar::Scalar::declare().unwrap();
    count.with_initializer(integer!(100)).unwrap();
    let count = count
        .with_integer_bounds(IntegerBounds::inclusive(0..=200).unwrap())
        .unwrap();
    let total = (&count)
        .scalar_addition(&count)
        .write_result_to(NewObject)
        .unwrap();
    let state = total
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(state.representation_name(), "u16");
    assert_eq!(state.observe().unwrap().native_value::<u16>().unwrap(), 200);
    let mut existing = Scalar::declare()
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    existing.with_initializer(-0_f64).unwrap();
    assert!(existing.clone().with_representation::<f32>().is_err());
    assert_eq!(
        existing
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap()
            .to_bits(),
        (-0_f64).to_bits()
    );
    let mut invalid = Scalar::declare().unwrap();
    invalid
        .with_initializer(initialization::constant(integer!(20)))
        .unwrap();
    let invalid = invalid
        .with_integer_bounds(IntegerBounds::inclusive(0..=10).unwrap())
        .unwrap()
        .prepare(&context)
        .unwrap();
    let before = context.resident_bytes();
    for _ in 0..2 {
        assert!(invalid.instantiate().is_err());
        assert_eq!(context.resident_bytes(), before);
    }
}

/// Custom scalar initialization and function application stay independent of tensors.
#[test]
fn custom_scalar_callbacks_and_retained_steps_do_not_require_the_tensor_feature() {
    use staged_math::{
        ThisObject,
        execution::{ObjectCollection, UpdatePlan},
    };
    let context = ExecutionContext::cpu().unwrap();
    let mut scalar = Scalar::declare()
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    scalar
        .with_initializer(initialization::generated_native(|indices| {
            assert!(indices.is_empty());
            Ok(2_f32)
        }))
        .unwrap();
    let update = (&mut scalar)
        .function_application::<f32, _>(|value| {
            staged_math::scalar::ScalarArithmetic::multiplication(value, value)
        })
        .write_result_to(ThisObject)
        .unwrap();
    let mut state = ObjectCollection::new()
        .include(&scalar)
        .with_transition(UpdatePlan::ordered((update,)))
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    state.execute().unwrap();
    state.execute().unwrap();
    assert_eq!(
        state
            .observe(&scalar)
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        16.
    );
}
