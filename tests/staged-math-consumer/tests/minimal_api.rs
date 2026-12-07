//! One attachment boundary and one representation selection boundary across source forms.
#![cfg(feature = "scalar-cpu")]
use staged_math::{ErrorKind, execution::ExecutionContext, initialization, real, scalar::Scalar};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[test]
fn source_format_validates_but_never_selects_representation() {
    let context = ExecutionContext::cpu().unwrap();
    let mut temperature = Scalar::declare().unwrap();
    temperature.with_initializer(-0_f64).unwrap();
    let failure = temperature.materialize(&context).unwrap_err();
    assert_eq!(failure.kind(), ErrorKind::Representation);
    assert!(temperature.observe().is_err());
    assert_eq!(context.resident_bytes(), 0);
    let mut temperature = temperature.with_representation::<f64>().unwrap();
    temperature.materialize(&context).unwrap();
    assert_eq!(
        temperature
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap()
            .to_bits(),
        (-0_f64).to_bits()
    );
}

#[test]
fn callback_abi_never_selects_representation_or_runs_during_preparation() {
    let context = ExecutionContext::cpu().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&calls);
    let mut temperature = Scalar::declare().unwrap();
    temperature
        .with_initializer(initialization::generated_native(move |_| {
            observed.fetch_add(1, Ordering::SeqCst);
            Ok(1_f64)
        }))
        .unwrap();
    assert_eq!(
        temperature.prepare(&context).err().unwrap().kind(),
        ErrorKind::Representation
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    let mut temperature = temperature.with_representation::<f64>().unwrap();
    temperature.materialize(&context).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        temperature
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        1.0
    );
}

#[test]
fn mathematical_recipe_can_be_reused_with_independent_precision_choices() {
    let context = ExecutionContext::cpu().unwrap();
    let recipe = real!(0.1);
    let mut first = Scalar::declare().unwrap();
    let mut second = Scalar::declare()
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    first.with_initializer(&recipe).unwrap();
    second.with_initializer(recipe).unwrap();
    first.materialize(&context).unwrap();
    second.materialize(&context).unwrap();
    assert_eq!(
        first
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap()
            .to_bits(),
        0.1_f32.to_bits()
    );
    assert_eq!(
        second
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap()
            .to_bits(),
        0.1_f64.to_bits()
    );
}

#[cfg(feature = "sparse")]
#[test]
fn indexed_source_uses_the_same_attachment_and_precision_selection() {
    use staged_math::{domain::Axis, tensor::Vector};
    let context = ExecutionContext::cpu().unwrap();
    let mut counts = Vector::declare(Axis::with_labels(["west", "east"]).unwrap()).unwrap();
    counts
        .with_initializer(vec![(vec!["east".into()], 7_i16)])
        .unwrap();
    assert_eq!(
        counts.prepare(&context).err().unwrap().kind(),
        ErrorKind::Representation
    );
    let mut counts = counts.with_representation::<i16>().unwrap();
    counts.materialize(&context).unwrap();
    assert_eq!(
        counts.observe().unwrap().native_values::<i16>().unwrap(),
        &[0, 7]
    );
}

/// Removing the native owner does not remove its checked numerical capabilities.
#[test]
fn scalar_kernel_capabilities_compose_with_canonical_objects() {
    use staged_math::{
        MathematicalOperations, NewObject,
        scalar::{BooleanLogic, IntegerArithmetic, RealRounding},
    };
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! rounding {
        ($representation:ty) => {{
            let mut source = Scalar::declare()
                .unwrap()
                .with_representation::<$representation>()
                .unwrap();
            source.with_initializer(2.5 as $representation).unwrap();
            let rounded = (&source)
                .function_application(<$representation as RealRounding>::nearest_integer)
                .write_result_to(NewObject)
                .unwrap()
                .prepare(&context)
                .unwrap()
                .instantiate()
                .unwrap();
            assert_eq!(
                rounded
                    .observe()
                    .unwrap()
                    .native_value::<$representation>()
                    .unwrap(),
                2 as $representation
            );
        }};
    }
    rounding!(f32);
    rounding!(f64);
    let mut numerator = Scalar::declare()
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    numerator.with_initializer(-3_i16).unwrap();
    let mut denominator = Scalar::declare()
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    denominator.with_initializer(2_i16).unwrap();
    let quotient = (&numerator)
        .binary_function_application(&denominator, <i16 as IntegerArithmetic>::floor_division)
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .unwrap()
        .instantiate()
        .unwrap();
    assert_eq!(
        quotient.observe().unwrap().native_value::<i16>().unwrap(),
        -2
    );
    let mut flag = Scalar::declare().unwrap();
    flag.with_initializer(true).unwrap();
    let complement = (&flag)
        .function_application(<bool as BooleanLogic>::negation)
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .unwrap()
        .instantiate()
        .unwrap();
    assert!(
        !complement
            .observe()
            .unwrap()
            .native_value::<bool>()
            .unwrap()
    );
}
