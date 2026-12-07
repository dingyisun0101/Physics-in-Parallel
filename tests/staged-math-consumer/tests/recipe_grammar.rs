//! Declaration, literal recipes and scalar operands share one deferred execution contract.
#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject, Result, ThisObject,
    domain::Real,
    execution::{ExecutionContext, ObjectCollection, UpdatePlan},
    initialization::{self, Initializer},
    integer, real,
    scalar::Scalar,
    tensor::{Axis, Storage, Vector},
};

#[test]
fn literal_macros_and_runtime_decimals_are_reusable_recipes() {
    let recipe: Initializer = real!(-0.0);
    assert_eq!(recipe.literal_descriptor().unwrap().token(), "-0.0");
    let context = ExecutionContext::cpu().unwrap();
    let mut first = Scalar::declare().unwrap();
    assert!(first.prepare(&context).is_err());
    let attachment: Result<()> = first.with_initializer(&recipe);
    attachment.unwrap();
    let mut second = Scalar::declare().unwrap();
    second.with_initializer(recipe).unwrap();
    let mut first = first
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let second = second
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    first.write_native_value(1_f32).unwrap();
    assert_eq!(
        second
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap()
            .to_bits(),
        (-0_f32).to_bits()
    );
    let mut tiny = Scalar::declare().unwrap();
    tiny.with_initializer(Initializer::from_real_decimal("1e-100").unwrap())
        .unwrap();
    assert_eq!(
        tiny.prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .representation_name(),
        "f64"
    );
    let integer_recipe: Initializer = integer!(17);
    assert_eq!(integer_recipe.literal_descriptor().unwrap().token(), "17");
}

#[test]
fn shared_literal_recipes_do_not_couple_independent_object_precisions() {
    let context = ExecutionContext::cpu().unwrap();
    let recipe = real!(0.1);
    let mut single = Scalar::declare()
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    single.with_initializer(&recipe).unwrap();
    let mut double = Scalar::declare()
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    double.with_initializer(&recipe).unwrap();
    let single_sum = (&single)
        .scalar_addition(&recipe)
        .write_result_to(NewObject)
        .unwrap();
    let double_sum = (&double)
        .scalar_addition(recipe)
        .write_result_to(NewObject)
        .unwrap();
    let state = ObjectCollection::new()
        .include(&single_sum)
        .include(&double_sum)
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        state
            .observe(&single_sum)
            .unwrap()
            .native_value::<f32>()
            .unwrap()
            .to_bits(),
        (0.1_f32 + 0.1_f32).to_bits()
    );
    assert_eq!(
        state
            .observe(&double_sum)
            .unwrap()
            .native_value::<f64>()
            .unwrap()
            .to_bits(),
        (0.1_f64 + 0.1_f64).to_bits()
    );

    let fill = initialization::constant(real!(0.25));
    let progression = initialization::arithmetic_progression()
        .first_term(real!(0.1))
        .common_difference(real!(0.1));
    let mut single_fill = Vector::declare(Axis::with_length(2).unwrap())
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    single_fill.with_initializer(&fill).unwrap();
    let mut double_fill = Vector::declare(Axis::with_length(2).unwrap())
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    double_fill.with_initializer(fill).unwrap();
    let mut single_sequence = Vector::declare(Axis::with_length(2).unwrap())
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    single_sequence
        .with_initializer(progression.clone())
        .unwrap();
    let mut double_sequence = Vector::declare(Axis::with_length(2).unwrap())
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    double_sequence.with_initializer(progression).unwrap();
    let state = ObjectCollection::new()
        .include(&single_fill)
        .include(&double_fill)
        .include(&single_sequence)
        .include(&double_sequence)
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        state
            .observe(&single_fill)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[0.25; 2]
    );
    assert_eq!(
        state
            .observe(&double_fill)
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[0.25; 2]
    );
    assert_eq!(
        state
            .observe(&single_sequence)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[0.1_f32, 0.1_f32 + 0.1_f32]
    );
    assert_eq!(
        state
            .observe(&double_sequence)
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[0.1_f64, 0.1_f64 + 0.1_f64]
    );
}

#[test]
fn array_fills_are_explicit_and_invalid_sources_leave_declarations_unbound() {
    let context = ExecutionContext::cpu().unwrap();
    for storage in [
        Storage::Dense,
        #[cfg(feature = "sparse")]
        Storage::Sparse,
    ] {
        let mut velocity = Vector::declare(Axis::with_labels(["x", "y"]).unwrap())
            .unwrap()
            .with_storage(storage)
            .unwrap();
        assert_eq!(
            velocity.with_initializer(real!(3)).unwrap_err().kind(),
            ErrorKind::Indices
        );
        velocity
            .with_initializer(initialization::constant(real!(3)))
            .unwrap();
        assert_eq!(
            velocity
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap()
                .observe()
                .unwrap()
                .native_values::<f32>()
                .unwrap(),
            &[3., 3.]
        );
    }
}

#[test]
fn inline_literals_work_for_borrowed_mutating_supplied_and_consuming_operations() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Scalar::declare().unwrap();
    let doubled = (&source)
        .scalar_multiplication(real!(2))
        .write_result_to(NewObject)
        .unwrap();
    source.with_initializer(real!(3)).unwrap();
    assert_eq!(
        doubled
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        6.
    );
    let mut destination = Scalar::declare().unwrap();
    destination.with_initializer(real!(0)).unwrap();
    let assign = (&source)
        .scalar_addition(real!(4))
        .write_result_to(&mut destination)
        .unwrap();
    let mut state = assign
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    state.execute().unwrap();
    assert_eq!(state.observe().unwrap().native_value::<f32>().unwrap(), 7.);
    let increment = (&mut source)
        .scalar_addition(&real!(1))
        .write_result_to(ThisObject)
        .unwrap();
    let mut running = UpdatePlan::ordered((increment,))
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    running.execute().unwrap();
    assert_eq!(
        running
            .observe(&source)
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        4.
    );
    let consumed = source
        .scalar_subtraction(real!(1))
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        consumed
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        2.
    );
}

#[test]
fn literal_operands_keep_domain_inclusion_explicit_and_native_widths_exact() {
    let context = ExecutionContext::cpu().unwrap();
    let mut numerator = Scalar::declare().unwrap();
    numerator.with_initializer(integer!(7)).unwrap();
    let numerator = numerator
        .with_integer_bounds(staged_math::scalar::IntegerBounds::inclusive(0_u8..=7).unwrap())
        .unwrap();
    let incremented = (&numerator)
        .scalar_addition(integer!(1))
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        incremented
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<u8>()
            .unwrap(),
        8
    );
    let quotient = (&numerator)
        .scalar_division(real!(2))
        .write_result_to(NewObject.codomain::<Real>())
        .unwrap();
    assert_eq!(
        quotient
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        3.5
    );
    let mut wide = Scalar::declare()
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    wide.with_initializer(-0_f64).unwrap();
    let product = (&wide)
        .scalar_multiplication(real!(1))
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        product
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
    assert!(
        (&wide)
            .scalar_addition(1_f32)
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&context)
            .is_err()
    );
}

#[test]
fn invalid_scalar_recipes_error_at_operation_or_composition_attachment() {
    let mut source = Scalar::declare().unwrap();
    source.with_initializer(real!(1)).unwrap();
    assert_eq!(
        (&source)
            .scalar_addition(vec![1_f32, 2.])
            .write_result_to(NewObject)
            .unwrap_err()
            .kind(),
        ErrorKind::Indices
    );
    let mut destination = Vector::declare(Axis::with_length(2).unwrap()).unwrap();
    let progression = initialization::arithmetic_progression()
        .first_term(vec![1_f32, 2.])
        .common_difference(real!(1));
    assert_eq!(
        destination
            .with_initializer(progression)
            .unwrap_err()
            .kind(),
        ErrorKind::Indices
    );
    assert_eq!(
        destination
            .with_initializer(initialization::constant(vec![1_f32, 2.]))
            .unwrap_err()
            .kind(),
        ErrorKind::Indices
    );
    destination
        .with_initializer(initialization::ones())
        .unwrap();
}
