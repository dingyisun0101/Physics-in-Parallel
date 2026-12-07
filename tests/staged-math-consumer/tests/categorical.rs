#![cfg(all(feature = "algorithms", feature = "cpu"))]
//! Histogram oracle counts mathematical category values without borrowing its implementation.
use staged_math::{
    MathematicalOperations, NewObject,
    execution::{ExecutionContext, ObjectCollection, UpdatePlan},
    initialization,
    scalar::IntegerBounds,
    tensor::{Axis, Tensor, Vector},
};
#[test]
fn label_and_count_widths_are_independent_and_default_counts_are_minimal() {
    let context = ExecutionContext::cpu().unwrap();
    let sites = Axis::with_length(6)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap();
    let categories = Axis::with_length(3)
        .and_then(|declared_axis| declared_axis.with_name("category"))
        .unwrap();
    macro_rules! labels {($($native:ty),*)=>{$({
        let mut field = Tensor::declare([sites.clone()]).unwrap().with_representation::<$native>().unwrap();
        field.with_initializer(vec![1 as $native,3 as $native,2 as $native,3 as $native,1 as $native,3 as $native]).unwrap();
        let counts=(&field).category_counts(categories.clone()).write_result_to(NewObject).unwrap();
        assert_eq!(counts.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap().representation_name(),"u8");
        let field=field.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();assert_eq!((&field).category_counts(categories.clone()).write_result_to(NewObject).unwrap().observe().unwrap().native_values::<u8>().unwrap(),[2,1,3]);
    })*};}
    labels!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
    let mut field = Tensor::declare([sites.clone()])
        .unwrap()
        .with_representation::<u128>()
        .unwrap();
    field.with_initializer(vec![1u128, 3, 2, 3, 1, 3]).unwrap();
    macro_rules! counts {($($native:ty),*)=>{$({
        let counts=(&field).category_counts(categories.clone()).write_result_to(NewObject).unwrap().with_representation::<$native>().unwrap().prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
        assert_eq!(counts.observe().unwrap().native_values::<$native>().unwrap(),[2 as $native,1 as $native,3 as $native]);
        let mut destination = Vector::declare(categories.clone()).unwrap();
        destination.with_initializer(initialization::zeros()).unwrap();
        let mut destination = destination.with_representation::<$native>().unwrap().prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
        (&field.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap()).category_counts(categories.clone()).write_result_to(&mut destination).unwrap();
        assert_eq!(destination.observe().unwrap().native_values::<$native>().unwrap(),[2 as $native,1 as $native,3 as $native]);
    })*};}
    counts!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
    let mut large = Tensor::declare([Axis::with_length(256)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap();
    large
        .with_initializer(initialization::constant(staged_math::integer!(1)))
        .unwrap();
    let large = large
        .with_integer_bounds(IntegerBounds::inclusive(1..=1).unwrap())
        .unwrap();
    assert_eq!(
        (&large)
            .category_counts(categories)
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .representation_name(),
        "u16"
    );
}
#[test]
fn signed_category_labels_progressions_empty_fields_and_failed_consumption_are_explicit() {
    let context = ExecutionContext::cpu().unwrap();
    let categories = Axis::with_index_progression(2, -2, 3)
        .and_then(|declared_axis| declared_axis.with_name("category"))
        .unwrap();
    let mut field = Tensor::declare([Axis::with_integer_indices(-2..=1)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap()
    .with_representation::<i16>()
    .unwrap();
    field.with_initializer(vec![-2i16, 2, 0, -2]).unwrap();
    let field = field
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let counts = (&field)
        .category_counts(categories.clone())
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        counts.observe().unwrap().native_values::<u8>().unwrap(),
        [1, 1, 2]
    );
    let mut destination = Vector::declare(categories.clone())
        .unwrap()
        .with_representation::<u8>()
        .unwrap();
    destination.with_initializer(vec![9u8; 3]).unwrap();
    let mut destination = destination
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut invalid = Tensor::declare([Axis::with_integer_indices(-4..=-4)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap()
    .with_representation::<i16>()
    .unwrap();
    invalid.with_initializer(vec![1i16]).unwrap();
    let invalid = invalid
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let error = (&invalid)
        .category_counts(categories.clone())
        .write_result_to(&mut destination)
        .unwrap_err();
    assert!(error.to_string().contains("Integer(-4)"));
    assert_eq!(
        destination
            .observe()
            .unwrap()
            .native_values::<u8>()
            .unwrap(),
        [9; 3]
    );
    let failure = invalid
        .category_counts(categories.clone())
        .write_result_to(NewObject)
        .err()
        .unwrap();
    let original = failure.into_source();
    assert_eq!(
        original.observe().unwrap().native_values::<i16>().unwrap(),
        [1]
    );
    let mut empty = Tensor::declare([Axis::with_length(0)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap();
    empty.with_initializer(initialization::zeros()).unwrap();
    let empty = empty
        .with_integer_bounds(IntegerBounds::inclusive(0..=0).unwrap())
        .unwrap();
    assert_eq!(
        (&empty)
            .category_counts(categories)
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<u8>()
            .unwrap(),
        [0, 0, 0]
    );
    assert!(
        (&empty)
            .category_counts(
                Axis::with_labels(["a"])
                    .and_then(|declared_axis| declared_axis.with_name("category"))
                    .unwrap()
            )
            .write_result_to(NewObject)
            .is_err()
    );
    let mut overflow = Tensor::declare([Axis::with_length(1)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap()
    .with_representation::<u128>()
    .unwrap();
    overflow.with_initializer(vec![u128::MAX]).unwrap();
    let overflow = overflow
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert!(
        (&overflow)
            .category_counts(
                Axis::with_length(1)
                    .and_then(|declared_axis| declared_axis.with_name("category"))
                    .unwrap()
            )
            .write_result_to(NewObject)
            .is_err()
    );
    assert_eq!(
        counts.component_axis().index_set(),
        &staged_math::domain::IndexSet::ArithmeticProgression {
            first: 2,
            step: -2,
            length: 3
        }
    );
}
#[test]
fn retained_histograms_replay_without_widening_or_converting_the_label_object() {
    let context = ExecutionContext::cpu().unwrap();
    let mut field = Tensor::declare([Axis::with_length(4)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap()
    .with_representation::<i16>()
    .unwrap();
    field.with_initializer(vec![1i16, 2, 2, 1]).unwrap();
    let categories = Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("category"))
        .unwrap();
    let mut counts = Vector::declare(categories.clone()).unwrap();
    counts.with_initializer(initialization::zeros()).unwrap();
    let mut counts = counts
        .with_integer_bounds(IntegerBounds::inclusive(0..=4).unwrap())
        .unwrap();
    let update = (&field)
        .category_counts(categories)
        .write_result_to(&mut counts)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&field)
        .include(&counts)
        .with_transition(UpdatePlan::ordered((update,)))
        .prepare(&context)
        .unwrap();
    let mut state = prepared.instantiate().unwrap();
    state.execute().unwrap();
    assert_eq!(
        state
            .observe(&counts)
            .unwrap()
            .native_values::<u8>()
            .unwrap(),
        [2, 2]
    );
    assert_eq!(
        state
            .observe(&field)
            .unwrap()
            .native_values::<i16>()
            .unwrap(),
        [1, 2, 2, 1]
    );
}
