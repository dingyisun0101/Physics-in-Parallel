#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject, ThisObject,
    execution::{ExecutionContext, ObjectCollection, UpdatePlan},
    initialization,
    scalar::IntegerBounds,
    tensor::{Axis, Index, IndexSet, Selection, Tensor},
};

#[test]
fn reversed_progressions_compose_with_permutations_and_preserve_mathematical_labels() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([
        Axis::with_integer_indices(-2..=2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(4)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    ])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    source
        .with_initializer((0..20).map(|entry| entry as f32).collect::<Vec<_>>())
        .unwrap();
    let selected = source
        .view(
            Selection::new()
                .select_progression("row", 2, -2, 3)
                .unwrap()
                .select_progression("column", 2, 2, 2)
                .unwrap(),
        )
        .unwrap();
    let prepared = selected.prepare(&context).unwrap();
    let ready = prepared.instantiate().unwrap();
    assert_eq!(
        ready.observe().unwrap().native_values::<f32>().unwrap(),
        &[17., 19., 9., 11., 1., 3.]
    );
    assert_eq!(
        selected.axes()[0].index_set(),
        &IndexSet::ArithmeticProgression {
            first: 2,
            step: -2,
            length: 3
        }
    );
    let nested = selected
        .permuted_view(["column", "row"])
        .unwrap()
        .view(Selection::new().select_range("row", -2..=0).unwrap())
        .unwrap();
    assert_eq!(
        nested
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[9., 1., 11., 3.]
    );
    let sum = (&nested).summation().write_result_to(NewObject).unwrap();
    assert_eq!(
        sum.prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        24.
    );
    let mut independent = ready.try_clone().unwrap();
    independent.write_native_values(&[0_f32; 6]).unwrap();
    assert_eq!(
        ready.observe().unwrap().native_values::<f32>().unwrap(),
        &[17., 19., 9., 11., 1., 3.]
    );
    let empty = source
        .view(
            Selection::new()
                .select_progression("row", 100, -7, 0)
                .unwrap(),
        )
        .unwrap();
    assert!(
        empty
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap()
            .is_empty()
    );
    // A fresh dense result may reuse immutable geometry but must own its values.
    let full = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut negated = (&full).negation().write_result_to(NewObject).unwrap();
    assert_eq!(negated.axes(), full.axes());
    assert_eq!(
        negated.observe().unwrap().native_values::<f32>().unwrap(),
        &(0..20).map(|entry| -(entry as f32)).collect::<Vec<_>>()
    );
    negated.write_native_values(&[99_f32; 20]).unwrap();
    assert_eq!(
        full.observe().unwrap().native_values::<f32>().unwrap(),
        &(0..20).map(|entry| entry as f32).collect::<Vec<_>>()
    );
}

#[test]
fn interleaved_mutable_selections_are_exactly_disjoint_and_writes_follow_declared_order() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([Axis::with_length(8)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap();
    source.with_initializer(initialization::zeros()).unwrap();
    let mut ready = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let odd = Selection::new()
        .select_progression("site", 1, 2, 4)
        .unwrap();
    let even = Selection::new()
        .select_progression("site", 2, 2, 4)
        .unwrap();
    let reversed = Selection::new()
        .select_progression("site", 7, -2, 4)
        .unwrap();
    {
        let mut selections = ready.split_views_mut([odd.clone(), even.clone()]).unwrap();
        selections[0]
            .write_native_values(&[10_f32, 20., 30., 40.])
            .unwrap();
        selections[1]
            .write_native_values(&[1_f32, 2., 3., 4.])
            .unwrap();
    }
    assert_eq!(
        ready.observe().unwrap().native_values::<f32>().unwrap(),
        &[10., 1., 20., 2., 30., 3., 40., 4.]
    );
    assert_eq!(
        ready
            .view(reversed.clone())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[40., 30., 20., 10.]
    );
    assert_eq!(
        ready
            .split_views_mut([odd, reversed.clone()])
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Aliasing
    );
    ready
        .view_mut(reversed)
        .unwrap()
        .write_native_values(&[4_f32, 3., 2., 1.])
        .unwrap();
    assert_eq!(
        ready.observe().unwrap().native_values::<f32>().unwrap(),
        &[1., 1., 2., 2., 3., 3., 4., 4.]
    );
}

#[test]
fn retained_progressions_enforce_actual_membership_and_permanent_alias_bounds() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([Axis::with_length(8)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap();
    source.with_initializer(initialization::zeros()).unwrap();
    let source = source
        .with_integer_bounds(IntegerBounds::inclusive(0..=9).unwrap())
        .unwrap();
    let odd = source
        .view(
            Selection::new()
                .select_progression("site", 1, 2, 4)
                .unwrap(),
        )
        .unwrap()
        .with_integer_bounds(IntegerBounds::inclusive(0..=1).unwrap())
        .unwrap();
    let mut even = source
        .view(
            Selection::new()
                .select_progression("site", 8, -2, 4)
                .unwrap(),
        )
        .unwrap();
    let mut increment = Tensor::declare(even.axes().to_vec()).unwrap();
    increment
        .with_initializer(initialization::constant(staged_math::integer!(2)))
        .unwrap();
    let update = (&mut even)
        .tensor_addition(&increment)
        .write_result_to(ThisObject)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&source)
        .include(&odd)
        .include(&even)
        .with_transition(UpdatePlan::ordered((update,)))
        .prepare(&context)
        .unwrap();
    let mut state = prepared.instantiate().unwrap();
    for _ in 0..3 {
        state.execute().unwrap();
    }
    assert_eq!(
        state
            .observe(&source)
            .unwrap()
            .native_values::<u8>()
            .unwrap(),
        &[0, 6, 0, 6, 0, 6, 0, 6]
    );
    assert_eq!(
        state.observe(&odd).unwrap().native_values::<u8>().unwrap(),
        &[0; 4]
    );
    let update = (&mut even)
        .tensor_addition(&increment)
        .write_result_to(ThisObject)
        .unwrap();
    assert_eq!(
        ObjectCollection::new()
            .include(&odd)
            .with_transition(UpdatePlan::ordered((update,)))
            .prepare(&context)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Aliasing
    );
}

#[test]
fn progression_validation_and_full_width_labels_never_use_floating_metadata() {
    assert!(
        Axis::with_index_progression(0, 0, 1)
            .and_then(|declared_axis| declared_axis.with_name("site"))
            .is_err()
    );
    assert!(
        Axis::with_index_progression(i128::MAX, 1, 2)
            .and_then(|declared_axis| declared_axis.with_name("site"))
            .is_err()
    );
    assert!(
        Selection::new()
            .select_progression("site", 1, 0, 3)
            .is_err()
    );
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([Axis::with_index_progression(i128::MIN, i128::MAX, 3)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap()
    .with_representation::<i128>()
    .unwrap();
    source
        .with_initializer(initialization::generated_native(|indices| {
            let Index::Integer(site) = indices[0] else {
                unreachable!()
            };
            Ok(site)
        }))
        .unwrap();
    let last = source
        .view(Selection::new().fix_index("site", i128::MAX - 1).unwrap())
        .unwrap();
    assert_eq!(
        last.prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<i128>()
            .unwrap(),
        &[i128::MAX - 1]
    );
    let mut gaps = Tensor::declare([Axis::with_index_progression(1, 2, 4)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap()
    .with_representation::<i128>()
    .unwrap();
    gaps.with_initializer(initialization::zeros()).unwrap();
    assert!(
        gaps.view(
            Selection::new()
                .select_progression("site", 1, 3, 3)
                .unwrap()
        )
        .is_err()
    );
    assert!(
        gaps.view(
            Selection::new()
                .select_progression("site", 1, 2, 5)
                .unwrap()
        )
        .is_err()
    );
    assert!(
        gaps.view(Selection::new().fix_index("site", 2).unwrap())
            .is_err()
    );
    let mut exceptional = Tensor::declare([Axis::with_length(4)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    exceptional
        .with_initializer(vec![0_f32, f32::MAX, 0., f32::MAX])
        .unwrap();
    let selected = exceptional
        .view(
            Selection::new()
                .select_progression("site", 4, -2, 2)
                .unwrap(),
        )
        .unwrap();
    let invalid = (&selected)
        .tensor_addition(&selected)
        .write_result_to(NewObject)
        .unwrap();
    let error = invalid
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::Overflow);
    assert!(error.to_string().contains("site=4"), "{error}");
}

#[cfg(feature = "serde")]
#[test]
fn progression_encoding_preserves_direction_full_width_steps_and_current_values() {
    use staged_math::input::EncodedObject;
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([Axis::with_index_progression(i128::MIN, i128::MAX, 3)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap()
    .with_representation::<i16>()
    .unwrap();
    source.with_initializer(vec![1_i16, 2, 3]).unwrap();
    let source = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let encoded = source.encoded_object().unwrap();
    let text = serde_json::to_string(&encoded).unwrap();
    assert!(text.contains(&format!("\"{}\"", i128::MAX)));
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    let restored: EncodedObject = serde_json::from_value(value).unwrap();
    assert_eq!(restored.axes(), source.axes());
    assert_eq!(
        (|| -> staged_math::Result<staged_math::tensor::Tensor> {
            let source = &restored;
            let mut declaration = staged_math::tensor::Tensor::declare(source.axes().to_vec())?
                .with_representation::<i16>()?;
            declaration.with_initializer(source.clone())?;
            Ok(declaration)
        })()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap()
        .observe()
        .unwrap()
        .native_values::<i16>()
        .unwrap(),
        &[1, 2, 3]
    );
    let malformed = text.replace(&format!("\"step\":\"{}\"", i128::MAX), "\"step\":\"0\"");
    assert!(serde_json::from_str::<EncodedObject>(&malformed).is_err());
}
