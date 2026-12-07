#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind, MathematicalOperations, ThisObject,
    execution::{ExecutionContext, ObjectCollection, StateCheckpoint, UpdatePlan},
    initialization, input,
    scalar::Scalar,
    tensor::{Axis, Selection, Storage, Tensor},
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[test]
fn restoration_skips_initializers_preserves_aliases_and_continues_the_transition_counter() {
    let context = ExecutionContext::cpu().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&calls);
    let mut values = Tensor::declare([Axis::with_integer_indices(-1..=1)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    values
        .with_initializer(initialization::generated_native(move |_| {
            count.fetch_add(1, Ordering::SeqCst);
            Ok(1_f32)
        }))
        .unwrap();
    let selected = values
        .view(Selection::new().fix_index("site", 0).unwrap())
        .unwrap();
    let mut increment = Tensor::declare(values.axes().to_vec()).unwrap();
    increment.with_initializer(initialization::ones()).unwrap();
    let update = (&mut values)
        .tensor_addition(&increment)
        .write_result_to(ThisObject)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&selected)
        .include(&values)
        .with_transition(UpdatePlan::ordered((update,)))
        .prepare(&context)
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    let mut original = prepared.instantiate().unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    let resident = context.resident_bytes();
    let mut bytes = Vec::new();
    for value in [1_f32, f32::NAN, 3.] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let invalid = input::EncodedObject::from_parts(
        input::ENCODED_OBJECT_SCHEMA_VERSION,
        input::SourceRepresentation::F32,
        values.axes().to_vec(),
        None,
        bytes,
    )
    .unwrap();
    let invalid = StateCheckpoint::from_parts(1, "counter-model:v1", 2, vec![invalid]).unwrap();
    assert!(
        prepared
            .instantiate_from_checkpoint(&invalid, "counter-model:v1")
            .is_err()
    );
    assert_eq!(context.resident_bytes(), resident);
    original.execute().unwrap();
    original.execute().unwrap();
    let saved = original.checkpoint("counter-model:v1").unwrap();
    assert_eq!(saved.owner_objects().len(), 1);
    assert_eq!(saved.completed_steps(), 2);
    let mut restored = prepared
        .instantiate_from_checkpoint(&saved, "counter-model:v1")
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    assert_eq!(restored.completed_steps(), 2);
    assert_eq!(
        restored
            .observe(&selected)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[3.]
    );
    restored.execute().unwrap();
    assert_eq!(restored.completed_steps(), 3);
    assert_eq!(
        restored
            .observe(&values)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[4., 4., 4.]
    );
    assert_eq!(
        restored
            .observe(&selected)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[4.]
    );
    assert_eq!(
        original
            .observe(&values)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[3., 3., 3.]
    );
    assert!(
        prepared
            .instantiate_from_checkpoint(&saved, "changed-model:v2")
            .is_err()
    );
    let malformed = StateCheckpoint::from_parts(
        1,
        "counter-model:v1",
        2,
        vec![
            input::EncodedObject::from_parts(
                input::ENCODED_OBJECT_SCHEMA_VERSION,
                input::SourceRepresentation::F64,
                values.axes().to_vec(),
                None,
                vec![0_u8; 24],
            )
            .unwrap(),
        ],
    )
    .unwrap();
    assert_eq!(
        prepared
            .instantiate_from_checkpoint(&malformed, "counter-model:v1")
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Representation
    );
    assert_eq!(calls.load(Ordering::SeqCst), 3);
}

#[test]
fn an_included_alias_restores_its_hidden_owner_without_exposing_new_roots() {
    let context = ExecutionContext::cpu().unwrap();
    let mut owner = Tensor::declare([Axis::with_integer_indices(-1..=1)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap()
    .with_representation::<i16>()
    .unwrap();
    owner.with_initializer(vec![2_i16, 4, 6]).unwrap();
    let mut selected = owner
        .view(Selection::new().fix_index("site", 0).unwrap())
        .unwrap();
    let mut increment = Tensor::declare([])
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    increment.with_initializer(vec![1_i16]).unwrap();
    let update = (&mut selected)
        .tensor_addition(&increment)
        .write_result_to(ThisObject)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&selected)
        .with_transition(UpdatePlan::ordered((update,)))
        .prepare(&context)
        .unwrap();
    let mut state = prepared.instantiate().unwrap();
    state.execute().unwrap();
    let saved = state.checkpoint("alias-only:v1").unwrap();
    assert_eq!(saved.owner_objects().len(), 1);
    assert_eq!(saved.owner_objects()[0].axes(), owner.axes());
    let mut restored = prepared
        .instantiate_from_checkpoint(&saved, "alias-only:v1")
        .unwrap();
    assert_eq!(
        restored
            .observe(&selected)
            .unwrap()
            .native_values::<i16>()
            .unwrap(),
        &[5]
    );
    assert!(restored.observe(&owner).is_err());
    restored.execute().unwrap();
    assert_eq!(
        restored
            .observe(&selected)
            .unwrap()
            .native_values::<i16>()
            .unwrap(),
        &[6]
    );
    assert_eq!(
        state
            .observe(&selected)
            .unwrap()
            .native_values::<i16>()
            .unwrap(),
        &[5]
    );
}

#[test]
fn compact_and_native_pointer_width_owners_restore_exactly_without_rebinding() {
    let context = ExecutionContext::cpu().unwrap();
    let axes = [
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    ];
    let mut matrix = Tensor::declare(axes.clone())
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    matrix
        .with_initializer(initialization::canonical_entries(
            Storage::Symmetric,
            vec![1_f64, -0., 3.],
        ))
        .unwrap();
    let mut integer = Scalar::declare()
        .unwrap()
        .with_representation::<isize>()
        .unwrap();
    integer.with_initializer(4_isize).unwrap();
    let mut one = Scalar::declare()
        .unwrap()
        .with_representation::<isize>()
        .unwrap();
    one.with_initializer(1_isize).unwrap();
    let integer_update = (&mut integer)
        .scalar_addition(&one)
        .write_result_to(ThisObject)
        .unwrap();
    let mut zeros = Tensor::declare(axes).unwrap();
    zeros.with_initializer(initialization::zeros()).unwrap();
    let matrix_update = (&mut matrix)
        .tensor_addition(&zeros)
        .write_result_to(ThisObject)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&matrix)
        .include(&integer)
        .with_transition(UpdatePlan::simultaneous((integer_update, matrix_update)))
        .prepare(&context)
        .unwrap();
    let mut state = prepared.instantiate().unwrap();
    let checkpoint = state.checkpoint("mixed:v1").unwrap();
    let mut restored = prepared
        .instantiate_from_checkpoint(&checkpoint, "mixed:v1")
        .unwrap();
    assert_eq!(restored.representation_of(&integer).unwrap(), "isize");
    assert_eq!(
        restored
            .observe(&matrix)
            .unwrap()
            .native_values::<f64>()
            .unwrap()[1]
            .to_bits(),
        (-0_f64).to_bits()
    );
    restored.execute().unwrap();
    state.execute().unwrap();
    assert_eq!(
        restored
            .observe(&integer)
            .unwrap()
            .native_value::<isize>()
            .unwrap(),
        5
    );
    assert_eq!(
        restored
            .observe(&matrix)
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        state
            .observe(&matrix)
            .unwrap()
            .native_values::<f64>()
            .unwrap()
    );
}

#[test]
fn poisoned_states_and_transition_counter_overflow_cannot_produce_false_checkpoints() {
    let context = ExecutionContext::cpu().unwrap();
    let mut value = Scalar::declare()
        .unwrap()
        .with_representation::<i8>()
        .unwrap();
    value.with_initializer(i8::MAX).unwrap();
    let mut one = Scalar::declare()
        .unwrap()
        .with_representation::<i8>()
        .unwrap();
    one.with_initializer(1_i8).unwrap();
    let update = (&mut value)
        .scalar_addition(&one)
        .write_result_to(ThisObject)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&value)
        .with_transition(UpdatePlan::ordered((update,)))
        .prepare(&context)
        .unwrap();
    let mut state = prepared.instantiate().unwrap();
    let saved = state.checkpoint("overflow:v1").unwrap();
    assert!(state.execute().is_err());
    assert!(state.checkpoint("overflow:v1").is_err());
    let mut restored = prepared
        .instantiate_from_checkpoint(&saved, "overflow:v1")
        .unwrap();
    assert!(!restored.is_failed());
    assert!(restored.execute().is_err());
    let saved =
        StateCheckpoint::from_parts(1, "overflow:v1", u64::MAX, saved.owner_objects().to_vec())
            .unwrap();
    let mut restored = prepared
        .instantiate_from_checkpoint(&saved, "overflow:v1")
        .unwrap();
    assert!(restored.execute().is_err());
    assert_eq!(restored.completed_steps(), u64::MAX);
    assert_eq!(
        restored
            .observe(&value)
            .unwrap()
            .native_value::<i8>()
            .unwrap(),
        i8::MAX
    );
}

#[cfg(feature = "serde")]
#[test]
fn serialized_checkpoint_headers_validate_before_numerical_restoration() {
    let context = ExecutionContext::cpu().unwrap();
    let mut value = Scalar::declare()
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    value.with_initializer(1_f32).unwrap();
    let mut increment = Scalar::declare()
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    increment.with_initializer(2_f32).unwrap();
    let update = (&mut value)
        .scalar_addition(&increment)
        .write_result_to(ThisObject)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&value)
        .with_transition(UpdatePlan::ordered((update,)))
        .prepare(&context)
        .unwrap();
    let mut state = prepared.instantiate().unwrap();
    state.execute().unwrap();
    let checkpoint = state.checkpoint("serialized:v1").unwrap();
    let wire = serde_json::to_value(&checkpoint).unwrap();
    let decoded: StateCheckpoint = serde_json::from_value(wire.clone()).unwrap();
    drop(state);
    assert_eq!(context.resident_bytes(), 0);
    let restored = prepared
        .instantiate_from_checkpoint(&decoded, "serialized:v1")
        .unwrap();
    assert_eq!(
        restored
            .observe(&value)
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        3.
    );
    for (field, replacement) in [
        ("schema_version", serde_json::json!(2)),
        ("program_revision", serde_json::json!("")),
        ("owner_objects", serde_json::json!([])),
    ] {
        let mut invalid = wire.clone();
        invalid[field] = replacement;
        assert!(serde_json::from_value::<StateCheckpoint>(invalid).is_err());
    }
}
