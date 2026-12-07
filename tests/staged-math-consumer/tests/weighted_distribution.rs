#![cfg(all(feature = "algorithms", feature = "cpu"))]
//! Mathematical item identities, independent cache ownership and exact fixed-capacity updates.
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject, ThisObject,
    algorithm::{
        random::{IndexedRng, ResolvedRng, RngMethod},
        sampling::{NativeWeightedIndex, SamplingCoordinates, WeightedDistribution},
    },
    execution::{ExecutionContext, ObjectCollection},
    initialization,
    scalar::{IntegerBounds, Scalar},
    tensor::{Axis, Index, Vector},
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
fn random() -> IndexedRng {
    IndexedRng::new(ResolvedRng::new(731, RngMethod::IndexedSplitMix64)).unwrap()
}
fn coordinates(item: u64) -> SamplingCoordinates {
    SamplingCoordinates {
        iteration: 0,
        stream: 17,
        item,
        component: 0,
    }
}
fn items() -> Axis {
    Axis::with_labels(["west", "east", "north"]).unwrap()
}
fn scalar<C: staged_math::scalar::Representation>(
    value: C,
    context: &ExecutionContext,
) -> staged_math::scalar::ScalarState {
    let mut scalar = Scalar::declare()
        .unwrap()
        .with_representation::<C>()
        .unwrap();
    scalar.with_initializer(value).unwrap();
    scalar.prepare(context).unwrap().instantiate().unwrap()
}

#[test]
fn shared_deferred_draws_capture_one_cache_and_preserve_mathematical_labels() {
    let context = ExecutionContext::cpu().unwrap();
    let fills = Arc::new(AtomicUsize::new(0));
    let calls = Arc::clone(&fills);
    let mut distribution = WeightedDistribution::declare(items())
        .unwrap()
        .with_representation::<u8>()
        .unwrap();
    distribution
        .with_initializer(initialization::generated_native::<u8, _>(move |indices| {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(if indices[0] == Index::from("west") {
                2
            } else {
                1
            })
        }))
        .unwrap();
    let first = (&distribution)
        .weighted_sampling(&random(), coordinates(0))
        .write_result_to(NewObject)
        .unwrap();
    let second = (&distribution.clone())
        .weighted_sampling_excluding(&random(), coordinates(1), "west")
        .write_result_to(NewObject)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&first)
        .include(&second)
        .prepare(&context)
        .unwrap();
    let sample_binding = first.prepare(&context).unwrap();
    let report = sample_binding.binding_report();
    assert_eq!(report.objects[report.outputs[0]].representation, "u8");
    assert_eq!(fills.load(Ordering::SeqCst), 0);
    assert_eq!(prepared.binding_report().objects.len(), 4);
    assert_eq!(context.resident_bytes(), 0);
    let run = prepared.instantiate().unwrap();
    assert_eq!(fills.load(Ordering::SeqCst), 3);
    let native = NativeWeightedIndex::new(&[2_u8, 1, 1]).unwrap();
    assert_eq!(
        run.observe(&first).unwrap(),
        Index::from(
            ["west", "east", "north"][native.weighted_sampling(&random(), coordinates(0)).unwrap()]
        )
    );
    assert_ne!(run.observe(&second).unwrap(), Index::from("west"));
    let independent = prepared.instantiate().unwrap();
    assert_eq!(fills.load(Ordering::SeqCst), 6);
    assert_eq!(
        run.observe(&first).unwrap(),
        independent.observe(&first).unwrap()
    );
    drop((run, independent));
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn ready_draws_preserve_every_integer_weight_width_with_independent_minimal_summaries() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {($($native:ty),*)=>{$({
        let mut weights = Vector::declare(items()).unwrap().with_representation::<$native>().unwrap();
        weights.with_initializer(vec![2 as $native,1,1]).unwrap();
        let weights = weights
            .with_integer_bounds(IntegerBounds::inclusive(0_u8..=4).unwrap()).unwrap();
        let definition={ let weights = &weights; let mut distribution = staged_math::algorithm::sampling::WeightedDistribution::declare(weights.component_axis().clone()).unwrap(); distribution.with_initializer(weights).unwrap(); distribution };
        let prepared=definition.prepare(&context).unwrap();
        assert_eq!(context.resident_bytes(),0);
        let state=prepared.instantiate().unwrap();
        let summary=state.observe().unwrap();
        assert_eq!(summary.weight_representation,std::any::type_name::<$native>());
        assert_eq!(summary.summary_representation,"u8");
        assert_eq!(summary.total_weight,4);
        let reference=NativeWeightedIndex::new(&[2 as $native,1,1]).unwrap();
        for item in 0..32 {
            let expected=reference.weighted_sampling(&random(),coordinates(item)).unwrap();
            assert_eq!((&state).weighted_sampling(&random(),coordinates(item)).write_result_to(NewObject).unwrap(),Index::from(["west","east","north"][expected]));
        }
        drop(state);assert_eq!(context.resident_bytes(),0);
    })*};}
    check!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
}

#[test]
fn weight_updates_keep_independent_runs_exact_cache_and_source_binding() {
    let context = ExecutionContext::cpu().unwrap();
    let mut weights = Vector::declare(items())
        .unwrap()
        .with_representation::<u8>()
        .unwrap();
    weights.with_initializer(vec![2_u8, 1, 1]).unwrap();
    let distribution = {
        let weights = &weights;
        let mut distribution = staged_math::algorithm::sampling::WeightedDistribution::declare(
            weights.component_axis().clone(),
        )
        .unwrap();
        distribution.with_initializer(weights).unwrap();
        distribution
    };
    let prepared = distribution.prepare(&context).unwrap();
    let mut state = prepared.instantiate().unwrap();
    let independent = prepared.instantiate().unwrap();
    let one = scalar(1_u8, &context);
    let three = scalar(3_u8, &context);
    (&mut state)
        .weight_transfer("west", "north", &one)
        .write_result_to(ThisObject)
        .unwrap();
    (&mut state)
        .weight_replacement("east", &three)
        .write_result_to(ThisObject)
        .unwrap();
    let reference = NativeWeightedIndex::new(&[1_u8, 3, 2]).unwrap();
    let original = NativeWeightedIndex::new(&[2_u8, 1, 1]).unwrap();
    for item in 0..64 {
        assert_eq!(
            (&state)
                .weighted_sampling(&random(), coordinates(item))
                .write_result_to(NewObject)
                .unwrap(),
            Index::from(
                ["west", "east", "north"][reference
                    .weighted_sampling(&random(), coordinates(item))
                    .unwrap()]
            )
        );
        assert_eq!(
            (&independent)
                .weighted_sampling(&random(), coordinates(item))
                .write_result_to(NewObject)
                .unwrap(),
            Index::from(
                ["west", "east", "north"][original
                    .weighted_sampling(&random(), coordinates(item))
                    .unwrap()]
            )
        );
    }
    assert_eq!(state.observe().unwrap().total_weight, 6);
    assert_eq!(independent.observe().unwrap().total_weight, 4);
    let source = weights
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        source.observe().unwrap().native_values::<u8>().unwrap(),
        &[2, 1, 1]
    );
    assert_eq!(state.observe().unwrap().weight_representation, "u8");
}

#[test]
fn summary_capacity_does_not_narrow_or_rebind_weights_and_checks_total_requirements() {
    let context = ExecutionContext::cpu().unwrap();
    let mut weights = Vector::declare(Axis::with_integer_indices(-1..=0).unwrap())
        .unwrap()
        .with_representation::<u8>()
        .unwrap();
    weights.with_initializer(vec![200_u8, 200]).unwrap();
    let mut state =
        (|| -> staged_math::Result<staged_math::algorithm::sampling::WeightedDistribution> {
            let weights = &weights;
            let mut result = staged_math::algorithm::sampling::WeightedDistribution::declare(
                weights.component_axis().clone(),
            )?;
            result.with_initializer(weights)?;
            Ok(result)
        })()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let summary = state.observe().unwrap();
    assert_eq!(
        (
            summary.weight_representation,
            summary.summary_representation,
            summary.total_weight
        ),
        ("u8", "u16", 400)
    );
    let all = scalar(200_u8, &context);
    let before = state.observe().unwrap();
    assert_eq!(
        (&mut state)
            .weight_transfer(-1, 0, &all)
            .write_result_to(ThisObject)
            .unwrap_err()
            .kind(),
        ErrorKind::Overflow
    );
    assert_eq!(state.observe().unwrap(), before);
    let mut restricted =
        (|| -> staged_math::Result<staged_math::algorithm::sampling::WeightedDistribution> {
            let weights = &weights;
            let mut result = staged_math::algorithm::sampling::WeightedDistribution::declare(
                weights.component_axis().clone(),
            )?;
            result.with_initializer(weights)?;
            Ok(result)
        })()
        .unwrap()
        .with_total_bounds(IntegerBounds::inclusive(1_u16..=400).unwrap())
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let larger = scalar(255_u8, &context);
    assert_eq!(
        (&mut restricted)
            .weight_replacement(-1, &larger)
            .write_result_to(ThisObject)
            .unwrap_err()
            .kind(),
        ErrorKind::Domain
    );
    assert_eq!(restricted.observe().unwrap().total_weight, 400);
}

#[test]
fn checked_updates_exclusion_and_consuming_failure_preserve_complete_owner() {
    let context = ExecutionContext::cpu().unwrap();
    let mut weights = Vector::declare(items())
        .unwrap()
        .with_representation::<i8>()
        .unwrap();
    weights.with_initializer(vec![4_i8, 0, 0]).unwrap();
    let state =
        (|| -> staged_math::Result<staged_math::algorithm::sampling::WeightedDistribution> {
            let weights = &weights;
            let mut result = staged_math::algorithm::sampling::WeightedDistribution::declare(
                weights.component_axis().clone(),
            )?;
            result.with_initializer(weights)?;
            Ok(result)
        })()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let before = state.observe().unwrap();
    let too_much = scalar(5_i8, &context);
    let error = state
        .weight_transfer("west", "east", &too_much)
        .write_result_to(NewObject)
        .err()
        .unwrap();
    assert_eq!(error.error().kind(), ErrorKind::Domain);
    let mut state = error.into_source();
    assert_eq!(state.observe().unwrap(), before);
    let zero = scalar(0_i8, &context);
    let negative = scalar(-1_i8, &context);
    assert_eq!(
        (&mut state)
            .weight_replacement("west", &zero)
            .write_result_to(ThisObject)
            .unwrap_err()
            .kind(),
        ErrorKind::Domain
    );
    assert_eq!(
        (&mut state)
            .weight_replacement("west", &negative)
            .write_result_to(ThisObject)
            .unwrap_err()
            .kind(),
        ErrorKind::Domain
    );
    let wrong_width = scalar(1_i16, &context);
    assert_eq!(
        (&mut state)
            .weight_transfer("west", "east", &wrong_width)
            .write_result_to(ThisObject)
            .unwrap_err()
            .kind(),
        ErrorKind::Representation
    );
    assert_eq!(
        (&state)
            .weighted_sampling_excluding(&random(), coordinates(0), "west")
            .write_result_to(NewObject)
            .unwrap_err()
            .kind(),
        ErrorKind::Domain
    );
    assert_eq!(
        (&state)
            .weighted_sampling_excluding(&random(), coordinates(0), "missing")
            .write_result_to(NewObject)
            .unwrap_err()
            .kind(),
        ErrorKind::Indices
    );
    assert_eq!(
        (&mut state)
            .weight_replacement("missing", &zero)
            .write_result_to(ThisObject)
            .unwrap_err()
            .kind(),
        ErrorKind::Indices
    );
    assert_eq!(state.observe().unwrap(), before);
    let one = scalar(1_i8, &context);
    let copy = (&state)
        .weight_transfer("west", "east", &one)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        (&state)
            .weighted_sampling_excluding(&random(), coordinates(0), "west")
            .write_result_to(NewObject)
            .unwrap_err()
            .kind(),
        ErrorKind::Domain
    );
    assert_eq!(
        (&copy)
            .weighted_sampling_excluding(&random(), coordinates(0), "west")
            .write_result_to(NewObject)
            .unwrap(),
        Index::from("east")
    );
}

#[test]
fn wide_integer_mass_requires_a_fixed_total_proof_and_reaches_u128_max() {
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_integer_indices(-2..=-1).unwrap();
    let mut weights = Vector::declare(axis)
        .unwrap()
        .with_representation::<u128>()
        .unwrap();
    weights
        .with_initializer(vec![1_u128 << 127, (1_u128 << 127) - 1])
        .unwrap();
    let distribution = {
        let weights = &weights;
        let mut distribution = staged_math::algorithm::sampling::WeightedDistribution::declare(
            weights.component_axis().clone(),
        )
        .unwrap();
        distribution.with_initializer(weights).unwrap();
        distribution
    };
    assert_eq!(
        distribution.prepare(&context).err().unwrap().kind(),
        ErrorKind::Overflow
    );
    let state = distribution
        .with_total_bounds(IntegerBounds::inclusive(0_u128..=u128::MAX).unwrap())
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(state.observe().unwrap().total_weight, u128::MAX);
    let reference = NativeWeightedIndex::new(&[1_u128 << 127, (1_u128 << 127) - 1]).unwrap();
    for item in 0..32 {
        assert_eq!(
            (&state)
                .weighted_sampling(&random(), coordinates(item))
                .write_result_to(NewObject)
                .unwrap(),
            Index::from(
                -2 + reference
                    .weighted_sampling(&random(), coordinates(item))
                    .unwrap() as i32
            )
        );
    }
}

#[test]
fn domain_and_positive_mass_failures_release_partial_initialization() {
    let context = ExecutionContext::cpu().unwrap();
    for values in [vec![0_i8, 0], vec![1_i8, -1]] {
        let mut weights = Vector::declare(Axis::with_length(2).unwrap())
            .unwrap()
            .with_representation::<i8>()
            .unwrap();
        weights.with_initializer(values).unwrap();
        assert_eq!(
            (|| -> staged_math::Result<staged_math::algorithm::sampling::WeightedDistribution> {
                let weights = &weights;
                let mut result = staged_math::algorithm::sampling::WeightedDistribution::declare(
                    weights.component_axis().clone(),
                )?;
                result.with_initializer(weights)?;
                Ok(result)
            })()
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap()
            .kind(),
            ErrorKind::Domain
        );
        assert_eq!(context.resident_bytes(), 0);
    }
    let mut real = Vector::declare(Axis::with_length(2).unwrap())
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    real.with_initializer(vec![1_f32, 2.]).unwrap();
    assert!(
        (|| -> staged_math::Result<staged_math::algorithm::sampling::WeightedDistribution> {
            let weights = &real;
            let mut result = staged_math::algorithm::sampling::WeightedDistribution::declare(
                weights.component_axis().clone(),
            )?;
            result.with_initializer(weights)?;
            Ok(result)
        })()
        .unwrap()
        .prepare(&context)
        .is_err()
    );
    let mut empty = Vector::declare(Axis::with_length(0).unwrap())
        .unwrap()
        .with_representation::<u8>()
        .unwrap();
    empty.with_initializer(Vec::<u8>::new()).unwrap();
    assert_eq!(
        (|| -> staged_math::Result<staged_math::algorithm::sampling::WeightedDistribution> {
            let weights = &empty;
            let mut result = staged_math::algorithm::sampling::WeightedDistribution::declare(
                weights.component_axis().clone(),
            )?;
            result.with_initializer(weights)?;
            Ok(result)
        })()
        .err()
        .unwrap()
        .kind(),
        ErrorKind::Domain
    );
}

#[test]
fn retained_source_writes_and_checkpoint_restore_leave_captured_weights_unchanged() {
    use staged_math::execution::UpdatePlan;
    let context = ExecutionContext::cpu().unwrap();
    let mut weights = Vector::declare(items())
        .unwrap()
        .with_representation::<u8>()
        .unwrap();
    weights.with_initializer(vec![2_u8, 1, 1]).unwrap();
    let distribution = {
        let weights = &weights;
        let mut distribution = staged_math::algorithm::sampling::WeightedDistribution::declare(
            weights.component_axis().clone(),
        )
        .unwrap();
        distribution.with_initializer(weights).unwrap();
        distribution
    };
    let update = (&mut weights)
        .scalar_multiplication(&staged_math::integer!(0))
        .write_result_to(ThisObject)
        .unwrap();
    let program = ObjectCollection::new()
        .include(&weights)
        .include(&distribution)
        .with_transition(UpdatePlan::ordered((update,)));
    let prepared = program.prepare(&context).unwrap();
    let mut state = prepared.instantiate().unwrap();
    state.execute().unwrap();
    assert_eq!(
        state
            .observe(&weights)
            .unwrap()
            .native_values::<u8>()
            .unwrap(),
        &[0, 0, 0]
    );
    let observed = state.observe(&distribution).unwrap();
    assert_eq!(
        observed.weights().native_values::<u8>().unwrap(),
        &[2, 1, 1]
    );
    assert_eq!(observed.summary().total_weight, 4);
    let checkpoint = state.checkpoint("sampling-snapshot:v1").unwrap();
    let restored = prepared
        .instantiate_from_checkpoint(&checkpoint, "sampling-snapshot:v1")
        .unwrap();
    assert_eq!(
        restored
            .observe(&weights)
            .unwrap()
            .native_values::<u8>()
            .unwrap(),
        &[0, 0, 0]
    );
    assert_eq!(
        restored
            .observe(&distribution)
            .unwrap()
            .weights()
            .native_values::<u8>()
            .unwrap(),
        &[2, 1, 1]
    );
    drop((state, restored));
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn explicit_clones_casts_and_weight_vectors_have_independent_numerical_owners() {
    let context = ExecutionContext::cpu().unwrap();
    let mut weights = Vector::declare(items())
        .unwrap()
        .with_representation::<u8>()
        .unwrap();
    weights.with_initializer(vec![2_u8, 1, 1]).unwrap();
    let definition =
        (|| -> staged_math::Result<staged_math::algorithm::sampling::WeightedDistribution> {
            let weights = &weights;
            let mut result = staged_math::algorithm::sampling::WeightedDistribution::declare(
                weights.component_axis().clone(),
            )?;
            result.with_initializer(weights)?;
            Ok(result)
        })()
        .unwrap()
        .with_total_bounds(IntegerBounds::inclusive(0_u16..=300).unwrap())
        .unwrap();
    let mut original = definition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut copy = original.try_clone().unwrap();
    let mut converted = original.try_clone_exact_as::<u16>().unwrap();
    let one = scalar(1_u8, &context);
    let wide_one = scalar(1_u16, &context);
    (&mut original)
        .weight_transfer("west", "north", &one)
        .write_result_to(ThisObject)
        .unwrap();
    (&mut copy)
        .weight_transfer("west", "east", &one)
        .write_result_to(ThisObject)
        .unwrap();
    (&mut converted)
        .weight_transfer("east", "north", &wide_one)
        .write_result_to(ThisObject)
        .unwrap();
    let original_weights = (&original)
        .weight_vector()
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        original_weights
            .observe()
            .unwrap()
            .native_values::<u8>()
            .unwrap(),
        &[1, 1, 2]
    );
    assert_eq!(
        (&copy)
            .weight_vector()
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<u8>()
            .unwrap(),
        &[1, 2, 1]
    );
    assert_eq!(
        (&converted)
            .weight_vector()
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<u16>()
            .unwrap(),
        &[2, 0, 2]
    );
    let deferred = (&definition)
        .exact_conversion::<u16>()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(deferred.observe().unwrap().weight_representation, "u16");
    assert_eq!(
        deferred.total_bounds(),
        definition
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .total_bounds()
    );
}

#[cfg(feature = "serde")]
#[test]
fn canonical_snapshots_save_current_weights_and_rebuild_identical_cache_with_explicit_conversion() {
    use staged_math::serialization::{reader, writer};
    use std::io::Cursor;
    let context = ExecutionContext::cpu().unwrap();
    for storage in [
        staged_math::tensor::Storage::Dense,
        #[cfg(feature = "sparse")]
        staged_math::tensor::Storage::Sparse,
    ] {
        let mut weights = Vector::declare(items().with_name("direction").unwrap())
            .unwrap()
            .with_representation::<u8>()
            .unwrap();
        weights.with_initializer(vec![2_u8, 1, 1]).unwrap();
        let weights = weights.with_storage(storage).unwrap();
        let mut state =
            (|| -> staged_math::Result<staged_math::algorithm::sampling::WeightedDistribution> {
                let weights = &weights;
                let mut result = staged_math::algorithm::sampling::WeightedDistribution::declare(
                    weights.component_axis().clone(),
                )?;
                result.with_initializer(weights)?;
                Ok(result)
            })()
            .unwrap()
            .with_total_bounds(IntegerBounds::inclusive(0_u8..=10).unwrap())
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let one = scalar(1_u8, &context);
        (&mut state)
            .weight_transfer("west", "east", &one)
            .write_result_to(ThisObject)
            .unwrap();
        let mut bytes = Vec::new();
        let prepared = state.prepare_serialization_to(writer(&mut bytes)).unwrap();
        prepared.execute().unwrap();
        let restored =
            WeightedDistribution::prepare_deserialization_from(reader(Cursor::new(bytes.clone())))
                .unwrap()
                .execute()
                .unwrap()
                .with_representation::<u8>()
                .unwrap()
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
        assert_eq!(restored.item_axis(), state.item_axis());
        assert_eq!(restored.observe().unwrap(), state.observe().unwrap());
        let mut rewritten = Vec::new();
        restored
            .prepare_serialization_to(writer(&mut rewritten))
            .unwrap()
            .execute()
            .unwrap();
        assert_eq!(rewritten, bytes);
        for item in 0..32 {
            assert_eq!(
                (&state)
                    .weighted_sampling(&random(), coordinates(item))
                    .write_result_to(NewObject)
                    .unwrap(),
                (&restored)
                    .weighted_sampling(&random(), coordinates(item))
                    .write_result_to(NewObject)
                    .unwrap()
            );
        }
        let converted =
            WeightedDistribution::prepare_deserialization_from(reader(Cursor::new(bytes.clone())))
                .unwrap()
                .with_exact_conversion_to::<u16>()
                .unwrap();
        assert!(converted.with_conversion_to::<u32>().is_err());
        let converted =
            WeightedDistribution::prepare_deserialization_from(reader(Cursor::new(bytes)))
                .unwrap()
                .with_exact_conversion_to::<u16>()
                .unwrap()
                .execute()
                .unwrap()
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
        assert_eq!(converted.observe().unwrap().weight_representation, "u16");
        assert_eq!(converted.observe().unwrap().summary_representation, "u8");
    }
}

#[test]
fn supplied_distribution_destinations_preserve_their_own_capacity_storage_and_labels() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source_weights = Vector::declare(items())
        .unwrap()
        .with_representation::<u8>()
        .unwrap();
    source_weights.with_initializer(vec![2_u8, 1, 1]).unwrap();
    let source =
        (|| -> staged_math::Result<staged_math::algorithm::sampling::WeightedDistribution> {
            let weights = &source_weights;
            let mut result = staged_math::algorithm::sampling::WeightedDistribution::declare(
                weights.component_axis().clone(),
            )?;
            result.with_initializer(weights)?;
            Ok(result)
        })()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut target_weights = Vector::declare(items().with_name("target_items").unwrap())
        .unwrap()
        .with_representation::<u8>()
        .unwrap();
    target_weights.with_initializer(vec![1_u8, 1, 1]).unwrap();
    let mut target =
        (|| -> staged_math::Result<staged_math::algorithm::sampling::WeightedDistribution> {
            let weights = &target_weights;
            let mut result = staged_math::algorithm::sampling::WeightedDistribution::declare(
                weights.component_axis().clone(),
            )?;
            result.with_initializer(weights)?;
            Ok(result)
        })()
        .unwrap()
        .with_total_bounds(IntegerBounds::inclusive(0_u8..=7).unwrap())
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let one = scalar(1_u8, &context);
    (&source)
        .weight_transfer("west", "north", &one)
        .write_result_to(&mut target)
        .unwrap();
    assert_eq!(target.observe().unwrap().summary_representation, "u8");
    assert_eq!(target.item_axis(), &target_weights.as_tensor().axes()[0]);
    assert_eq!(
        (&target)
            .weight_vector()
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<u8>()
            .unwrap(),
        &[1, 1, 2]
    );
    let before = target.observe().unwrap();
    let oversized = scalar(10_u8, &context);
    assert!(
        (&source)
            .weight_replacement("east", &oversized)
            .write_result_to(&mut target)
            .is_err()
    );
    assert_eq!(target.observe().unwrap(), before);
    assert_eq!(
        (&target)
            .weight_vector()
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<u8>()
            .unwrap(),
        &[1, 1, 2]
    );
}

#[cfg(feature = "serde")]
#[test]
fn realized_selections_round_trip_and_reject_invalid_item_metadata_before_initialization() {
    use staged_math::{
        algorithm::sampling::SampledIndex,
        serialization::{reader, writer},
    };
    use std::io::Cursor;
    let context = ExecutionContext::cpu().unwrap();
    for axis in [items(), Axis::with_integer_indices(-2..=0).unwrap()] {
        let mut weights = Vector::declare(axis.clone())
            .unwrap()
            .with_representation::<u8>()
            .unwrap();
        weights.with_initializer(vec![2_u8, 1, 1]).unwrap();
        let distribution = {
            let weights = &weights;
            let mut distribution = staged_math::algorithm::sampling::WeightedDistribution::declare(
                weights.component_axis().clone(),
            )
            .unwrap();
            distribution.with_initializer(weights).unwrap();
            distribution
        };
        let selection = (&distribution)
            .weighted_sampling(&random(), coordinates(7))
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let mut bytes = Vec::new();
        selection
            .prepare_serialization_to(writer(&mut bytes))
            .unwrap()
            .execute()
            .unwrap();
        let loaded = SampledIndex::prepare_deserialization_from(reader(Cursor::new(bytes.clone())))
            .unwrap()
            .execute()
            .unwrap();
        let before = context.resident_bytes();
        let prepared = loaded.prepare(&context).unwrap();
        assert_eq!(context.resident_bytes(), before);
        let restored = prepared.instantiate().unwrap();
        assert_eq!(restored.item_axis(), &axis);
        assert_eq!(restored.observe().unwrap(), selection.observe().unwrap());
        let mut rewritten = Vec::new();
        restored
            .prepare_serialization_to(writer(&mut rewritten))
            .unwrap()
            .execute()
            .unwrap();
        assert_eq!(rewritten, bytes);
        let mut header: serde_json::Value = serde_json::from_slice(&bytes[16..]).unwrap();
        header["metadata"]["selected_position"] = serde_json::Value::from(3_u64);
        let encoded = serde_json::to_vec(&header).unwrap();
        let mut malformed = bytes[..8].to_vec();
        malformed.extend_from_slice(&(encoded.len() as u64).to_le_bytes());
        malformed.extend_from_slice(&encoded);
        assert_eq!(
            SampledIndex::prepare_deserialization_from(reader(Cursor::new(malformed)))
                .unwrap()
                .execute()
                .err()
                .unwrap()
                .kind(),
            ErrorKind::Indices
        );
    }
}
