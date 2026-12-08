#![cfg(all(feature = "cpu", feature = "algorithms", feature = "structures"))]
//! Independent integer, edge-list and coordinate oracles for scientific tools.
use staged_math::{
    MathematicalOperations, NewObject,
    algorithm::{
        categorical::{NativeCountedLabels, label_counts, replace_label, validate_label_counts},
        random::{
            IndexedBernoulli, IndexedNormal, IndexedRng, IndexedUniform, RandomCoordinates,
            ResolvedRng, RngMethod, domain,
        },
        sampling::NativeWeightedIndex,
    },
    execution::ExecutionContext,
    initialization, real,
    scalar::ComplexValue,
    structure::{CartesianLattice, NativeNeighborGraph, NeighborGraph},
    tensor::{Axis, Storage, Tensor},
};

fn rng() -> IndexedRng {
    IndexedRng::new(ResolvedRng::new(918273, RngMethod::IndexedSplitMix64)).unwrap()
}
fn axis(length: usize) -> Axis {
    Axis::with_length(length)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()
}

#[test]
fn categorical_updates_cover_every_integer_width_and_preserve_counts() {
    macro_rules! check {($($native:ty),*)=>{$(
        let mut state=NativeCountedLabels::<$native,$native>::from_labels(vec![0,1,2,0,1,2],3).unwrap();
        for (site,label) in [(0,2),(5,1),(1,0),(2,2)] {
            state.replace(site,label).unwrap();
            let observed=(0..3).map(|label|state.labels().iter().filter(|&&actual|actual==label).count() as $native).collect::<Vec<_>>();
            assert_eq!(state.counts(),observed);
            validate_label_counts(state.labels(),state.counts()).unwrap();
        }
        let before=state.clone();assert!(state.replace(6,1).is_err());assert_eq!(state,before);
        assert_eq!(state.try_clone_as::<u8,u16>().unwrap().labels(),[2,0,2,0,1,1]);
    )*};}
    check!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
    assert!(label_counts::<i8, u8>(&[-1], 3).is_err());
    assert!(label_counts::<u8, u8>(&vec![0; 256], 1).is_err());
    let mut label = 0u8;
    let mut counts = [1u8, 255];
    let before = counts;
    assert!(replace_label(&mut label, 1, &mut counts).is_err());
    assert_eq!(counts, before);
    assert_eq!(label, 0);
    let mut invalid = [0i8, -1];
    assert!(replace_label(&mut label, 0, &mut invalid).is_err());
    let state = NativeCountedLabels::<u16, u16>::from_labels(vec![0; 256], 2).unwrap();
    let failure = state.try_into_representation::<u8, u8>().unwrap_err();
    let original = failure.into_source();
    assert_eq!(original.labels().len(), 256);
}

#[test]
fn fenwick_orders_match_linear_scan_after_updates_and_exclusions() {
    macro_rules! check {($($native:ty),*)=>{$(
        let mut index=NativeWeightedIndex::<$native>::new(&[0,3,1,4,0,2]).unwrap();
        for round in 0..24 {
            let weights=index.weights().to_vec();
            for order in 0..index.total() {
                let mut rest=order;
                let expected=weights.iter().position(|&weight|if rest<weight {true}else{rest-=weight;false});
                assert_eq!(index.select(order),expected);
                for excluded in 0..weights.len() {
                    let filtered=weights.iter().enumerate().flat_map(|(item,&weight)|std::iter::repeat_n(item,if item==excluded {0}else{weight as usize})).collect::<Vec<_>>();
                    assert_eq!(index.select_excluding(order,excluded),filtered.get(order as usize).copied());
                }
            }
            assert_eq!(index.select(index.total()),None);
            let from=round%6;let to=(round+1)%6;
            if index.weights()[from]>0 {index.transfer_weight(from,to,1).unwrap();}
            index.set_weight(round%6,(round%4) as $native).unwrap();
        }
        let mut full=NativeWeightedIndex::<$native>::new(&[<$native>::MAX,0]).unwrap();
        full.transfer_weight(0,1,1).unwrap();assert_eq!(full.total(),<$native>::MAX);
        let before=full.clone();assert!(full.set_weight(1,2).is_err());assert_eq!(full,before);
    )*};}
    check!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
    assert!(NativeWeightedIndex::new(&[-1i8, 2]).is_err());
    assert_eq!(NativeWeightedIndex::new(&[2i8]).unwrap().select(-1), None);
}

#[test]
fn native_graph_reductions_match_ordered_edge_oracle_for_every_numeric_width() {
    macro_rules! check {($($native:ty),*)=>{$(
        let edges=[([0,2],2 as $native),([1,2],3 as $native),([0,1],1 as $native)];
        let graph=NativeNeighborGraph::new(4,edges).unwrap();
        for mask in 0..16 {
            let selected=(0..4).map(|site|mask&(1<<site)!=0).collect::<Vec<_>>();
            let mut expected=vec![0 as $native;4];
            for &(nodes,weight) in &edges {for (node,neighbor) in [(nodes[0],nodes[1]),(nodes[1],nodes[0])] {if selected[neighbor] {expected[node]+=weight;}}}
            let mut actual=vec![99 as $native;4];graph.sum_selected_into(&selected,&mut actual,|&value|value).unwrap();assert_eq!(actual,expected);
        }
        let mut actual=vec![0 as $native;4];graph.weighted_sum_into(&[1 as $native,2 as $native,3 as $native,4 as $native],&mut actual).unwrap();assert_eq!(actual,[8 as $native,10 as $native,8 as $native,0 as $native]);
    )*};}
    check!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
    );
    for mask in 0..16 {
        let selected = (0..4)
            .map(|site| mask & (1 << site) != 0)
            .collect::<Vec<_>>();
        let graph = NativeNeighborGraph::new(
            4,
            [
                ([0, 2], ComplexValue::new(2f64, -1.)),
                ([1, 2], ComplexValue::new(3., 2.)),
                ([0, 1], ComplexValue::new(1., 1.)),
            ],
        )
        .unwrap();
        let mut sums = vec![ComplexValue::new(0., 0.); 4];
        graph
            .sum_selected_into(&selected, &mut sums, |&v| v)
            .unwrap();
        let mut means = sums.clone();
        graph
            .mean_selected_into(&selected, &mut means, |&v| v)
            .unwrap();
        for node in 0..3 {
            assert_eq!(means[node], sums[node] / ComplexValue::new(2., 0.));
        }
        assert_eq!(means[3], ComplexValue::new(0., 0.));
    }
}

#[test]
fn graph_errors_preserve_destinations_and_identify_invalid_input() {
    let graph = NativeNeighborGraph::new(3, [([0, 1], 100i8), ([0, 2], 100)]).unwrap();
    let mut output = [7i8; 3];
    assert!(
        graph
            .sum_selected_into(&[true; 3], &mut output, |&v| v)
            .is_err()
    );
    assert_eq!(output, [7; 3]);
    assert!(graph.weighted_sum_into(&[2, 2, 2], &mut output).is_err());
    assert_eq!(output, [7; 3]);
    assert!(NativeNeighborGraph::new(2, [([0, 1], 1f32), ([1, 0], 1.)]).is_err());
    assert!(NativeNeighborGraph::new(2, [([0, 0], 1f32)]).is_err());
    assert!(NativeNeighborGraph::new(2, [([0, 1], f32::NAN)]).is_err());
    let real = NativeNeighborGraph::new(4, [([0, 1], 2f32), ([0, 2], 4.)]).unwrap();
    let mut means = [99.; 4];
    real.mean_selected_into(&[true, false, true, true], &mut means, |&v| v)
        .unwrap();
    assert_eq!(means, [2., 2., 4., 0.]);
}

#[test]
fn homogeneous_graph_prefix_tables_preserve_ordered_sums_means_and_zero_bits() {
    macro_rules! check {($($native:ty),*)=>{$(
        for weight in [0 as $native,-0.0 as $native,1 as $native,-1 as $native,<$native>::MIN_POSITIVE,<$native>::MAX/4 as $native] {
            let edges=[([0,1],weight),([0,2],weight),([0,3],weight)];let graph=NativeNeighborGraph::new(5,edges).unwrap();
            for mask in 0..32 {
                let selected=(0..5).map(|node|mask&(1<<node)!=0).collect::<Vec<_>>();let mut expected=[0 as $native;5];let degrees=[3,1,1,1,0];
                for &(nodes,weight) in &edges {for (node,neighbor) in [(nodes[0],nodes[1]),(nodes[1],nodes[0])] {if selected[neighbor] {expected[node]+=weight;}}}
                let mut sums=[0 as $native;5];let mut means=[0 as $native;5];graph.sum_selected_into(&selected,&mut sums,|&value|value).unwrap();graph.mean_selected_into(&selected,&mut means,|&value|value).unwrap();
                for node in 0..5 {assert_eq!(sums[node].to_bits(),expected[node].to_bits());let mean=if degrees[node]>0 {expected[node]/degrees[node] as $native}else{0 as $native};assert_eq!(means[node].to_bits(),mean.to_bits());}
            }
        }
    )*};}
    check!(f32, f64);
    macro_rules! integer {($($native:ty),*)=>{$(
        let graph=NativeNeighborGraph::new(4,[([0,1],2 as $native),([0,2],2 as $native)]).unwrap();let mut output=[0 as $native;4];graph.sum_selected_into(&[true,false,true,false],&mut output,|&value|value).unwrap();assert_eq!(output,[2 as $native,2 as $native,2 as $native,0 as $native]);
    )*};}
    integer!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
}

#[test]
fn deferred_graph_binding_cache_copies_and_sparse_destinations_agree() {
    let context = ExecutionContext::cpu().unwrap();
    let nodes = Axis::with_integer_indices(-1..=2)
        .and_then(|declared_axis| declared_axis.with_name("node"))
        .unwrap();
    let mut graph = NeighborGraph::declare(nodes.clone(), [[-1, 1], [0, 1], [-1, 0]])
        .unwrap()
        .with_representation::<u8>()
        .unwrap();
    graph.with_initializer(vec![2u8, 3, 1]).unwrap();
    let mut selected = Tensor::declare([nodes.clone()])
        .unwrap()
        .with_representation::<bool>()
        .unwrap();
    selected
        .with_initializer(vec![true, false, true, true])
        .unwrap();
    let result = (&graph)
        .selected_neighborhood_summation(&selected)
        .write_result_to(NewObject)
        .unwrap();
    let prepared = graph.prepare(&context).unwrap();
    assert_eq!(context.resident_bytes(), 0);
    let ready = prepared.instantiate().unwrap();
    let selected = selected
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(ready.representation_name(), "u8");
    let expected = [2u8, 4, 2, 0];
    assert_eq!(
        result
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<u8>()
            .unwrap(),
        expected
    );
    assert_eq!(
        (&ready)
            .selected_neighborhood_summation(&selected)
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<u8>()
            .unwrap(),
        expected
    );
    #[cfg(feature = "sparse")]
    {
        assert_eq!(
            result
                .clone()
                .with_storage(Storage::Sparse)
                .unwrap()
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap()
                .observe()
                .unwrap()
                .native_values::<u8>()
                .unwrap(),
            expected
        );
        let mut destination = Tensor::declare([nodes.clone()]).unwrap();
        destination
            .with_initializer(initialization::zeros())
            .unwrap();
        let mut destination = destination
            .with_representation::<u8>()
            .unwrap()
            .with_storage(Storage::Sparse)
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        (&ready)
            .selected_neighborhood_summation(&selected)
            .write_result_to(&mut destination)
            .unwrap();
        assert_eq!(destination.storage(), Storage::Sparse);
        assert_eq!(
            destination
                .observe()
                .unwrap()
                .native_values::<u8>()
                .unwrap(),
            expected
        );
    }
    assert_eq!(
        ready
            .try_clone_as::<f64>()
            .unwrap()
            .weight_values()
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        [2., 3., 1.]
    );
    assert_eq!(ready.try_clone_native::<u8>().unwrap().edge_count(), 3);
    assert!(ready.try_clone_native::<u16>().is_err());
    drop(ready);
    drop(selected);
    drop(prepared);
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn indexed_initializers_are_deferred_replayable_and_native_precision() {
    let context = ExecutionContext::cpu().unwrap();
    let random = rng();
    let coordinates = RandomCoordinates::new(7, domain("tests.initialization"))
        .with_components(3)
        .unwrap();
    let mut definition = Tensor::declare([axis(12)]).unwrap();
    definition
        .with_initializer(
            IndexedUniform::new(random, coordinates)
                .minimum(real!(-2))
                .maximum(real!(3)),
        )
        .unwrap();
    let prepared = definition.prepare(&context).unwrap();
    assert_eq!(context.resident_bytes(), 0);
    let expected = (0..12)
        .map(|i| -2f32 + 5. * random.unit_as::<f32>(7, coordinates.stream, i / 3, i % 3, 0))
        .collect::<Vec<_>>();
    assert_eq!(
        prepared
            .instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        expected
    );
    assert_eq!(
        prepared
            .instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        expected
    );
    let expected = (0..12)
        .map(|i| -2f64 + 5. * random.unit_as::<f64>(7, coordinates.stream, i / 3, i % 3, 0))
        .collect::<Vec<_>>();
    assert_eq!(
        definition
            .with_representation::<f64>()
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        expected
    );
    let mut normal = Tensor::declare([axis(12)]).unwrap();
    normal
        .with_initializer(
            IndexedNormal::new(random, coordinates)
                .mean(real!(2))
                .standard_deviation(real!(0.5)),
        )
        .unwrap();
    let expected = (0..12)
        .map(|i| 2f32 + 0.5 * random.standard_normal_as::<f32>(7, coordinates.stream, i / 3, i % 3))
        .collect::<Vec<_>>();
    assert_eq!(
        normal
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        expected
    );
    let mut bad = Tensor::declare([axis(0)]).unwrap();
    bad.with_initializer(
        IndexedNormal::new(random, coordinates)
            .mean(real!(0))
            .standard_deviation(real!(-1)),
    )
    .unwrap();
    assert!(
        bad.prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .is_err()
    );
    let mut bad = Tensor::declare([axis(0)]).unwrap();
    bad.with_initializer(
        IndexedUniform::new(random, coordinates)
            .minimum(real!(2))
            .maximum(real!(1)),
    )
    .unwrap();
    assert!(
        bad.prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .is_err()
    );
}

#[test]
fn bernoulli_supports_every_numerical_width_and_boolean_without_casts() {
    let context = ExecutionContext::cpu().unwrap();
    let coordinates = RandomCoordinates::new(0, 124);
    let expected = (0..20)
        .map(|item| rng().unit_as::<f32>(0, 124, item, 0, 0) < 0.25)
        .collect::<Vec<_>>();
    macro_rules! check {($($native:ty),*)=>{$(
        let mut definition = Tensor::declare([axis(20)]).unwrap();
        definition.with_initializer(IndexedBernoulli::new(rng(), coordinates).probability(real!(0.25))).unwrap();
        let definition = definition.with_representation::<$native>().unwrap();
        let numeric_expected=expected.iter().map(|&v|if v {1 as $native}else{0 as $native}).collect::<Vec<_>>();
        assert_eq!(definition.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap().observe().unwrap().native_values::<$native>().unwrap(),numeric_expected);
    )*};}
    check!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
    );
    let mut definition = Tensor::declare([axis(20)]).unwrap();
    definition
        .with_initializer(IndexedBernoulli::new(rng(), coordinates).probability(real!(0.25)))
        .unwrap();
    let definition = definition
        .with_domain::<staged_math::domain::Boolean>()
        .unwrap();
    assert_eq!(
        definition
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<bool>()
            .unwrap(),
        expected
    );
    for probability in [real!(-0.1), real!(1.1)] {
        let mut bad = Tensor::declare([axis(0)]).unwrap();
        bad.with_initializer(IndexedBernoulli::new(rng(), coordinates).probability(probability))
            .unwrap();
        let bad = bad.with_domain::<staged_math::domain::Boolean>().unwrap();
        assert!(
            bad.prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .is_err()
        );
    }
}

#[test]
fn cartesian_coordinates_translation_and_degenerate_topologies_are_explicit() {
    let rows = Axis::with_integer_indices(-1..=1)
        .and_then(|declared_axis| declared_axis.with_name("row"))
        .unwrap();
    let columns = Axis::with_integer_indices(10..=11)
        .and_then(|declared_axis| declared_axis.with_name("column"))
        .unwrap();
    let lattice = CartesianLattice::declare([rows, columns], [false, true]).unwrap();
    for ordinal in 0..6 {
        let indices = lattice.mathematical_indices(ordinal).unwrap();
        assert_eq!(lattice.native_ordinal(&indices).unwrap(), ordinal);
    }
    let corner = lattice.mathematical_indices(0).unwrap();
    assert_eq!(
        lattice
            .translated_indices(&corner, &[0, -1])
            .unwrap()
            .unwrap(),
        lattice.mathematical_indices(1).unwrap()
    );
    assert!(
        lattice
            .translated_indices(&corner, &[-1, 0])
            .unwrap()
            .is_none()
    );
    assert!(lattice.mathematical_indices(6).is_err());
    assert_eq!(
        CartesianLattice::declare([], [true; 0])
            .unwrap()
            .mathematical_indices(0)
            .unwrap(),
        []
    );
    assert!(
        CartesianLattice::declare([axis(0)], [true; 1])
            .unwrap()
            .mathematical_indices(0)
            .is_err()
    );
}

#[test]
fn retained_random_coordinates_follow_authoritative_counters_and_checkpoint_restoration() {
    use staged_math::{
        ThisObject,
        execution::{State, UpdatePlan},
        integer,
        scalar::IntegerBounds,
    };
    let context = ExecutionContext::cpu().unwrap();
    for ordered in [false, true] {
        let mut counter = staged_math::scalar::Scalar::declare().unwrap();
        counter.with_initializer(integer!(0)).unwrap();
        let mut counter = counter
            .with_integer_bounds(IntegerBounds::inclusive(0..=1000).unwrap())
            .unwrap();
        let mut values = Tensor::declare([axis(8)]).unwrap();
        values.with_initializer(initialization::zeros()).unwrap();
        let mut random_values = Tensor::declare([axis(8)]).unwrap();
        random_values
            .with_initializer(
                IndexedUniform::new(rng(), RandomCoordinates::new(0, 771))
                    .minimum(real!(0))
                    .maximum(real!(1))
                    .with_iteration_counter(&counter),
            )
            .unwrap();
        let increment = (&mut counter)
            .scalar_addition(&integer!(1))
            .write_result_to(ThisObject)
            .unwrap();
        let refresh = (&random_values)
            .independent_copy()
            .write_result_to(&mut values)
            .unwrap();
        let updates = if ordered {
            UpdatePlan::ordered(())
        } else {
            UpdatePlan::simultaneous(())
        }
        .include(increment)
        .include(refresh);
        let prepared = State::declare()
            .include(&counter)
            .include(&values)
            .with_transition(updates)
            .prepare(&context)
            .unwrap();
        let mut original = prepared.instantiate().unwrap();
        assert_eq!(original.representation_of(&counter).unwrap(), "u16");
        for completed in 1..=3 {
            original.execute().unwrap();
            let step = if ordered { completed } else { completed - 1 };
            let expected = (0..8)
                .map(|item| rng().unit_as::<f32>(step, 771, item, 0, 0))
                .collect::<Vec<_>>();
            assert_eq!(
                original
                    .observe(&values)
                    .unwrap()
                    .native_values::<f32>()
                    .unwrap(),
                expected
            );
        }
        let checkpoint = original.checkpoint("indexed-field:v1").unwrap();
        let mut restored = prepared
            .instantiate_from_checkpoint(&checkpoint, "indexed-field:v1")
            .unwrap();
        for _ in 0..4 {
            original.execute().unwrap();
            restored.execute().unwrap();
            assert_eq!(
                original
                    .observe(&values)
                    .unwrap()
                    .native_values::<f32>()
                    .unwrap(),
                restored
                    .observe(&values)
                    .unwrap()
                    .native_values::<f32>()
                    .unwrap()
            );
            assert_eq!(
                original
                    .observe(&counter)
                    .unwrap()
                    .native_value::<u16>()
                    .unwrap(),
                restored
                    .observe(&counter)
                    .unwrap()
                    .native_value::<u16>()
                    .unwrap()
            );
        }
    }
}

#[cfg(feature = "performance")]
#[test]
fn indexed_identity_matches_unchanged_pip_in_both_precisions() {
    let old =
        physics_in_parallel::rng::IndexedRng::new(physics_in_parallel::rng::ResolvedRng::new(
            918273,
            physics_in_parallel::rng::RngMethod::IndexedSplitMix64,
        ))
        .unwrap();
    let new = rng();
    for step in [0, 1, u64::MAX] {
        for stream in [0, 17, u64::MAX] {
            for item in 0..100 {
                for component in 0..3 {
                    assert_eq!(
                        new.unit_as::<f32>(step, stream, item, component, 0)
                            .to_bits(),
                        old.unit_f32(step, stream, item, component, 0).to_bits()
                    );
                    assert_eq!(
                        new.unit_as::<f64>(step, stream, item, component, 0)
                            .to_bits(),
                        old.unit_f64(step, stream, item, component, 0).to_bits()
                    );
                    assert_eq!(
                        new.standard_normal_as::<f32>(step, stream, item, component)
                            .to_bits(),
                        old.standard_normal_f32(step, stream, item, component)
                            .to_bits()
                    );
                    assert_eq!(
                        new.standard_normal_as::<f64>(step, stream, item, component)
                            .to_bits(),
                        old.standard_normal(step, stream, item, component).to_bits()
                    );
                    assert_eq!(
                        new.uniform_index(step, stream, item, component, 31),
                        old.uniform_index(step, stream, item, component, 31)
                    );
                }
            }
        }
    }
}

#[test]
fn graph_consuming_failure_and_independent_cache_copy_preserve_weights_and_topology() {
    let context = ExecutionContext::cpu().unwrap();
    let mut graph = NeighborGraph::declare(
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("node"))
            .unwrap(),
        [[1, 2], [2, 3]],
    )
    .unwrap();
    graph.with_initializer(initialization::ones()).unwrap();
    let graph = (&graph)
        .independent_copy()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let copy = (&graph)
        .independent_copy()
        .write_result_to(NewObject)
        .unwrap();
    let mut invalid = Tensor::declare([Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("node"))
        .unwrap()])
    .unwrap();
    invalid.with_initializer(initialization::ones()).unwrap();
    let invalid = invalid
        .with_domain::<staged_math::domain::Boolean>()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let failure = copy
        .degree_normalized_selected_neighborhood_summation(&invalid)
        .write_result_to(NewObject)
        .err()
        .unwrap();
    let restored = failure.into_source();
    assert_eq!(restored.edge_count(), 2);
    assert_eq!(
        restored
            .weight_values()
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [1., 1.]
    );
    assert!(NativeNeighborGraph::<f32>::new(usize::MAX, []).is_err());
}

#[test]
fn complex_component_precisions_support_bernoulli_and_checked_graph_field_operations() {
    macro_rules! check {($($native:ty),*)=>{$({
        let context=ExecutionContext::cpu().unwrap();let coordinates=RandomCoordinates::new(7,domain("test.complex.bernoulli.v1"));
        let mut values = Tensor::declare([Axis::with_length(19).and_then(|declared_axis| declared_axis.with_name("entry")).unwrap()]).unwrap();
        values.with_initializer(IndexedBernoulli::new(rng(), coordinates).probability(real!(0.37))).unwrap();
        let values = values.with_representation::<ComplexValue<$native>>().unwrap().prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
        let actual=values.observe().unwrap();let actual=actual.native_values::<ComplexValue<$native>>().unwrap();for (entry,&value) in actual.iter().enumerate() {let expected=if rng().unit_as::<$native>(7,coordinates.stream,entry as u64,0,0)<0.37 as $native {1 as $native}else{0 as $native};assert_eq!(value,ComplexValue::new(expected,0 as $native));}
        let weight=ComplexValue::new(2 as $native,-1 as $native);let graph=NativeNeighborGraph::new(3,[([0,1],weight),([1,2],weight)]).unwrap();let mut sums=vec![ComplexValue::new(0 as $native,0 as $native);3];graph.mean_selected_into(&[true,false,true],&mut sums,|&value|value).unwrap();assert_eq!(sums,[ComplexValue::new(0 as $native,0 as $native),weight,ComplexValue::new(0 as $native,0 as $native)]);
    })*};}
    check!(f32, f64);
}
