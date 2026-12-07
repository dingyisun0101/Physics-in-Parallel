#![cfg(all(feature = "structures", feature = "cpu", feature = "serde"))]
//! Canonical structural roles retain scientific inputs rather than backend cache layouts.
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject,
    execution::ExecutionContext,
    initialization,
    scalar::{ComplexValue, Representation, Scalar},
    serialization::{reader, writer},
    structure::{GraphWeight, NeighborGraph, SpatialIndex},
    tensor::{Axis, Index, Tensor, Vector},
};
use std::{
    io::{Cursor, Read},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

fn nodes() -> Axis {
    Axis::with_labels(["west", "east", "north", "isolate"])
        .unwrap()
        .with_name("site")
        .unwrap()
}
fn graph<R: Representation>(weights: Vec<R>) -> NeighborGraph {
    NeighborGraph::declare(nodes(), [["north", "east"], ["east", "west"]])
        .and_then(|declaration| {
            let mut declaration = declaration.with_representation::<R>()?;
            declaration.with_initializer(weights)?;
            Ok(declaration)
        })
        .unwrap()
}
fn graph_round_trip<R: GraphWeight>(weights: Vec<R>, context: &ExecutionContext) {
    let state = graph(weights)
        .prepare(context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let resident = context.resident_bytes();
    let mut bytes = Vec::new();
    let write = state.prepare_serialization_to(writer(&mut bytes)).unwrap();
    assert_eq!(context.resident_bytes(), resident);
    write.execute().unwrap();
    let definition =
        NeighborGraph::prepare_deserialization_from(reader(Cursor::new(bytes.clone())))
            .unwrap()
            .execute()
            .unwrap();
    let prepared = definition
        .with_representation::<R>()
        .unwrap()
        .prepare(context)
        .unwrap();
    assert_eq!(context.resident_bytes(), resident);
    let restored = prepared.instantiate().unwrap();
    assert_eq!(restored.representation_name(), std::any::type_name::<R>());
    assert_eq!(restored.node_axis(), state.node_axis());
    assert_eq!(restored.edge_count(), 2);
    let native = restored.try_clone_native::<R>().unwrap();
    assert_eq!(
        native
            .edges()
            .iter()
            .map(|&(pair, _)| pair)
            .collect::<Vec<_>>(),
        [[2, 1], [1, 0]]
    );
    let mut rewritten = Vec::new();
    restored
        .prepare_serialization_to(writer(&mut rewritten))
        .unwrap()
        .execute()
        .unwrap();
    assert_eq!(
        rewritten, bytes,
        "native bits, edge orientation/order and labels must survive"
    );
    let mut selected = Tensor::declare([nodes()])
        .unwrap()
        .with_representation::<bool>()
        .unwrap();
    selected.with_initializer(vec![true; 4]).unwrap();
    let selected = selected
        .prepare(context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let expected = (&state)
        .selected_neighborhood_summation(&selected)
        .write_result_to(NewObject)
        .unwrap()
        .encoded_object()
        .unwrap();
    let actual = (&restored)
        .selected_neighborhood_summation(&selected)
        .write_result_to(NewObject)
        .unwrap()
        .encoded_object()
        .unwrap();
    assert_eq!(actual.encoded_bytes(), expected.encoded_bytes());
}

#[test]
fn graph_topology_weights_and_reductions_round_trip_in_every_numeric_representation() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! precision {($($native:ty),*) => {$(
        graph_round_trip(vec![2 as $native, 3 as $native], &context);
    )*};}
    precision!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
    );
    graph_round_trip(
        vec![ComplexValue::new(-0_f32, 1.), ComplexValue::new(2_f32, -1.)],
        &context,
    );
    graph_round_trip(
        vec![ComplexValue::new(-0_f64, 1.), ComplexValue::new(2_f64, -1.)],
        &context,
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[cfg(feature = "sparse")]
#[test]
fn sparse_edge_weights_keep_their_storage_and_lifetime_bounds() {
    use staged_math::{scalar::IntegerBounds, tensor::Storage};
    let context = ExecutionContext::cpu().unwrap();
    let weight_axis = Axis::with_length(2).unwrap().with_name("edge").unwrap();
    let mut weights = Tensor::declare([weight_axis])
        .unwrap()
        .with_representation::<u16>()
        .unwrap();
    weights.with_initializer(vec![0_u16, 3]).unwrap();
    let weights = weights
        .with_storage(Storage::Sparse)
        .unwrap()
        .with_integer_bounds(IntegerBounds::inclusive(0..=100).unwrap())
        .unwrap();
    let mut original =
        NeighborGraph::declare(nodes(), [["north", "east"], ["east", "west"]]).unwrap();
    original.with_initializer(weights).unwrap();
    let original = original
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut bytes = Vec::new();
    original
        .prepare_serialization_to(writer(&mut bytes))
        .unwrap()
        .execute()
        .unwrap();
    let loaded = NeighborGraph::prepare_deserialization_from(reader(Cursor::new(bytes.clone())))
        .unwrap()
        .execute()
        .unwrap()
        .with_representation::<u16>()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let weights = loaded.weight_values().unwrap();
    assert_eq!(weights.storage(), Storage::Sparse);
    assert_eq!(
        weights.integer_bounds(),
        original.weight_values().unwrap().integer_bounds()
    );
    assert_eq!(
        weights.observe().unwrap().native_values::<u16>().unwrap(),
        [0, 3]
    );
    let mut rewritten = Vec::new();
    loaded
        .prepare_serialization_to(writer(&mut rewritten))
        .unwrap()
        .execute()
        .unwrap();
    assert_eq!(rewritten, bytes);
    drop((weights, loaded, original));
    assert_eq!(context.resident_bytes(), 0);
}

struct CountedReader {
    data: Cursor<Vec<u8>>,
    reads: Arc<AtomicUsize>,
}
impl Read for CountedReader {
    fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.data.read(output)
    }
}

#[test]
fn graph_reads_and_conversions_are_deferred_and_fixed_once() {
    let context = ExecutionContext::cpu().unwrap();
    let original = graph(vec![0.1_f64, 2.])
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut bytes = Vec::new();
    original
        .prepare_serialization_to(writer(&mut bytes))
        .unwrap()
        .execute()
        .unwrap();
    drop(original);
    let reads = Arc::new(AtomicUsize::new(0));
    let load = NeighborGraph::prepare_deserialization_from(reader(CountedReader {
        data: Cursor::new(bytes.clone()),
        reads: reads.clone(),
    }))
    .unwrap();
    assert_eq!(reads.load(Ordering::SeqCst), 0);
    let load = load.with_conversion_to::<f32>().unwrap();
    assert_eq!(reads.load(Ordering::SeqCst), 0);
    let converted = load.execute().unwrap();
    assert!(reads.load(Ordering::SeqCst) > 0);
    assert_eq!(context.resident_bytes(), 0);
    assert_eq!(
        converted
            .clone()
            .with_representation::<f64>()
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Representation
    );
    let prepared = converted.prepare(&context).unwrap();
    let first = prepared.instantiate().unwrap();
    let second = prepared.instantiate().unwrap();
    assert_eq!(first.representation_name(), "f32");
    drop((first, second));
    let exact = NeighborGraph::prepare_deserialization_from(reader(Cursor::new(bytes.clone())))
        .unwrap()
        .with_exact_conversion_to::<f32>()
        .unwrap()
        .execute()
        .unwrap();
    assert_eq!(
        exact
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Inexact
    );
    assert_eq!(context.resident_bytes(), 0);
    let rejected = NeighborGraph::prepare_deserialization_from(reader(CountedReader {
        data: Cursor::new(bytes),
        reads: reads.clone(),
    }))
    .unwrap()
    .with_conversion_to::<f32>()
    .unwrap();
    let before = reads.load(Ordering::SeqCst);
    assert_eq!(
        rejected.with_conversion_to::<f64>().err().unwrap().kind(),
        ErrorKind::Representation
    );
    assert_eq!(reads.load(Ordering::SeqCst), before);
}

fn rewrite_header(bytes: &[u8], change: impl FnOnce(&mut serde_json::Value)) -> Vec<u8> {
    let length = usize::try_from(u64::from_le_bytes(bytes[8..16].try_into().unwrap())).unwrap();
    let mut header = serde_json::from_slice(&bytes[16..16 + length]).unwrap();
    change(&mut header);
    let header = serde_json::to_vec(&header).unwrap();
    let mut output = bytes[..8].to_vec();
    output.extend_from_slice(&u64::try_from(header.len()).unwrap().to_le_bytes());
    output.extend(header);
    output.extend_from_slice(&bytes[16 + length..]);
    output
}

#[test]
fn malformed_graph_topology_fails_before_fill_and_bad_weights_fail_at_launch() {
    let context = ExecutionContext::cpu().unwrap();
    let state = graph(vec![1_f32, 2.])
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut bytes = Vec::new();
    state
        .prepare_serialization_to(writer(&mut bytes))
        .unwrap()
        .execute()
        .unwrap();
    drop(state);
    for edges in [
        serde_json::json!([[2, 1], [1, 2]]),
        serde_json::json!([[2, 2], [1, 0]]),
        serde_json::json!([[4, 1], [1, 0]]),
        serde_json::json!([[2, 1]]),
    ] {
        let invalid = rewrite_header(&bytes, |header| header["metadata"]["edges"] = edges);
        let error = NeighborGraph::prepare_deserialization_from(reader(Cursor::new(invalid)))
            .unwrap()
            .execute()
            .err()
            .unwrap();
        assert_eq!(error.kind(), ErrorKind::Indices);
        assert_eq!(context.resident_bytes(), 0);
    }
    let invalid_indices = rewrite_header(&bytes, |header| {
        header["objects"][0]["axes"][0] = serde_json::to_value(
            Axis::with_integer_indices(0..=1)
                .unwrap()
                .with_name("edge")
                .unwrap(),
        )
        .unwrap();
    });
    assert_eq!(
        NeighborGraph::prepare_deserialization_from(reader(Cursor::new(invalid_indices)))
            .unwrap()
            .execute()
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Indices
    );
    let mut invalid = bytes;
    let end = invalid.len();
    invalid[end - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
    let loaded = NeighborGraph::prepare_deserialization_from(reader(Cursor::new(invalid)))
        .unwrap()
        .execute()
        .unwrap();
    let prepared = loaded.prepare(&context).unwrap();
    assert_eq!(context.resident_bytes(), 0);
    assert_eq!(
        prepared.instantiate().err().unwrap().kind(),
        ErrorKind::NonFinite
    );
    assert_eq!(context.resident_bytes(), 0);
}

fn spatial(wide: bool, empty: bool) -> SpatialIndex {
    let point = if empty {
        Axis::with_length(0).unwrap()
    } else {
        Axis::with_labels(["first", "second", "remote"]).unwrap()
    }
    .with_name("particle")
    .unwrap();
    let component = Axis::with_labels(["x", "y"])
        .unwrap()
        .with_name("coordinate")
        .unwrap();
    let positions = if wide {
        Tensor::declare([point, component.clone()])
            .and_then(|declaration| declaration.with_representation::<f64>())
            .and_then(|mut declaration| {
                declaration.with_initializer(if empty {
                    vec![]
                } else {
                    vec![-0_f64, 0., 0.5, 0.5, 3.5, 3.5]
                })?;
                Ok(declaration)
            })
            .unwrap()
    } else {
        Tensor::declare([point, component.clone()])
            .and_then(|declaration| declaration.with_representation::<f32>())
            .and_then(|mut declaration| {
                declaration.with_initializer(if empty {
                    vec![]
                } else {
                    vec![-0_f32, 0., 0.5, 0.5, 3.5, 3.5]
                })?;
                Ok(declaration)
            })
            .unwrap()
    };
    let mut minimum = Vector::declare(component.clone().with_name("lower bound").unwrap()).unwrap();
    minimum.with_initializer(initialization::zeros()).unwrap();
    let mut maximum = Vector::declare(component.with_name("upper bound").unwrap()).unwrap();
    maximum
        .with_initializer(initialization::constant(staged_math::real!(4)))
        .unwrap();
    {
        let positions = &positions;
        let mut spatial_index = staged_math::structure::SpatialIndex::declare(
            positions.axes()[0].clone(),
            positions.axes()[1].clone(),
            &minimum,
            &maximum,
            &staged_math::real!(1),
        )
        .unwrap();
        spatial_index.with_initializer(positions).unwrap();
        spatial_index
    }
}

#[test]
fn spatial_geometry_positions_names_and_pair_order_round_trip_in_both_precisions() {
    let context = ExecutionContext::cpu().unwrap();
    for wide in [false, true] {
        for empty in [false, true] {
            let state = spatial(wide, empty)
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let expected = if empty {
                vec![]
            } else {
                vec![[Index::from("first"), Index::from("second")]]
            };
            assert_eq!(state.observe_candidate_pairs().unwrap(), expected);
            let mut bytes = Vec::new();
            let save = state.prepare_serialization_to(writer(&mut bytes)).unwrap();
            let resident = context.resident_bytes();
            save.execute().unwrap();
            assert_eq!(context.resident_bytes(), resident);
            let definition =
                SpatialIndex::prepare_deserialization_from(reader(Cursor::new(bytes.clone())))
                    .unwrap()
                    .execute()
                    .unwrap();
            let definition = if wide {
                definition.with_representation::<f64>()
            } else {
                definition.with_representation::<f32>()
            }
            .unwrap();
            let prepared = definition.prepare(&context).unwrap();
            assert_eq!(context.resident_bytes(), resident);
            let restored = prepared.instantiate().unwrap();
            assert_eq!(
                restored.representation_name(),
                if wide { "f64" } else { "f32" }
            );
            assert_eq!(restored.point_axis(), state.point_axis());
            assert_eq!(restored.component_axis(), state.component_axis());
            assert_eq!(restored.observe_candidate_pairs().unwrap(), expected);
            assert_eq!(
                restored
                    .observe_positions()
                    .unwrap()
                    .encoded_object()
                    .unwrap()
                    .encoded_bytes(),
                state
                    .observe_positions()
                    .unwrap()
                    .encoded_object()
                    .unwrap()
                    .encoded_bytes()
            );
            let mut rewritten = Vec::new();
            restored
                .prepare_serialization_to(writer(&mut rewritten))
                .unwrap()
                .execute()
                .unwrap();
            assert_eq!(rewritten, bytes);
        }
    }
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn spatial_loads_convert_all_four_inputs_explicitly_without_early_reads() {
    let context = ExecutionContext::cpu().unwrap();
    let state = spatial(true, false)
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut bytes = Vec::new();
    state
        .prepare_serialization_to(writer(&mut bytes))
        .unwrap()
        .execute()
        .unwrap();
    let expected = state.observe_candidate_pairs().unwrap();
    drop(state);
    let reads = Arc::new(AtomicUsize::new(0));
    let load = SpatialIndex::prepare_deserialization_from(reader(CountedReader {
        data: Cursor::new(bytes.clone()),
        reads: reads.clone(),
    }))
    .unwrap()
    .with_exact_conversion_to::<f32>()
    .unwrap();
    assert_eq!(reads.load(Ordering::SeqCst), 0);
    let definition = load.execute().unwrap();
    assert!(reads.load(Ordering::SeqCst) > 0);
    assert_eq!(context.resident_bytes(), 0);
    let prepared = definition.prepare(&context).unwrap();
    let first = prepared.instantiate().unwrap();
    let second = prepared.instantiate().unwrap();
    assert_eq!(first.representation_name(), "f32");
    assert_eq!(first.observe_candidate_pairs().unwrap(), expected);
    assert_eq!(second.observe_candidate_pairs().unwrap(), expected);
    let mut narrow = Vec::new();
    first
        .prepare_serialization_to(writer(&mut narrow))
        .unwrap()
        .execute()
        .unwrap();
    let length = u64::from_le_bytes(narrow[8..16].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&narrow[16..16 + length]).unwrap();
    assert!(
        header["objects"]
            .as_array()
            .unwrap()
            .iter()
            .all(|input| input["source_representation"] == "F32")
    );
    drop((first, second));
    assert_eq!(context.resident_bytes(), 0);
    let mut inexact = bytes.clone();
    let end = inexact.len();
    inexact[end - 8..].copy_from_slice(&0.1_f64.to_le_bytes());
    let exact = SpatialIndex::prepare_deserialization_from(reader(Cursor::new(inexact.clone())))
        .unwrap()
        .with_exact_conversion_to::<f32>()
        .unwrap()
        .execute()
        .unwrap();
    assert_eq!(
        exact
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Inexact
    );
    let rounded = SpatialIndex::prepare_deserialization_from(reader(Cursor::new(inexact)))
        .unwrap()
        .with_conversion_to::<f32>()
        .unwrap()
        .execute()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(rounded.representation_name(), "f32");
    drop(rounded);
    let rejected = SpatialIndex::prepare_deserialization_from(reader(CountedReader {
        data: Cursor::new(bytes),
        reads: reads.clone(),
    }))
    .unwrap()
    .with_conversion_to::<f32>()
    .unwrap();
    let before = reads.load(Ordering::SeqCst);
    assert_eq!(
        rejected.with_conversion_to::<f64>().err().unwrap().kind(),
        ErrorKind::Representation
    );
    assert_eq!(reads.load(Ordering::SeqCst), before);
}

#[test]
fn invalid_spatial_geometry_remains_deferred_and_failures_release_all_inputs() {
    let context = ExecutionContext::cpu().unwrap();
    let state = spatial(false, false)
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut bytes = Vec::new();
    state
        .prepare_serialization_to(writer(&mut bytes))
        .unwrap()
        .execute()
        .unwrap();
    drop(state);
    for bad_width in [0_f32, -1., f32::INFINITY, f32::NAN] {
        let mut invalid = bytes.clone();
        let end = invalid.len();
        invalid[end - 4..].copy_from_slice(&bad_width.to_le_bytes());
        let definition = SpatialIndex::prepare_deserialization_from(reader(Cursor::new(invalid)))
            .unwrap()
            .execute()
            .unwrap();
        let prepared = definition.prepare(&context).unwrap();
        assert_eq!(context.resident_bytes(), 0);
        assert!(prepared.instantiate().is_err());
        assert_eq!(context.resident_bytes(), 0);
    }
    let mut conflict = rewrite_header(&bytes, |header| {
        header["objects"][3]["source_representation"] = serde_json::json!("F64");
        header["objects"][3]["byte_count"] = serde_json::json!(8);
    });
    conflict.truncate(conflict.len() - 4);
    conflict.extend_from_slice(&1_f64.to_le_bytes());
    let conflict = SpatialIndex::prepare_deserialization_from(reader(Cursor::new(conflict)))
        .unwrap()
        .execute()
        .unwrap();
    assert_eq!(
        conflict.prepare(&context).err().unwrap().kind(),
        ErrorKind::Representation
    );
    assert_eq!(context.resident_bytes(), 0);
    let extra = rewrite_header(&bytes, |header| {
        header["metadata"] = serde_json::json!({"periodic": true})
    });
    assert!(
        SpatialIndex::prepare_deserialization_from(reader(Cursor::new(extra)))
            .unwrap()
            .execute()
            .is_err()
    );
    assert!(
        NeighborGraph::prepare_deserialization_from(reader(Cursor::new(bytes)))
            .unwrap()
            .execute()
            .is_err()
    );
    let mut integer_positions =
        Tensor::declare([Axis::with_length(1).unwrap(), Axis::with_length(1).unwrap()])
            .unwrap()
            .with_representation::<i32>()
            .unwrap();
    integer_positions.with_initializer(vec![0_i32]).unwrap();
    let mut bound = Vector::declare(Axis::with_length(1).unwrap()).unwrap();
    bound.with_initializer(initialization::zeros()).unwrap();
    let integer_index = (|| -> staged_math::Result<staged_math::structure::SpatialIndex> {
        let positions = &integer_positions;
        let mut result = staged_math::structure::SpatialIndex::declare(
            positions.axes()[0].clone(),
            positions.axes()[1].clone(),
            &bound,
            &bound,
            Scalar::declare()
                .and_then(|mut declaration| {
                    declaration.with_initializer(initialization::ones())?;
                    Ok(declaration)
                })
                .unwrap(),
        )?;
        result.with_initializer(positions)?;
        Ok(result)
    })()
    .unwrap();
    assert_eq!(
        integer_index.prepare(&context).err().unwrap().kind(),
        ErrorKind::Domain
    );
    let boolean_graph = graph(vec![true, false]);
    assert_eq!(
        boolean_graph.prepare(&context).err().unwrap().kind(),
        ErrorKind::Domain
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn anonymous_empty_graphs_round_trip_and_undersized_admission_releases_partial_caches() {
    use staged_math::execution::CpuResources;
    let context = ExecutionContext::cpu().unwrap();
    let small = ExecutionContext::builder()
        .cpu_resources(CpuResources::process().unwrap().with_memory_limit(1))
        .build()
        .unwrap();
    for count in [0, 1, 4] {
        let mut state =
            NeighborGraph::declare(Axis::with_length(count).unwrap(), Vec::<[i32; 2]>::new())
                .unwrap();
        state.with_initializer(initialization::zeros()).unwrap();
        let state = state
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let mut bytes = Vec::new();
        state
            .prepare_serialization_to(writer(&mut bytes))
            .unwrap()
            .execute()
            .unwrap();
        let definition = NeighborGraph::prepare_deserialization_from(reader(Cursor::new(bytes)))
            .unwrap()
            .execute()
            .unwrap();
        assert!(
            definition
                .prepare(&small)
                .and_then(|prepared| prepared.instantiate())
                .is_err()
        );
        assert_eq!(small.resident_bytes(), 0);
        let restored = definition
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        assert_eq!(restored.node_axis(), &Axis::with_length(count).unwrap());
        assert_eq!(restored.edge_count(), 0);
        assert!(
            restored
                .weight_values()
                .unwrap()
                .observe()
                .unwrap()
                .native_values::<f32>()
                .unwrap()
                .is_empty()
        );
    }
    let state = spatial(true, false)
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut bytes = Vec::new();
    state
        .prepare_serialization_to(writer(&mut bytes))
        .unwrap()
        .execute()
        .unwrap();
    let definition = SpatialIndex::prepare_deserialization_from(reader(Cursor::new(bytes)))
        .unwrap()
        .execute()
        .unwrap();
    assert!(
        definition
            .with_representation::<f64>()
            .unwrap()
            .prepare(&small)
            .and_then(|prepared| prepared.instantiate())
            .is_err()
    );
    assert_eq!(small.resident_bytes(), 0);
    drop(state);
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn graph_builder_separates_topology_declaration_from_late_batched_weight_filling() {
    let context = ExecutionContext::cpu().unwrap();
    let declaration =
        NeighborGraph::declare(Axis::with_length(3).unwrap(), [[1, 2], [2, 3]]).unwrap();
    assert!(declaration.prepare(&context).is_err());
    assert_eq!(context.resident_bytes(), 0);
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = calls.clone();
    let prepared = declaration
        .prepare_from(
            initialization::generated_native(move |_| {
                counted.fetch_add(1, Ordering::SeqCst);
                Ok(7_f32)
            }),
            &context,
        )
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    let first = prepared.instantiate().unwrap();
    let second = prepared.instantiate().unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 4);
    let mut selected = Tensor::declare([Axis::with_length(3).unwrap()])
        .unwrap()
        .with_representation::<bool>()
        .unwrap();
    selected.with_initializer(vec![true; 3]).unwrap();
    let selected = selected
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&first)
            .selected_neighborhood_summation(&selected)
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [7., 14., 7.]
    );
    let wide = declaration
        .with_representation::<f64>()
        .unwrap()
        .prepare_from(vec![1_f64, 2.], &context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(wide.representation_name(), "f64");
    assert_eq!(second.representation_name(), "f32");
    let mut no_edges =
        NeighborGraph::declare(Axis::with_length(2).unwrap(), [] as [[u32; 2]; 0]).unwrap();
    no_edges.with_initializer(initialization::zeros()).unwrap();
    let no_edges = no_edges
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(no_edges.edge_count(), 0);
    for invalid in [vec![[1, 1]], vec![[1, 4]], vec![[1, 2], [2, 1]]] {
        assert_eq!(
            NeighborGraph::declare(Axis::with_length(3).unwrap(), invalid)
                .err()
                .unwrap()
                .kind(),
            ErrorKind::Indices
        );
    }
    drop((first, second, wide, no_edges, selected));
    assert_eq!(context.resident_bytes(), 0);
}

#[cfg(feature = "sparse")]
#[test]
fn spatial_snapshots_preserve_mixed_sparse_and_dense_authoritative_sources() {
    use staged_math::tensor::Storage;
    let context = ExecutionContext::cpu().unwrap();
    let component = Axis::with_labels(["x", "y"]).unwrap();
    let mut positions = Tensor::declare([Axis::with_length(3).unwrap(), component.clone()])
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    positions
        .with_initializer(vec![0_f32, 0., 0.5, 0.5, 3.5, 3.5])
        .unwrap();
    let positions = positions.with_storage(Storage::Sparse).unwrap();
    let mut minimum = Vector::declare(component.clone()).unwrap();
    minimum.with_initializer(initialization::zeros()).unwrap();
    let minimum = minimum.with_storage(Storage::Sparse).unwrap();
    let mut maximum = Vector::declare(component).unwrap();
    maximum
        .with_initializer(initialization::constant(staged_math::real!(4)))
        .unwrap();
    let state = (|| -> staged_math::Result<staged_math::structure::SpatialIndex> {
        let positions = &positions;
        let mut result = staged_math::structure::SpatialIndex::declare(
            positions.axes()[0].clone(),
            positions.axes()[1].clone(),
            &minimum,
            &maximum,
            &staged_math::real!(1),
        )?;
        result.with_initializer(positions)?;
        Ok(result)
    })()
    .unwrap()
    .prepare(&context)
    .and_then(|prepared| prepared.instantiate())
    .unwrap();
    let mut bytes = Vec::new();
    state
        .prepare_serialization_to(writer(&mut bytes))
        .unwrap()
        .execute()
        .unwrap();
    let length = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[16..16 + length]).unwrap();
    let storage = header["objects"]
        .as_array()
        .unwrap()
        .iter()
        .map(|object| object["storage"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(storage, ["sparse", "sparse", "dense", "dense"]);
    let restored = SpatialIndex::prepare_deserialization_from(reader(Cursor::new(bytes.clone())))
        .unwrap()
        .execute()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        restored.observe_positions().unwrap().storage(),
        Storage::Sparse
    );
    assert_eq!(
        restored.observe_candidate_pairs().unwrap(),
        [[Index::from(1), Index::from(2)]]
    );
    let mut rewritten = Vec::new();
    restored
        .prepare_serialization_to(writer(&mut rewritten))
        .unwrap()
        .execute()
        .unwrap();
    assert_eq!(rewritten, bytes);
    drop((state, restored));
    assert_eq!(context.resident_bytes(), 0);
}
