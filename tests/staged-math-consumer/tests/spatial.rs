#![cfg(all(feature = "structures", feature = "cpu"))]
//! Independent distance coverage, frozen primitive order and composite initialization checks.
use staged_math::{
    domain::Index,
    execution::{CpuResources, ExecutionContext},
    initialization, real,
    scalar::Scalar,
    structure::NativeSpatialIndex,
    tensor::{Axis, Tensor, Vector},
};
#[cfg(feature = "performance")]
use std::collections::HashSet;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[cfg(feature = "performance")]
#[test]
fn native_cells_preserve_pip_candidate_order_and_cover_every_near_pair() {
    macro_rules! check {($($native:ty),*)=>{$(
        for dimension in [1usize,2,3,12] {
            let count=21;let minimum=vec![0 as $native;dimension];let maximum=vec![4 as $native;dimension];let width=0.7 as $native;
            let positions=(0..count*dimension).map(|entry|((entry*17%53) as $native-4 as $native)/11 as $native).collect::<Vec<_>>();
            let mut current=NativeSpatialIndex::new(&minimum,&maximum,width).unwrap();current.rebuild(&positions,count).unwrap();
            let mut reference=physics_in_parallel::advanced::NeighborList::new(&minimum,&maximum,width).unwrap();reference.rebuild(&positions,count).unwrap();
            let pairs=current.collect_candidate_pairs();assert_eq!(pairs,reference.collect_pair_candidates());let unique=pairs.iter().copied().collect::<HashSet<_>>();assert_eq!(unique.len(),pairs.len());assert!(pairs.iter().all(|&(left,right)|left<right && right<count));
            for left in 0..count {for right in left+1..count {
                let squared=(0..dimension).map(|axis| {let difference=positions[left*dimension+axis] as f64-positions[right*dimension+axis] as f64;difference*difference}).sum::<f64>();
                if squared<=(width as f64)*(width as f64) {assert!(unique.contains(&(left,right)),"missed a pair within the cell width");}
            }}
            assert_eq!(current.dimension(),dimension);assert_eq!(current.point_count(),count);
            let before=current.collect_candidate_pairs();let mut invalid=positions.clone();invalid[0]=<$native>::NAN;assert!(current.rebuild(&invalid,count).is_err());assert_eq!(current.collect_candidate_pairs(),before);
            assert!(current.rebuild(&positions[..1],count).is_err());assert_eq!(current.collect_candidate_pairs(),before);
        }
    )*};}
    check!(f32, f64);
}

fn axes(count: usize) -> [Axis; 2] {
    [
        Axis::with_integer_indices(-1..=(count as i128 - 2))
            .and_then(|declared_axis| declared_axis.with_name("point"))
            .unwrap(),
        Axis::with_labels(["x", "y"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    ]
}

#[test]
fn deferred_spatial_inputs_bind_and_initialize_once_with_mathematical_pair_labels() {
    let context = ExecutionContext::cpu().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&calls);
    let axes = axes(3);
    let mut positions = Tensor::declare(axes.clone())
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    positions
        .with_initializer(vec![0f32, 0., 0.5, 0.5, 3.5, 3.5])
        .unwrap();
    let mut minimum = Vector::declare(axes[1].clone()).unwrap();
    minimum.with_initializer(initialization::zeros()).unwrap();
    let mut maximum = Vector::declare(axes[1].clone()).unwrap();
    maximum
        .with_initializer(initialization::constant(real!(4)))
        .unwrap();
    let mut width = Scalar::declare()
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    width
        .with_initializer(initialization::generated_native(move |_| {
            counted.fetch_add(1, Ordering::SeqCst);
            Ok(1f32)
        }))
        .unwrap();
    let definition = {
        let positions = &positions;
        let mut spatial_index = staged_math::structure::SpatialIndex::declare(
            positions.axes()[0].clone(),
            positions.axes()[1].clone(),
            &minimum,
            &maximum,
            &width,
        )
        .unwrap();
        spatial_index.with_initializer(positions).unwrap();
        spatial_index
    };
    let prepared = definition.prepare(&context).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(context.resident_bytes(), 0);
    let first = prepared.instantiate().unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(first.representation_name(), "f32");
    assert_eq!(
        first.observe_candidate_pairs().unwrap(),
        [[Index::from(-1), Index::from(0)]]
    );
    let second = prepared.instantiate().unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(
        second.observe_candidate_pairs().unwrap(),
        first.observe_candidate_pairs().unwrap()
    );
    let copy = staged_math::MathematicalOperations::independent_copy(&first)
        .write_result_to(staged_math::NewObject)
        .unwrap();
    assert_eq!(copy.representation_name(), "f32");
    assert_eq!(
        copy.observe_candidate_pairs().unwrap(),
        first.observe_candidate_pairs().unwrap()
    );
    drop(copy);
    let widened = first.try_clone_as::<f64>().unwrap();
    assert_eq!(widened.representation_name(), "f64");
    assert_eq!(
        widened
            .observe_positions()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        [0., 0., 0.5, 0.5, 3.5, 3.5]
    );
    assert_eq!(
        widened.observe_candidate_pairs().unwrap(),
        first.observe_candidate_pairs().unwrap()
    );
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    drop(widened);
    drop(second);
    drop(first);
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn precision_conflicts_invalid_geometry_empty_points_and_admission_are_explicit() {
    let context = ExecutionContext::cpu().unwrap();
    let axes = axes(3);
    let mut positions = Tensor::declare(axes.clone())
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    positions.with_initializer(vec![0f32; 6]).unwrap();
    let mut minimum = Vector::declare(axes[1].clone()).unwrap();
    minimum.with_initializer(initialization::zeros()).unwrap();
    let mut maximum = Vector::declare(axes[1].clone()).unwrap();
    maximum.with_initializer(initialization::ones()).unwrap();
    let mut double = Scalar::declare()
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    double.with_initializer(1f64).unwrap();
    assert!(
        (|| -> staged_math::Result<staged_math::structure::SpatialIndex> {
            let positions = &positions;
            let mut result = staged_math::structure::SpatialIndex::declare(
                positions.axes()[0].clone(),
                positions.axes()[1].clone(),
                &minimum,
                &maximum,
                &double,
            )?;
            result.with_initializer(positions)?;
            Ok(result)
        })()
        .unwrap()
        .prepare(&context)
        .is_err()
    );
    assert!(
        (|| -> staged_math::Result<staged_math::structure::SpatialIndex> {
            let positions = &positions;
            let mut result = staged_math::structure::SpatialIndex::declare(
                positions.axes()[0].clone(),
                positions.axes()[1].clone(),
                &minimum,
                &minimum,
                &real!(1),
            )?;
            result.with_initializer(positions)?;
            Ok(result)
        })()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .is_err()
    );
    assert_eq!(context.resident_bytes(), 0);
    let empty_axes = [
        Axis::with_length(0)
            .and_then(|declared_axis| declared_axis.with_name("point"))
            .unwrap(),
        axes[1].clone(),
    ];
    let mut empty = Tensor::declare(empty_axes).unwrap();
    empty.with_initializer(initialization::zeros()).unwrap();
    let empty = (|| -> staged_math::Result<staged_math::structure::SpatialIndex> {
        let positions = &empty;
        let mut result = staged_math::structure::SpatialIndex::declare(
            positions.axes()[0].clone(),
            positions.axes()[1].clone(),
            &minimum,
            &maximum,
            &real!(1),
        )?;
        result.with_initializer(positions)?;
        Ok(result)
    })()
    .unwrap()
    .prepare(&context)
    .and_then(|prepared| prepared.instantiate())
    .unwrap();
    assert!(empty.observe_candidate_pairs().unwrap().is_empty());
    drop(empty);
    let small = ExecutionContext::builder()
        .cpu_resources(CpuResources::process().unwrap().with_memory_limit(64))
        .build()
        .unwrap();
    assert!(
        (|| -> staged_math::Result<staged_math::structure::SpatialIndex> {
            let positions = &positions;
            let mut result = staged_math::structure::SpatialIndex::declare(
                positions.axes()[0].clone(),
                positions.axes()[1].clone(),
                &minimum,
                &maximum,
                &real!(1),
            )?;
            result.with_initializer(positions)?;
            Ok(result)
        })()
        .unwrap()
        .prepare(&small)
        .and_then(|prepared| prepared.instantiate())
        .is_err()
    );
    assert_eq!(small.resident_bytes(), 0);
    assert!(NativeSpatialIndex::<f64>::new(&[0.], &[1.], 0.).is_err());
    assert!(NativeSpatialIndex::<f32>::new(&[], &[], 1.).is_err());
    assert!(NativeSpatialIndex::<f64>::new(&[0.], &[f64::MAX], f64::MIN_POSITIVE).is_err());
}
