#![cfg(all(feature = "formulations", feature = "cpu"))]
//! Field topology is metadata; coupling, state, checkpointing and binding use the common engine.
use staged_math::{
    MathematicalOperations, NewObject,
    execution::{ExecutionContext, State, UpdatePlan},
    formulation::Field,
    initialization, real,
    structure::{CartesianLattice, CoordinateSpace},
    tensor::{Axis, Tensor},
};
fn topology() -> CartesianLattice {
    CartesianLattice::declare(
        [Axis::with_integer_indices(-1..=1)
            .and_then(|declared_axis| declared_axis.with_name("site"))
            .unwrap()],
        [true; 1],
    )
    .unwrap()
}

#[test]
fn fields_and_tensor_views_share_identity_and_coupled_updates_restore_exactly() {
    let context = ExecutionContext::cpu().unwrap();
    let mut density = Field::declare(topology(), []).unwrap();
    density
        .with_initializer(initialization::constant(real!(2)))
        .unwrap();
    let mut velocity = Field::declare(topology(), []).unwrap();
    velocity
        .with_initializer(initialization::constant(real!(3)))
        .unwrap();
    let density_update = (&velocity.values().clone())
        .field_assignment()
        .write_result_to(&mut density)
        .unwrap();
    let velocity_update = (&density.values().clone())
        .field_assignment()
        .write_result_to(&mut velocity)
        .unwrap();
    let prepared = State::declare()
        .include(&density)
        .include(&velocity)
        .include(density.values())
        .with_transition(UpdatePlan::simultaneous((density_update, velocity_update)))
        .prepare(&context)
        .unwrap();
    assert_eq!(context.resident_bytes(), 0);
    let mut first = prepared.instantiate().unwrap();
    let second = prepared.instantiate().unwrap();
    first.execute().unwrap();
    assert_eq!(
        first
            .observe(&density)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [3.; 3]
    );
    assert_eq!(
        first
            .observe(&velocity)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [2.; 3]
    );
    assert_eq!(
        second
            .observe(&density)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [2.; 3]
    );
    let checkpoint = first.checkpoint("coupled-fields:v1").unwrap();
    let mut restored = prepared
        .instantiate_from_checkpoint(&checkpoint, "coupled-fields:v1")
        .unwrap();
    first.execute().unwrap();
    restored.execute().unwrap();
    assert_eq!(
        first
            .observe(&density)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        restored
            .observe(&density)
            .unwrap()
            .native_values::<f32>()
            .unwrap()
    );
    let ready = density
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(ready.topology().site_count(), 3);
    assert_eq!(
        ready
            .try_clone_as::<f64>()
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        [2.; 3]
    );
    let independent = (&density)
        .independent_copy()
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        independent
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [2.; 3]
    );
}

#[test]
fn field_assignments_preserve_topology_and_failed_ready_destinations() {
    let context = ExecutionContext::cpu().unwrap();
    let mut field = Field::declare(topology(), []).unwrap();
    field
        .with_initializer(initialization::constant(real!(7)))
        .unwrap();
    let mut field = field
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut invalid = Tensor::declare([Axis::with_length(3)
        .and_then(|declared_axis| declared_axis.with_name("other"))
        .unwrap()])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    invalid.with_initializer(vec![1f32; 3]).unwrap();
    let invalid = invalid
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert!(
        (&invalid)
            .field_assignment()
            .write_result_to(&mut field)
            .is_err()
    );
    assert_eq!(
        field.observe().unwrap().native_values::<f32>().unwrap(),
        [7.; 3]
    );
    let mut wrong = Tensor::declare(topology().axes().to_vec())
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    wrong.with_initializer(vec![1f64; 3]).unwrap();
    let wrong = wrong
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert!(
        (&wrong)
            .field_assignment()
            .write_result_to(&mut field)
            .is_err()
    );
    assert_eq!(
        field.observe().unwrap().native_values::<f32>().unwrap(),
        [7.; 3]
    );
    assert!(
        Field::from_tensor(
            topology(),
            &Tensor::declare([Axis::with_length(3)
                .and_then(|declared_axis| declared_axis.with_name("other"))
                .unwrap()])
            .and_then(|mut declaration| {
                declaration.with_initializer(initialization::zeros())?;
                Ok(declaration)
            })
            .unwrap()
        )
        .is_err()
    );
}

#[test]
fn coordinate_spaces_keep_physical_component_labels_without_a_metric_assumption() {
    let axis = Axis::with_labels(["x", "y", "z"])
        .and_then(|declared_axis| declared_axis.with_name("component"))
        .unwrap();
    let space = CoordinateSpace::declare(axis.clone());
    assert_eq!(space.dimension(), 3);
    let vector = (|| -> staged_math::Result<staged_math::tensor::Vector> {
        let mut vector = staged_math::tensor::Vector::declare(space.coordinate_axis().clone())?;
        vector.with_initializer(initialization::constant(real!(2)))?;
        Ok(vector)
    })()
    .unwrap();
    assert_eq!(vector.component_axis(), &axis);
}

#[test]
fn field_copy_has_independent_values_and_assignment_preserves_ordered_index_sets() {
    let context = ExecutionContext::cpu().unwrap();
    let mut definition = Field::declare(topology(), []).unwrap();
    definition.with_initializer(initialization::ones()).unwrap();
    let first = definition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut second = (&first)
        .independent_copy()
        .write_result_to(NewObject)
        .unwrap();
    let mut update = Tensor::declare(topology().axes().to_vec()).unwrap();
    update
        .with_initializer(initialization::constant(real!(3)))
        .unwrap();
    let update = update
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&update)
        .field_assignment()
        .write_result_to(&mut second)
        .unwrap();
    assert_eq!(
        first.observe().unwrap().native_values::<f32>().unwrap(),
        [1.; 3]
    );
    assert_eq!(
        second.observe().unwrap().native_values::<f32>().unwrap(),
        [3.; 3]
    );
    let mut renamed = Tensor::declare([topology().axes()[0].with_name("other").unwrap()]).unwrap();
    renamed.with_initializer(initialization::zeros()).unwrap();
    assert!(Field::from_tensor(topology(), &renamed).is_ok());
    let renamed = renamed
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&renamed)
        .field_assignment()
        .write_result_to(&mut second)
        .unwrap();
    assert_eq!(
        second.observe().unwrap().native_values::<f32>().unwrap(),
        [0.; 3]
    );
    let mut incompatible = Tensor::declare([Axis::with_integer_indices(10..=12).unwrap()]).unwrap();
    incompatible
        .with_initializer(initialization::constant(real!(7)))
        .unwrap();
    assert!(Field::from_tensor(topology(), &incompatible).is_err());
    let incompatible = incompatible
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert!(
        (&incompatible)
            .field_assignment()
            .write_result_to(&mut second)
            .is_err()
    );
    assert_eq!(
        second.observe().unwrap().native_values::<f32>().unwrap(),
        [0.; 3]
    );
}

#[test]
fn vector_fields_keep_component_arguments_separate_from_lattice_dimensions() {
    let topology = topology();
    let mut values = Tensor::declare([
        topology.axes()[0].clone(),
        Axis::with_labels(["x", "y"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    ])
    .unwrap();
    values.with_initializer(initialization::ones()).unwrap();
    let field = Field::from_tensor(topology, &values).unwrap();
    assert_eq!(field.topology().axes().len(), 1);
    assert_eq!(field.values().axes().len(), 2);
    let ready = field
        .prepare(&ExecutionContext::cpu().unwrap())
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        ready.observe().unwrap().native_values::<f32>().unwrap(),
        [1.; 6]
    );
}
