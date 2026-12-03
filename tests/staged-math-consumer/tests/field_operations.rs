#![cfg(all(feature = "formulations", feature = "cpu"))]
use staged_math::{
    NewObject, ThisObject, WriteResultTo,
    domain::{Axis, Complex, Real},
    execution::{ExecutionContext, ObjectCollection, UpdatePlan},
    formulation::Field,
    initialization::constant,
    real,
    scalar::ComplexValue,
    structure::CartesianLattice,
};

fn lattice(periodic: bool) -> CartesianLattice {
    CartesianLattice::new([Axis::with_length(3).unwrap()], [periodic]).unwrap()
}

#[test]
fn pointwise_fields_keep_lattice_component_axes_and_native_precision() {
    let context = ExecutionContext::cpu().unwrap();
    let density = Field::on_lattice(lattice(true))
        .with_component_axes([Axis::with_labels(["x", "y"]).unwrap()])
        .with_initializer(constant(real!(1.25)))
        .unwrap();
    let scale = real!(2);
    let scaled = (&density)
        .write_result_to(NewObject)
        .scalar_multiplication(&scale)
        .unwrap();
    assert_eq!(scaled.topology().periodic_axes(), &[true]);
    assert_eq!(scaled.values().axes(), density.values().axes());
    let scaled = scaled.initialize(&context).unwrap();
    assert_eq!(
        scaled.observe().unwrap().native_values::<f32>().unwrap(),
        &[2.5; 6]
    );

    let ready = density.initialize(&context).unwrap();
    let scale = scale.initialize(&context).unwrap();
    let scaled = ready
        .write_result_to(NewObject)
        .scalar_multiplication(&scale)
        .unwrap();
    assert_eq!(
        scaled.observe().unwrap().native_values::<f32>().unwrap(),
        &[2.5; 6]
    );
    assert_eq!(scaled.topology().periodic_axes(), &[true]);
}

#[test]
fn deferred_field_updates_share_the_tensor_owner_and_execute_once() {
    let context = ExecutionContext::cpu().unwrap();
    let mut density = Field::on_lattice(lattice(false))
        .with_initializer(constant(real!(2)))
        .unwrap();
    let addition = Field::on_lattice(lattice(false))
        .with_initializer(constant(real!(3)))
        .unwrap();
    let update = (&mut density)
        .write_result_to(ThisObject)
        .field_addition(&addition)
        .unwrap();
    let mut run = ObjectCollection::new()
        .include(&density)
        .include(density.values())
        .with_transition(UpdatePlan::ordered((update,)))
        .initialize(&context)
        .unwrap();
    assert_eq!(
        run.observe(&density)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[2.; 3]
    );
    run.execute().unwrap();
    assert_eq!(
        run.observe(density.values())
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[5.; 3]
    );
}

#[test]
fn same_axes_with_different_periodicity_cannot_be_combined_or_written() {
    let context = ExecutionContext::cpu().unwrap();
    let periodic = Field::on_lattice(lattice(true))
        .with_initializer(constant(real!(2)))
        .unwrap();
    let bounded = Field::on_lattice(lattice(false))
        .with_initializer(constant(real!(3)))
        .unwrap();
    assert!(
        (&periodic)
            .write_result_to(NewObject)
            .field_addition(&bounded)
            .is_err()
    );
    assert_eq!(context.resident_bytes(), 0);

    let periodic = periodic.initialize(&context).unwrap();
    let mut bounded = bounded.initialize(&context).unwrap();
    assert!(
        (&periodic)
            .write_result_to(&mut bounded)
            .negation()
            .is_err()
    );
    assert_eq!(
        bounded.observe().unwrap().native_values::<f32>().unwrap(),
        &[3.; 3]
    );
}

#[test]
fn supplied_and_consuming_ready_operations_are_transactional() {
    let context = ExecutionContext::cpu().unwrap();
    let source = Field::on_lattice(lattice(true))
        .with_initializer(constant(real!(2)))
        .unwrap()
        .initialize(&context)
        .unwrap();
    let addition = Field::on_lattice(lattice(true))
        .with_initializer(constant(real!(3)))
        .unwrap()
        .initialize(&context)
        .unwrap();
    let mut destination = Field::on_lattice(lattice(true))
        .with_initializer(constant(real!(7)))
        .unwrap()
        .initialize(&context)
        .unwrap();
    (&source)
        .write_result_to(&mut destination)
        .field_addition(&addition)
        .unwrap();
    assert_eq!(
        destination
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[5.; 3]
    );

    let zero = real!(0).initialize(&context).unwrap();
    let failure = destination
        .write_result_to(NewObject)
        .scalar_division(&zero)
        .err()
        .unwrap();
    let recovered = failure.into_source();
    assert_eq!(
        recovered.observe().unwrap().native_values::<f32>().unwrap(),
        &[5.; 3]
    );
}

#[test]
fn explicit_codomain_changes_values_and_retains_the_lattice() {
    let context = ExecutionContext::cpu().unwrap();
    let negative = Field::on_lattice(lattice(true))
        .with_initializer(constant(real!(-4)))
        .unwrap();
    let root = (&negative)
        .write_result_to(NewObject.codomain::<Complex>())
        .square_root()
        .unwrap();
    let root = root.initialize(&context).unwrap();
    let values = root.observe().unwrap();
    assert_eq!(
        values.native_values::<ComplexValue<f32>>().unwrap(),
        &[ComplexValue::new(0., 2.); 3]
    );
    let magnitude = (&root)
        .write_result_to(NewObject.codomain::<Real>())
        .squared_magnitude()
        .unwrap();
    assert_eq!(
        magnitude.observe().unwrap().native_values::<f32>().unwrap(),
        &[4.; 3]
    );
    assert_eq!(magnitude.topology().periodic_axes(), &[true]);
}

#[test]
fn optional_local_axis_names_do_not_change_field_domains_or_shared_tensor_identity() {
    use staged_math::tensor::{Axis, Tensor};
    let context = ExecutionContext::cpu().unwrap();
    let site = Axis::with_length(2).unwrap();
    let components = Axis::with_labels(["x", "y"]).unwrap();
    let values = Tensor::on_axes([
        site.with_name("point").unwrap(),
        components.with_name("component").unwrap(),
    ])
    .with_initializer(constant(real!(3)))
    .unwrap();
    let topology = CartesianLattice::new([site.with_name("site").unwrap()], [true]).unwrap();
    let associated = Field::from_tensor(topology, &values).unwrap();
    let other = Field::on_lattice(
        CartesianLattice::new([site.with_name("cell").unwrap()], [true]).unwrap(),
    )
    .with_component_axes([components.with_name("direction").unwrap()])
    .with_initializer(constant(real!(2)))
    .unwrap();
    let shared = ObjectCollection::new()
        .include(&associated)
        .include(&values)
        .prepare(&context)
        .unwrap();
    assert_eq!(shared.binding_report().outputs.len(), 1);
    let sum = (&associated)
        .write_result_to(NewObject)
        .field_addition(&other)
        .unwrap()
        .initialize(&context)
        .unwrap();
    assert_eq!(
        sum.observe().unwrap().native_values::<f32>().unwrap(),
        &[5.; 4]
    );
    let source = associated.initialize(&context).unwrap();
    let mut destination = other.initialize(&context).unwrap();
    (&source)
        .write_result_to(&mut destination)
        .negation()
        .unwrap();
    assert_eq!(
        destination
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[-3.; 4]
    );
    #[cfg(feature = "serde")]
    {
        let mut bytes = Vec::new();
        source
            .prepare_serialization_to(staged_math::serialization::writer(&mut bytes))
            .unwrap()
            .execute()
            .unwrap();
        let restored = Field::prepare_deserialization_from(staged_math::serialization::reader(
            std::io::Cursor::new(bytes),
        ))
        .unwrap()
        .execute()
        .unwrap()
        .initialize(&context)
        .unwrap();
        assert_eq!(restored.topology().axes()[0].name(), Some("site"));
        assert_eq!(restored.values().axes()[0].name(), Some("point"));
        assert_eq!(
            restored.observe().unwrap().native_values::<f32>().unwrap(),
            &[3.; 4]
        );
    }
    let different_indices =
        CartesianLattice::new([Axis::with_integer_indices(0..=1).unwrap()], [true]).unwrap();
    assert_eq!(
        Field::from_tensor(different_indices, &values)
            .err()
            .unwrap()
            .kind(),
        staged_math::ErrorKind::Indices
    );
}

#[cfg(feature = "sparse")]
#[test]
fn field_storage_and_late_preparation_use_the_single_tensor_binding() {
    use staged_math::{input, tensor::Storage};
    let context = ExecutionContext::cpu().unwrap();
    let declaration = Field::on_lattice(lattice(false))
        .declare()
        .unwrap()
        .with_storage(Storage::Sparse)
        .unwrap();
    let prepared = declaration
        .prepare_from(input::native_values(vec![0_f32, 2., 0.]), &context)
        .unwrap();
    assert_eq!(context.resident_bytes(), 0);
    let source = prepared.initialize().unwrap();
    assert_eq!(source.storage(), Storage::Sparse);
    let result = (&source).write_result_to(NewObject).negation().unwrap();
    assert_eq!(result.storage(), Storage::Sparse);
    assert_eq!(
        result.observe().unwrap().native_values::<f32>().unwrap(),
        &[0., -2., 0.]
    );
}
