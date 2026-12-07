#![cfg(all(feature = "formulations", feature = "cpu"))]
use staged_math::{
    MathematicalOperations, NewObject, ThisObject,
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
    let mut density =
        Field::declare(lattice(true), [Axis::with_labels(["x", "y"]).unwrap()]).unwrap();
    density.with_initializer(constant(real!(1.25))).unwrap();
    let mut scale = staged_math::scalar::Scalar::declare().unwrap();
    scale.with_initializer(real!(2)).unwrap();
    let scaled = (&density)
        .scalar_multiplication(&scale)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(scaled.topology().periodic_axes(), &[true]);
    assert_eq!(scaled.values().axes(), density.values().axes());
    let scaled = scaled
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        scaled.observe().unwrap().native_values::<f32>().unwrap(),
        &[2.5; 6]
    );

    let ready = density
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let scale = scale
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let scaled = ready
        .scalar_multiplication(&scale)
        .write_result_to(NewObject)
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
    let mut density = Field::declare(lattice(false), []).unwrap();
    density.with_initializer(constant(real!(2))).unwrap();
    let mut addition = Field::declare(lattice(false), []).unwrap();
    addition.with_initializer(constant(real!(3))).unwrap();
    let update = (&mut density)
        .field_addition(&addition)
        .write_result_to(ThisObject)
        .unwrap();
    let mut run = ObjectCollection::new()
        .include(&density)
        .include(density.values())
        .with_transition(UpdatePlan::ordered((update,)))
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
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
    let mut periodic = Field::declare(lattice(true), []).unwrap();
    periodic.with_initializer(constant(real!(2))).unwrap();
    let mut bounded = Field::declare(lattice(false), []).unwrap();
    bounded.with_initializer(constant(real!(3))).unwrap();
    assert!(
        (&periodic)
            .field_addition(&bounded)
            .write_result_to(NewObject)
            .is_err()
    );
    assert_eq!(context.resident_bytes(), 0);

    let periodic = periodic
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut bounded = bounded
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert!(
        (&periodic)
            .negation()
            .write_result_to(&mut bounded)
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
    let mut source = Field::declare(lattice(true), []).unwrap();
    source.with_initializer(constant(real!(2))).unwrap();
    let source = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut addition = Field::declare(lattice(true), []).unwrap();
    addition.with_initializer(constant(real!(3))).unwrap();
    let addition = addition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut destination = Field::declare(lattice(true), []).unwrap();
    destination.with_initializer(constant(real!(7))).unwrap();
    let mut destination = destination
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&source)
        .field_addition(&addition)
        .write_result_to(&mut destination)
        .unwrap();
    assert_eq!(
        destination
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[5.; 3]
    );

    let mut zero = staged_math::scalar::Scalar::declare().unwrap();
    zero.with_initializer(real!(0)).unwrap();
    let zero = zero
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let failure = destination
        .scalar_division(&zero)
        .write_result_to(NewObject)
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
    let mut negative = Field::declare(lattice(true), []).unwrap();
    negative.with_initializer(constant(real!(-4))).unwrap();
    let root = (&negative)
        .square_root()
        .write_result_to(NewObject.codomain::<Complex>())
        .unwrap();
    let root = root
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let values = root.observe().unwrap();
    assert_eq!(
        values.native_values::<ComplexValue<f32>>().unwrap(),
        &[ComplexValue::new(0., 2.); 3]
    );
    let magnitude = (&root)
        .squared_magnitude()
        .write_result_to(NewObject.codomain::<Real>())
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
    let mut values = Tensor::declare([
        site.with_name("point").unwrap(),
        components.with_name("component").unwrap(),
    ])
    .unwrap();
    values.with_initializer(constant(real!(3))).unwrap();
    let topology = CartesianLattice::new([site.with_name("site").unwrap()], [true]).unwrap();
    let associated = Field::from_tensor(topology, &values).unwrap();
    let mut other = Field::declare(
        CartesianLattice::new([site.with_name("cell").unwrap()], [true]).unwrap(),
        [components.with_name("direction").unwrap()],
    )
    .unwrap();
    other.with_initializer(constant(real!(2))).unwrap();
    let shared = ObjectCollection::new()
        .include(&associated)
        .include(&values)
        .prepare(&context)
        .unwrap();
    assert_eq!(shared.binding_report().outputs.len(), 1);
    let sum = (&associated)
        .field_addition(&other)
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        sum.observe().unwrap().native_values::<f32>().unwrap(),
        &[5.; 4]
    );
    let source = associated
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut destination = other
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&source)
        .negation()
        .write_result_to(&mut destination)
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
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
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
    use staged_math::tensor::Storage;
    let context = ExecutionContext::cpu().unwrap();
    let declaration = Field::declare(lattice(false), [])
        .unwrap()
        .with_storage(Storage::Sparse)
        .unwrap();
    let prepared = declaration
        .prepare_from(vec![0_f32, 2., 0.], &context)
        .unwrap();
    assert_eq!(context.resident_bytes(), 0);
    let source = prepared.instantiate().unwrap();
    assert_eq!(source.storage(), Storage::Sparse);
    let result = (&source).negation().write_result_to(NewObject).unwrap();
    assert_eq!(result.storage(), Storage::Sparse);
    assert_eq!(
        result.observe().unwrap().native_values::<f32>().unwrap(),
        &[0., -2., 0.]
    );
}
