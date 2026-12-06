#![cfg(all(feature = "algorithms", feature = "structures", feature = "cpu"))]
use staged_math::{
    NewObject, WriteResultTo,
    algorithm::coordinates::LinearMap,
    execution::ExecutionContext,
    initialization,
    structure::CoordinateSpace,
    tensor::{Axis, Matrix},
};

#[test]
fn one_space_admits_an_endomorphism_with_distinct_local_matrix_arguments() {
    let space = CoordinateSpace::new(
        Axis::with_labels(["x", "y"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    );
    let mut matrix = Matrix::declare(
        space.coordinate_axis().with_name("row").unwrap(),
        space.coordinate_axis().with_name("column").unwrap(),
    )
    .unwrap();
    matrix
        .with_initializer(initialization::identity_matrix())
        .unwrap();
    let map = LinearMap::new(space.clone(), space.clone(), &matrix).unwrap();
    let vector = space.vector(initialization::ones()).unwrap();
    assert_eq!(
        (&map)
            .write_result_to(NewObject)
            .linear_transformation(&vector)
            .unwrap()
            .instantiate(&ExecutionContext::cpu().unwrap())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [1., 1.]
    );
}

#[test]
fn independent_maps_and_bases_share_no_mutable_owner_and_consuming_failures_restore_source() {
    use staged_math::algorithm::coordinates::Basis;
    let context = ExecutionContext::cpu().unwrap();
    let space = CoordinateSpace::new(
        Axis::with_labels(["x", "y"])
            .and_then(|declared_axis| declared_axis.with_name("coordinate"))
            .unwrap(),
    );
    let mut matrix = Matrix::declare(
        space.coordinate_axis().with_name("row").unwrap(),
        space.coordinate_axis().with_name("column").unwrap(),
    )
    .unwrap();
    matrix
        .with_initializer(initialization::identity_matrix())
        .unwrap();
    let map = LinearMap::new(space.clone(), space.clone(), &matrix).unwrap();
    let basis = Basis::from_linear_map(&map).unwrap();
    let map_copy = (&map)
        .write_result_to(NewObject)
        .independent_copy()
        .unwrap()
        .instantiate(&context)
        .unwrap();
    let basis_copy = (&basis)
        .write_result_to(NewObject)
        .independent_copy()
        .unwrap()
        .instantiate(&context)
        .unwrap();
    let basis_copy = (&basis_copy)
        .write_result_to(NewObject)
        .independent_copy()
        .unwrap();
    let vector = space
        .vector(initialization::ones())
        .unwrap()
        .instantiate(&context)
        .unwrap();
    assert_eq!(
        basis_copy
            .write_result_to(NewObject)
            .coordinates_in_basis(&vector)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [1., 1.]
    );
    let wrong = CoordinateSpace::new(
        Axis::with_labels(["u", "v"])
            .and_then(|declared_axis| declared_axis.with_name("coordinate"))
            .unwrap(),
    )
    .vector(initialization::ones())
    .unwrap()
    .instantiate(&context)
    .unwrap();
    let failure = map_copy
        .write_result_to(NewObject)
        .linear_transformation(&wrong)
        .err()
        .unwrap();
    let restored = failure.into_source();
    let independent = (&restored)
        .write_result_to(NewObject)
        .independent_copy()
        .unwrap();
    assert_eq!(
        independent
            .write_result_to(NewObject)
            .linear_transformation(&vector)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [1., 1.]
    );
}
