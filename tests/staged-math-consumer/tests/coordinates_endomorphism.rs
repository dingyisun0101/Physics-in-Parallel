#![cfg(all(feature = "algorithms", feature = "structures", feature = "cpu"))]
use staged_math::{
    NewObject, WriteResultTo,
    algorithm::coordinates::CoordinateMap,
    domain::Real,
    execution::ExecutionContext,
    initialization,
    structure::CoordinateSpace,
    tensor::{Axis, Matrix},
};

#[test]
fn one_space_admits_an_endomorphism_with_distinct_local_matrix_arguments() {
    let space = CoordinateSpace::new(Axis::with_labels("component", ["x", "y"]).unwrap());
    let matrix = Matrix::<Real>::from_initializer(
        space.coordinate_axis().renamed("row").unwrap(),
        space.coordinate_axis().renamed("column").unwrap(),
        initialization::identity_matrix(),
    )
    .unwrap();
    let map = CoordinateMap::new(space.clone(), space.clone(), &matrix).unwrap();
    let vector = space.vector(initialization::ones()).unwrap();
    assert_eq!(
        (&map)
            .write_result_to(NewObject)
            .coordinate_transformation(&vector)
            .unwrap()
            .initialize(&ExecutionContext::cpu().unwrap())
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
    let space = CoordinateSpace::new(Axis::with_labels("coordinate", ["x", "y"]).unwrap());
    let matrix = Matrix::<Real>::from_initializer(
        space.coordinate_axis().renamed("row").unwrap(),
        space.coordinate_axis().renamed("column").unwrap(),
        initialization::identity_matrix(),
    )
    .unwrap();
    let map = CoordinateMap::new(space.clone(), space.clone(), &matrix).unwrap();
    let basis = Basis::from_coordinate_map(&map).unwrap();
    let map_copy = (&map)
        .write_result_to(NewObject)
        .independent_copy()
        .unwrap()
        .initialize(&context)
        .unwrap();
    let basis_copy = (&basis)
        .write_result_to(NewObject)
        .independent_copy()
        .unwrap()
        .initialize(&context)
        .unwrap();
    let basis_copy = (&basis_copy)
        .write_result_to(NewObject)
        .independent_copy()
        .unwrap();
    let vector = space
        .vector::<Real>(initialization::ones())
        .unwrap()
        .initialize(&context)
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
    let wrong = CoordinateSpace::new(Axis::with_labels("coordinate", ["u", "v"]).unwrap())
        .vector::<Real>(initialization::ones())
        .unwrap()
        .initialize(&context)
        .unwrap();
    let failure = map_copy
        .write_result_to(NewObject)
        .coordinate_transformation(&wrong)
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
            .coordinate_transformation(&vector)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [1., 1.]
    );
}
