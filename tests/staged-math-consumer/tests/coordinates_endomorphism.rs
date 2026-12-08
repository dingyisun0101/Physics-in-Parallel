#![cfg(all(feature = "algorithms", feature = "structures", feature = "cpu"))]
use staged_math::{
    MathematicalOperations, NewObject,
    execution::ExecutionContext,
    initialization,
    structure::CoordinateSpace,
    tensor::{Axis, Matrix},
};

#[test]
fn one_space_admits_an_endomorphism_with_distinct_local_matrix_arguments() {
    let space = CoordinateSpace::declare(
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
    let map = {
        let mut coordinate_map =
            staged_math::algorithm::coordinates::LinearMap::declare(space.clone(), space.clone())
                .unwrap();
        coordinate_map.with_initializer(&matrix).unwrap();
        coordinate_map
    };
    let vector = (|| -> staged_math::Result<staged_math::tensor::Vector> {
        let mut vector = staged_math::tensor::Vector::declare(space.coordinate_axis().clone())?;
        vector.with_initializer(initialization::ones())?;
        Ok(vector)
    })()
    .unwrap();
    assert_eq!(
        (&map)
            .linear_transformation(&vector)
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&ExecutionContext::cpu().unwrap())
            .and_then(|prepared| prepared.instantiate())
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
    let context = ExecutionContext::cpu().unwrap();
    let space = CoordinateSpace::declare(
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
    let map = {
        let mut coordinate_map =
            staged_math::algorithm::coordinates::LinearMap::declare(space.clone(), space.clone())
                .unwrap();
        coordinate_map.with_initializer(&matrix).unwrap();
        coordinate_map
    };
    let basis = {
        let map = &map;
        let mut basis = staged_math::algorithm::coordinates::Basis::declare(
            map.source_space().clone(),
            map.target_space().clone(),
        )
        .unwrap();
        basis.with_initializer(map.coefficients()).unwrap();
        basis
    };
    let map_copy = (&map)
        .independent_copy()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let basis_copy = (&basis)
        .independent_copy()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let basis_copy = (&basis_copy)
        .independent_copy()
        .write_result_to(NewObject)
        .unwrap();
    let mut vector = staged_math::tensor::Vector::declare(space.coordinate_axis().clone()).unwrap();
    vector.with_initializer(initialization::ones()).unwrap();
    let vector = vector
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        basis_copy
            .coordinates_in_basis(&vector)
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [1., 1.]
    );
    let mut wrong = staged_math::tensor::Vector::declare(
        Axis::with_labels(["u", "v"])
            .unwrap()
            .with_name("coordinate")
            .unwrap(),
    )
    .unwrap();
    wrong.with_initializer(initialization::ones()).unwrap();
    let wrong = wrong
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let failure = map_copy
        .linear_transformation(&wrong)
        .write_result_to(NewObject)
        .err()
        .unwrap();
    let restored = failure.into_source();
    let independent = (&restored)
        .independent_copy()
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        independent
            .linear_transformation(&vector)
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [1., 1.]
    );
}
