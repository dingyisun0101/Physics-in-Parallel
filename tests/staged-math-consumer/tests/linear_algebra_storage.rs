#![cfg(all(feature = "algorithms", feature = "sparse", feature = "serde"))]
//! Sparse and mixed-storage contracts, including explicit working arrays and exact reloads.
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject,
    algorithm::{Factorization, FactorizationAlgorithm, PivotedLu},
    execution::{ExecutionContext, ObjectCollection},
    initialization,
    scalar::{ComplexValue, Representation},
    serialization::{reader, writer},
    tensor::{Axis, Matrix, Storage, Vector},
};
use std::io::Cursor;
fn identity<R: Representation>(storage: Storage) -> Matrix {
    Matrix::declare(Axis::with_length(3).unwrap(), Axis::with_length(3).unwrap())
        .and_then(|mut declaration| {
            declaration.with_initializer(initialization::identity_matrix())?;
            Ok(declaration)
        })
        .unwrap()
        .with_representation::<R>()
        .unwrap()
        .with_storage(storage)
        .unwrap()
}
fn round_trip<A: FactorizationAlgorithm, R: Representation>(
    recipe: Factorization<A>,
    context: &ExecutionContext,
) {
    assert!(matches!(recipe.prepare(context),Err(error) if error.kind()==ErrorKind::Workspace));
    assert_eq!(context.resident_bytes(), 0);
    let recipe = recipe.with_dense_workspace().unwrap();
    let prepared = recipe.prepare(context).unwrap();
    let report = prepared.binding_report();
    assert_eq!(report.objects[report.outputs[0]].storage, "sparse");
    let requirement = report
        .objects
        .iter()
        .find_map(|object| object.working_storage.as_ref())
        .unwrap();
    assert!(requirement.explicit_choice_required && requirement.explicit_choice_supplied);
    assert!(requirement.retained_bytes > 0 && requirement.temporary_bytes > 0);
    assert_eq!(context.resident_bytes(), 0);
    let state = prepared.instantiate().unwrap();
    let mut bytes = Vec::new();
    state
        .prepare_serialization_to(writer(&mut bytes))
        .unwrap()
        .execute()
        .unwrap();
    // Runtime workspace permission is supplied anew; the canonical operator stays sparse.
    let loaded =
        Factorization::<A>::prepare_deserialization_from(reader(Cursor::new(bytes.clone())))
            .unwrap()
            .execute()
            .unwrap()
            .with_dense_workspace()
            .unwrap()
            .with_representation::<R>()
            .unwrap();
    let reloaded = loaded.prepare(context).unwrap();
    assert_eq!(
        reloaded.binding_report().objects[reloaded.binding_report().outputs[0]].storage,
        "sparse"
    );
    let loaded = reloaded.instantiate().unwrap();
    assert_eq!(
        state.diagnostics().unwrap().algorithm,
        loaded.diagnostics().unwrap().algorithm
    );
    let mut saved = Vec::new();
    loaded
        .prepare_serialization_to(writer(&mut saved))
        .unwrap()
        .execute()
        .unwrap();
    assert_eq!(saved, bytes);
    drop(loaded);
    drop(state);
    assert_eq!(context.resident_bytes(), 0);
}
#[test]
fn every_factorization_covers_sparse_fields_and_reports_admitted_workspace() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! algorithm {($matrix:ident,$context:ident,$kind:ty;$($operation:ident),*)=>{$(round_trip::<_, $kind>((&$matrix).$operation().write_result_to(NewObject).unwrap(),&$context);)*};}
    macro_rules! precision {($kind:ty)=>{{
        let matrix=identity::<$kind>(Storage::Sparse);
        algorithm!(matrix,context,$kind;lu_factorization,qr_factorization,cholesky_factorization,singular_value_decomposition,hermitian_eigendecomposition,schur_decomposition);
    }};}
    precision!(f32);
    precision!(f64);
    precision!(ComplexValue<f32>);
    precision!(ComplexValue<f64>);
    let matrix = identity::<f32>(Storage::Sparse);
    round_trip::<_, ComplexValue<f32>>(
        (&matrix)
            .eigendecomposition()
            .write_result_to(NewObject.codomain::<staged_math::domain::Complex>())
            .unwrap(),
        &context,
    );
    let matrix = identity::<f64>(Storage::Sparse);
    round_trip::<_, ComplexValue<f64>>(
        (&matrix)
            .eigendecomposition()
            .write_result_to(NewObject.codomain::<staged_math::domain::Complex>())
            .unwrap(),
        &context,
    );
}
#[test]
fn direct_and_shared_solves_accept_mixed_storage_and_preserve_sparse_destinations() {
    let context = ExecutionContext::cpu().unwrap();
    for operator_storage in [Storage::Dense, Storage::Sparse] {
        for rhs_storage in [Storage::Dense, Storage::Sparse] {
            let operator = identity::<f64>(operator_storage);
            let mut right = Vector::declare(Axis::with_length(3).unwrap())
                .unwrap()
                .with_representation::<f64>()
                .unwrap();
            right.with_initializer(vec![1., 0., 3.]).unwrap();
            let right = right.with_storage(rhs_storage).unwrap();
            let mut destination = Vector::declare(Axis::with_length(3).unwrap()).unwrap();
            destination
                .with_initializer(initialization::zeros())
                .unwrap();
            let mut destination = destination
                .with_representation::<f64>()
                .unwrap()
                .with_storage(Storage::Sparse)
                .unwrap();
            let update = (&operator)
                .linear_solve(&right)
                .with_dense_workspace()
                .write_result_to(&mut destination)
                .unwrap();
            let prepared = update.prepare(&context).unwrap();
            let mut run = prepared.instantiate().unwrap();
            run.execute().unwrap();
            let result = run.observe().unwrap();
            assert_eq!(result.native_values::<f64>().unwrap(), &[1., 0., 3.]);
            drop(run);
            let factors = (&operator)
                .lu_factorization()
                .with_dense_workspace()
                .write_result_to(NewObject)
                .unwrap();
            let result = (&factors)
                .linear_solve(&right)
                .write_result_to(NewObject)
                .unwrap();
            let run = ObjectCollection::new()
                .include(&result)
                .prepare(&context)
                .unwrap()
                .instantiate()
                .unwrap();
            assert_eq!(
                run.observe(&result)
                    .unwrap()
                    .native_values::<f64>()
                    .unwrap(),
                &[1., 0., 3.]
            );
            drop(run);
            let operator = operator
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let right = right
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let mut destination = destination
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            (&operator)
                .linear_solve(&right)
                .with_dense_workspace()
                .write_result_to(&mut destination)
                .unwrap();
            assert_eq!(destination.storage(), Storage::Sparse);
            assert_eq!(
                destination
                    .observe()
                    .unwrap()
                    .native_values::<f64>()
                    .unwrap(),
                &[1., 0., 3.]
            );
            let factors = (&operator)
                .lu_factorization()
                .with_dense_workspace()
                .write_result_to(NewObject)
                .unwrap();
            let result = (&factors)
                .linear_solve(&right)
                .write_result_to(NewObject)
                .unwrap();
            assert_eq!(
                result.observe().unwrap().native_values::<f64>().unwrap(),
                &[1., 0., 3.]
            );
        }
        assert_eq!(context.resident_bytes(), 0);
    }
}
#[test]
fn sparse_triangular_solve_uses_native_storage_and_reports_invalid_structure() {
    let context = ExecutionContext::cpu().unwrap();
    let mut operator =
        Matrix::declare(Axis::with_length(3).unwrap(), Axis::with_length(3).unwrap())
            .unwrap()
            .with_representation::<f64>()
            .unwrap();
    operator
        .with_initializer(vec![2., 0., 0., 1., 2., 0., 0., 1., 2.])
        .unwrap();
    let operator = operator.with_storage(Storage::Sparse).unwrap();
    let mut right = Vector::declare(Axis::with_length(3).unwrap())
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    right.with_initializer(vec![2., 3., 3.]).unwrap();
    let right = right.with_storage(Storage::Sparse).unwrap();
    let solution = (&operator)
        .lower_triangular_solve(&right)
        .write_result_to(NewObject)
        .unwrap();
    let prepared = solution.prepare(&context).unwrap();
    assert!(
        prepared
            .binding_report()
            .objects
            .iter()
            .all(|object| object.working_storage.is_none())
    );
    assert_eq!(
        prepared
            .instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[1., 1., 1.]
    );
    let bad = (&operator)
        .upper_triangular_solve(&right)
        .write_result_to(NewObject)
        .unwrap();
    assert!(
        matches!(bad.prepare(&context).and_then(|prepared| prepared.instantiate()),Err(error) if error.kind()==ErrorKind::Domain)
    );
    assert_eq!(context.resident_bytes(), 0);
}
#[test]
fn ready_sparse_factor_errors_preserve_sources_and_report_workspace_before_filling() {
    let context = ExecutionContext::cpu().unwrap();
    let matrix = identity::<f32>(Storage::Sparse)
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert!(
        matches!((&matrix).lu_factorization().write_result_to(NewObject),Err(error) if error.kind()==ErrorKind::Workspace)
    );
    assert_eq!(matrix.storage(), Storage::Sparse);
    let state = (&matrix)
        .lu_factorization()
        .with_dense_workspace()
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(state.diagnostics().unwrap().numerical_rank, Some(3));
    let _type_check: Factorization<PivotedLu> = identity::<f32>(Storage::Sparse)
        .lu_factorization()
        .with_dense_workspace()
        .write_result_to(NewObject)
        .unwrap();
}
#[test]
fn sparse_factor_components_and_explicit_sparse_results_match_dense_arithmetic() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! compare {
        ($operator:ident,$sparse:ident,$kind:ty,$factorization:ident;$($component:ident),+) => {{
            let dense=(&$operator).$factorization().write_result_to(NewObject).unwrap();
            let sparse=(&$sparse).$factorization().with_dense_workspace().write_result_to(NewObject).unwrap();
            let ready=sparse.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
            $(
                let expected=(&dense).$component().write_result_to(NewObject).unwrap().prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap().observe().unwrap();
                let sparse_output=(&sparse).$component().write_result_to(NewObject).unwrap().with_storage(Storage::Sparse).unwrap().prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
                assert_eq!(sparse_output.storage(),Storage::Sparse);
                assert_eq!(sparse_output.observe().unwrap().native_values::<$kind>().unwrap(),expected.native_values::<$kind>().unwrap());
                let ready_output=(&ready).$component().write_result_to(NewObject).unwrap().observe().unwrap();
                assert_eq!(ready_output.native_values::<$kind>().unwrap(),expected.native_values::<$kind>().unwrap());
            )+
        }};
    }
    macro_rules! precision {($kind:ty)=>{{
        use staged_math::scalar::ScalarArithmetic;
        let one=<$kind>::multiplicative_identity();let two=one.addition(one).unwrap();let three=two.addition(one).unwrap();let four=two.addition(two).unwrap();
        let mut operator = Matrix::declare(Axis::with_length(2).unwrap(), Axis::with_length(2).unwrap()).unwrap().with_representation::<$kind>().unwrap();
        operator.with_initializer(vec![four,one,one,three]).unwrap();
        let sparse=operator.clone().with_storage(Storage::Sparse).unwrap();
        compare!(operator,sparse,$kind,lu_factorization;lower_triangular_factor,upper_triangular_factor,row_permutation,column_permutation);
        compare!(operator,sparse,$kind,qr_factorization;orthonormal_column_factor,upper_triangular_factor,column_permutation);
        compare!(operator,sparse,$kind,cholesky_factorization;lower_triangular_factor);
        compare!(operator,sparse,$kind,singular_value_decomposition;left_singular_vectors,right_singular_vectors_adjoint);
        compare!(operator,sparse,$kind,hermitian_eigendecomposition;eigenvectors);
        compare!(operator,sparse,$kind,schur_decomposition;schur_vectors,schur_form);
    }};}
    precision!(f32);
    precision!(f64);
    precision!(ComplexValue<f32>);
    precision!(ComplexValue<f64>);
    assert_eq!(context.resident_bytes(), 0);
}
#[test]
fn dense_workspace_admission_fails_without_publishing_partial_factors() {
    use staged_math::execution::CpuResources;
    let context = ExecutionContext::cpu_with_resources(
        CpuResources::process().unwrap().with_memory_limit(100),
        None,
    )
    .unwrap();
    let operator = identity::<f64>(Storage::Sparse);
    let recipe = (&operator)
        .lu_factorization()
        .with_dense_workspace()
        .write_result_to(NewObject)
        .unwrap();
    let prepared = recipe.prepare(&context).unwrap();
    assert_eq!(context.resident_bytes(), 0);
    assert!(matches!(prepared.instantiate(),Err(error) if error.kind()==ErrorKind::Execution));
    assert_eq!(context.resident_bytes(), 0);
}
#[cfg(feature = "structures")]
#[test]
fn sparse_basis_validation_reports_workspace_and_preserves_generating_storage() {
    use staged_math::structure::CoordinateSpace;
    let context = ExecutionContext::cpu().unwrap();
    let space = CoordinateSpace::new(Axis::with_length(3).unwrap());
    let operator = identity::<f64>(Storage::Sparse);
    let map = {
        let mut coordinate_map =
            staged_math::algorithm::coordinates::LinearMap::declare(space.clone(), space.clone())
                .unwrap();
        coordinate_map.with_initializer(&operator).unwrap();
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
    assert!(matches!(basis.prepare(&context),Err(error) if error.kind()==ErrorKind::Workspace));
    let basis = basis.with_dense_workspace().unwrap();
    let prepared = basis.prepare(&context).unwrap();
    assert!(
        prepared
            .binding_report()
            .objects
            .iter()
            .any(|object| object.working_storage.is_some())
    );
    let state = prepared.instantiate().unwrap();
    assert_eq!(
        state.generating_map().coefficients().storage(),
        Storage::Sparse
    );
    let vector = (|| -> staged_math::Result<staged_math::tensor::Vector> {
        let mut vector = staged_math::tensor::Vector::declare(space.coordinate_axis().clone())?;
        vector.with_initializer(vec![1., 2., 3.])?;
        Ok(vector)
    })()
    .unwrap();
    let coordinates = (&basis)
        .coordinates_in_basis(&vector)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        coordinates
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[1., 2., 3.]
    );
    let copy = (&state)
        .independent_copy()
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        copy.generating_map().coefficients().storage(),
        Storage::Sparse
    );
    drop(copy);
    drop(state);
    assert_eq!(context.resident_bytes(), 0);
}
