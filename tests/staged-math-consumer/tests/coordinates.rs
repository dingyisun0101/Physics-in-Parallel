#![cfg(all(feature = "algorithms", feature = "structures", feature = "cpu"))]
//! Independent coordinate/frame examples distinguish forward maps, inverse coordinates and rank.
use staged_math::{
    MathematicalOperations, NewObject,
    execution::ExecutionContext,
    scalar::ComplexValue,
    structure::CoordinateSpace,
    tensor::{Axis, Matrix, Vector},
};
fn frames() -> (CoordinateSpace, CoordinateSpace) {
    (
        CoordinateSpace::declare(
            Axis::with_labels(["a", "b"])
                .and_then(|declared_axis| declared_axis.with_name("basis"))
                .unwrap(),
        ),
        CoordinateSpace::declare(
            Axis::with_labels(["x", "y"])
                .and_then(|declared_axis| declared_axis.with_name("world"))
                .unwrap(),
        ),
    )
}

#[test]
fn differently_labelled_frames_transform_and_recover_coordinates_in_each_real_precision() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {($($native:ty),*)=>{$({
        let (source,target)=frames();
        let mut matrix = Matrix::declare(target.coordinate_axis().clone(), source.coordinate_axis().clone()).unwrap().with_representation::<$native>().unwrap();
        matrix.with_initializer(vec![2 as $native,1 as $native,0 as $native,3 as $native]).unwrap();
        let map={ let mut coordinate_map = staged_math::algorithm::coordinates::LinearMap::declare(source.clone(), target.clone()).unwrap(); coordinate_map.with_initializer(&matrix).unwrap(); coordinate_map };let basis={ let map = &map; let mut basis = staged_math::algorithm::coordinates::Basis::declare(map.source_space().clone(), map.target_space().clone()).unwrap(); basis.with_initializer(map.coefficients()).unwrap(); basis };
        let coefficients=(|| -> staged_math::Result<staged_math::tensor::Vector> { let mut vector = staged_math::tensor::Vector::declare(source.coordinate_axis().clone())?.with_representation::<$native>()?; vector.with_initializer(vec![2 as $native,4 as $native])?; Ok(vector) })().unwrap();
        let transformed=(&map).linear_transformation(&coefficients).write_result_to(NewObject).unwrap();
        let basis_combination=(&basis).linear_combination(&coefficients).write_result_to(NewObject).unwrap();
        assert_eq!(transformed.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap().observe().unwrap().native_values::<$native>().unwrap(),[8 as $native,12 as $native]);
        assert_eq!(basis_combination.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap().observe().unwrap().native_values::<$native>().unwrap(),[8 as $native,12 as $native]);
        let recovered=(&basis).coordinates_in_basis(&transformed).write_result_to(NewObject).unwrap().prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
        for (&actual,expected) in recovered.observe().unwrap().native_values::<$native>().unwrap().iter().zip([2 as $native,4 as $native]) {assert!((actual-expected).abs()<64 as $native*<$native>::EPSILON);}
        let prepared=basis.prepare(&context).unwrap();let ready=prepared.instantiate().unwrap();assert_eq!(ready.diagnostics().unwrap().numerical_rank,Some(2));
        let coefficients=coefficients.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();let vector=(&ready).linear_combination(&coefficients).write_result_to(NewObject).unwrap();
        let recovered=(&ready).coordinates_in_basis(&vector).write_result_to(NewObject).unwrap();for (&actual,expected) in recovered.observe().unwrap().native_values::<$native>().unwrap().iter().zip([2 as $native,4 as $native]) {assert!((actual-expected).abs()<64 as $native*<$native>::EPSILON);}
        let mut independent=(&ready).linear_combination(&coefficients).write_result_to(NewObject).unwrap();
        assert_eq!(independent.component_axis(),target.coordinate_axis());
        independent.write_native_values(&[0 as $native;2]).unwrap();
        assert_eq!(coefficients.observe().unwrap().native_values::<$native>().unwrap(),[2 as $native,4 as $native]);
        let mut destination=(|| -> staged_math::Result<staged_math::tensor::Vector> { let mut vector = staged_math::tensor::Vector::declare(source.coordinate_axis().clone())?.with_representation::<$native>()?; vector.with_initializer(vec![0 as $native;2])?; Ok(vector) })().unwrap().prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
        (&ready).coordinates_in_basis(&vector).write_result_to(&mut destination).unwrap();assert_eq!(destination.observe().unwrap().native_values::<$native>().unwrap(),recovered.observe().unwrap().native_values::<$native>().unwrap());
        assert_eq!(ready.try_clone_as::<f64>().unwrap().generating_map().source_space(),&source);
    })*};}
    check!(f32, f64);
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn complex_bases_use_field_arithmetic_and_preserve_ambient_component_names() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {($($component:ty),*)=>{$(
        let (source,target)=frames();let c=|re,im|ComplexValue::<$component>::new(re,im);
        let mut matrix = Matrix::declare(target.coordinate_axis().clone(), source.coordinate_axis().clone()).unwrap().with_representation::<ComplexValue<$component>>().unwrap();
        matrix.with_initializer(vec![c(1.,1.),c(2.,0.),c(0.,0.),c(1.,-1.)]).unwrap();
        let map={ let mut coordinate_map = staged_math::algorithm::coordinates::LinearMap::declare(source.clone(), target.clone()).unwrap(); coordinate_map.with_initializer(&matrix).unwrap(); coordinate_map };let basis={ let map = &map; let mut basis = staged_math::algorithm::coordinates::Basis::declare(map.source_space().clone(), map.target_space().clone()).unwrap(); basis.with_initializer(map.coefficients()).unwrap(); basis }.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
        let original=vec![c(1.,-1.),c(2.,1.)];let coordinates=(|| -> staged_math::Result<staged_math::tensor::Vector> { let mut vector = staged_math::tensor::Vector::declare(source.coordinate_axis().clone())?.with_representation::<ComplexValue<$component>>()?; vector.with_initializer(original.clone())?; Ok(vector) })().unwrap().prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();let physical=(&basis).linear_combination(&coordinates).write_result_to(NewObject).unwrap();
        assert_eq!(physical.component_axis(),target.coordinate_axis());assert_eq!(physical.observe().unwrap().native_values::<ComplexValue<$component>>().unwrap(),[c(6.,2.),c(3.,-1.)]);
        let recovered=(&basis).coordinates_in_basis(&physical).write_result_to(NewObject).unwrap();
        for (&actual,expected) in recovered.observe().unwrap().native_values::<ComplexValue<$component>>().unwrap().iter().zip(original) {assert!((actual-expected).norm()<128 as $component*<$component>::EPSILON);}
    )*};}
    check!(f32, f64);
}

#[test]
fn singular_bases_wrong_coordinate_sets_and_fixed_precision_conflicts_report_errors() {
    let context = ExecutionContext::cpu().unwrap();
    let (source, target) = frames();
    let mut matrix = Matrix::declare(
        target.coordinate_axis().clone(),
        source.coordinate_axis().clone(),
    )
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    matrix.with_initializer(vec![1f64, 2., 2., 4.]).unwrap();
    let map = {
        let mut coordinate_map =
            staged_math::algorithm::coordinates::LinearMap::declare(source.clone(), target.clone())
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
    let coefficients = (|| -> staged_math::Result<staged_math::tensor::Vector> {
        let mut vector = staged_math::tensor::Vector::declare(source.coordinate_axis().clone())?;
        vector.with_initializer(vec![1f64, 1.])?;
        Ok(vector)
    })()
    .unwrap();
    assert!(
        basis
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .is_err()
    );
    assert!(
        (&basis)
            .linear_combination(&coefficients)
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .is_err()
    );
    let mut wrong = Vector::declare(
        Axis::with_labels(["u", "v"])
            .and_then(|declared_axis| declared_axis.with_name("another-frame"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    wrong.with_initializer(vec![1f64, 1.]).unwrap();
    assert!(
        (&map)
            .linear_transformation(&wrong)
            .write_result_to(NewObject)
            .is_err()
    );
    let different = (|| -> staged_math::Result<staged_math::tensor::Vector> {
        let mut vector = staged_math::tensor::Vector::declare(source.coordinate_axis().clone())?;
        vector.with_initializer(vec![1f32, 1.])?;
        Ok(vector)
    })()
    .unwrap();
    assert!(
        (&map)
            .linear_transformation(&different)
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&context)
            .is_err()
    );
    assert_eq!(context.resident_bytes(), 0);
}
