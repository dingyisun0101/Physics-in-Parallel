#![cfg(all(feature = "algorithms", feature = "structures", feature = "cpu"))]
//! Independent coordinate/frame examples distinguish forward maps, inverse coordinates and rank.
use staged_math::{
    NewObject, WriteResultTo,
    algorithm::coordinates::{Basis, LinearMap},
    execution::ExecutionContext,
    input,
    scalar::ComplexValue,
    structure::CoordinateSpace,
    tensor::{Axis, Matrix, Vector},
};
fn frames() -> (CoordinateSpace, CoordinateSpace) {
    (
        CoordinateSpace::new(
            Axis::with_labels(["a", "b"])
                .and_then(|declared_axis| declared_axis.with_name("basis"))
                .unwrap(),
        ),
        CoordinateSpace::new(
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
        let mut matrix = Matrix::declare(target.coordinate_axis().clone(), source.coordinate_axis().clone()).unwrap();
        matrix.with_initializer(input::native_values(vec![2 as $native,1 as $native,0 as $native,3 as $native])).unwrap();
        let map=LinearMap::new(source.clone(),target.clone(),&matrix).unwrap();let basis=Basis::from_linear_map(&map).unwrap();
        let coefficients=source.vector(input::native_values(vec![2 as $native,4 as $native])).unwrap();
        let transformed=(&map).write_result_to(NewObject).linear_transformation(&coefficients).unwrap();
        let basis_combination=(&basis).write_result_to(NewObject).linear_combination(&coefficients).unwrap();
        assert_eq!(transformed.materialize(&context).unwrap().observe().unwrap().native_values::<$native>().unwrap(),[8 as $native,12 as $native]);
        assert_eq!(basis_combination.materialize(&context).unwrap().observe().unwrap().native_values::<$native>().unwrap(),[8 as $native,12 as $native]);
        let recovered=(&basis).write_result_to(NewObject).coordinates_in_basis(&transformed).unwrap().materialize(&context).unwrap();
        for (&actual,expected) in recovered.observe().unwrap().native_values::<$native>().unwrap().iter().zip([2 as $native,4 as $native]) {assert!((actual-expected).abs()<64 as $native*<$native>::EPSILON);}
        let prepared=basis.prepare(&context).unwrap();let ready=prepared.materialize().unwrap();assert_eq!(ready.diagnostics().unwrap().numerical_rank,Some(2));
        let coefficients=coefficients.materialize(&context).unwrap();let vector=(&ready).write_result_to(NewObject).linear_combination(&coefficients).unwrap();
        let recovered=(&ready).write_result_to(NewObject).coordinates_in_basis(&vector).unwrap();for (&actual,expected) in recovered.observe().unwrap().native_values::<$native>().unwrap().iter().zip([2 as $native,4 as $native]) {assert!((actual-expected).abs()<64 as $native*<$native>::EPSILON);}
        let mut independent=(&ready).write_result_to(NewObject).linear_combination(&coefficients).unwrap();
        assert_eq!(independent.component_axis(),target.coordinate_axis());
        independent.write_native_values(&[0 as $native;2]).unwrap();
        assert_eq!(coefficients.observe().unwrap().native_values::<$native>().unwrap(),[2 as $native,4 as $native]);
        let mut destination=source.vector(input::native_values(vec![0 as $native;2])).unwrap().materialize(&context).unwrap();
        (&ready).write_result_to(&mut destination).coordinates_in_basis(&vector).unwrap();assert_eq!(destination.observe().unwrap().native_values::<$native>().unwrap(),recovered.observe().unwrap().native_values::<$native>().unwrap());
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
        let mut matrix = Matrix::declare(target.coordinate_axis().clone(), source.coordinate_axis().clone()).unwrap();
        matrix.with_initializer(input::native_values(vec![c(1.,1.),c(2.,0.),c(0.,0.),c(1.,-1.)])).unwrap();
        let map=LinearMap::new(source.clone(),target.clone(),&matrix).unwrap();let basis=Basis::from_linear_map(&map).unwrap().materialize(&context).unwrap();
        let original=vec![c(1.,-1.),c(2.,1.)];let coordinates=source.vector(input::native_values(original.clone())).unwrap().materialize(&context).unwrap();let physical=(&basis).write_result_to(NewObject).linear_combination(&coordinates).unwrap();
        assert_eq!(physical.component_axis(),target.coordinate_axis());assert_eq!(physical.observe().unwrap().native_values::<ComplexValue<$component>>().unwrap(),[c(6.,2.),c(3.,-1.)]);
        let recovered=(&basis).write_result_to(NewObject).coordinates_in_basis(&physical).unwrap();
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
    .unwrap();
    matrix
        .with_initializer(input::native_values(vec![1f64, 2., 2., 4.]))
        .unwrap();
    let map = LinearMap::new(source.clone(), target.clone(), &matrix).unwrap();
    let basis = Basis::from_linear_map(&map).unwrap();
    let coefficients = source.vector(input::native_values(vec![1f64, 1.])).unwrap();
    assert!(basis.materialize(&context).is_err());
    assert!(
        (&basis)
            .write_result_to(NewObject)
            .linear_combination(&coefficients)
            .unwrap()
            .materialize(&context)
            .is_err()
    );
    let mut wrong = Vector::declare(
        Axis::with_labels(["u", "v"])
            .and_then(|declared_axis| declared_axis.with_name("another-frame"))
            .unwrap(),
    )
    .unwrap();
    wrong
        .with_initializer(input::native_values(vec![1f64, 1.]))
        .unwrap();
    assert!(
        (&map)
            .write_result_to(NewObject)
            .linear_transformation(&wrong)
            .is_err()
    );
    let different = source.vector(input::native_values(vec![1f32, 1.])).unwrap();
    assert!(
        (&map)
            .write_result_to(NewObject)
            .linear_transformation(&different)
            .unwrap()
            .prepare(&context)
            .is_err()
    );
    assert_eq!(context.resident_bytes(), 0);
}
