#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject, ThisObject,
    domain::Real,
    execution::{ExecutionContext, ObjectCollection, UpdatePlan},
    initialization,
    scalar::{ComplexValue, IntegerBounds, Scalar},
    tensor::{Axis, Matrix, Selection, Tensor, Vector},
};

#[test]
fn constant_assignment_preserves_every_native_type_and_all_three_destination_forms() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($kind:ty,$zero:expr,$one:expr) => {{
            let mut definition = Tensor::declare([Axis::with_length(3)
                .and_then(|declared_axis| declared_axis.with_name("entry"))
                .unwrap()])
            .unwrap()
            .with_representation::<$kind>()
            .unwrap();
            definition.with_initializer(vec![$zero; 3]).unwrap();
            let mut source = definition
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let mut scalar = Scalar::declare()
                .unwrap()
                .with_representation::<$kind>()
                .unwrap();
            scalar.with_initializer($one).unwrap();
            let scalar = scalar
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let independent = (&source)
                .constant_assignment(&scalar)
                .write_result_to(NewObject)
                .unwrap();
            assert_eq!(
                source.observe().unwrap().native_values::<$kind>().unwrap(),
                &[$zero; 3]
            );
            assert_eq!(
                independent
                    .observe()
                    .unwrap()
                    .native_values::<$kind>()
                    .unwrap(),
                &[$one; 3]
            );
            let mut destination = source.try_clone().unwrap();
            (&source)
                .constant_assignment(&scalar)
                .write_result_to(&mut destination)
                .unwrap();
            assert_eq!(
                destination
                    .observe()
                    .unwrap()
                    .native_values::<$kind>()
                    .unwrap(),
                &[$one; 3]
            );
            (&mut source)
                .constant_assignment(&scalar)
                .write_result_to(ThisObject)
                .unwrap();
            assert_eq!(
                source.observe().unwrap().native_values::<$kind>().unwrap(),
                &[$one; 3]
            );
            let consumed = source
                .constant_assignment(&scalar)
                .write_result_to(NewObject)
                .unwrap();
            assert_eq!(
                consumed
                    .observe()
                    .unwrap()
                    .native_values::<$kind>()
                    .unwrap(),
                &[$one; 3]
            );
            drop((consumed, independent, destination, scalar));
            assert_eq!(context.resident_bytes(), 0);
        }};
    }
    check!(i8, 0_i8, 7_i8);
    check!(i16, 0_i16, 7_i16);
    check!(i32, 0_i32, 7_i32);
    check!(i64, 0_i64, 7_i64);
    check!(i128, 0_i128, i128::MAX);
    check!(isize, 0_isize, 7_isize);
    check!(u8, 0_u8, 7_u8);
    check!(u16, 0_u16, 7_u16);
    check!(u32, 0_u32, 7_u32);
    check!(u64, 0_u64, 7_u64);
    check!(u128, 0_u128, u128::MAX);
    check!(usize, 0_usize, 7_usize);
    check!(f32, 0_f32, 7_f32);
    check!(f64, 0_f64, 7_f64);
    check!(bool, false, true);
    check!(
        ComplexValue<f32>,
        ComplexValue::new(0_f32, 0.),
        ComplexValue::new(3_f32, 4.)
    );
    check!(
        ComplexValue<f64>,
        ComplexValue::new(0_f64, 0.),
        ComplexValue::new(3_f64, 4.)
    );
}

#[test]
fn per_vector_scaling_covers_all_numeric_types_without_broadcasting() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($kind:ty,$zero:expr,$one:expr,$two:expr,$three:expr,$four:expr) => {{
            let mut matrix = Matrix::declare(
                Axis::with_integer_indices(-1..=0)
                    .and_then(|declared_axis| declared_axis.with_name("particle"))
                    .unwrap(),
                Axis::with_labels(["x", "y", "z"])
                    .and_then(|declared_axis| declared_axis.with_name("component"))
                    .unwrap(),
            )
            .unwrap()
            .with_representation::<$kind>()
            .unwrap();
            matrix
                .with_initializer(vec![$one, $zero, $two, $zero, $three, $zero])
                .unwrap();
            let matrix = matrix
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let mut scales = Vector::declare(
                Axis::with_integer_indices(-1..=0)
                    .and_then(|declared_axis| declared_axis.with_name("scale"))
                    .unwrap(),
            )
            .unwrap()
            .with_representation::<$kind>()
            .unwrap();
            scales.with_initializer(vec![$two, $zero]).unwrap();
            let scales = scales
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let result = (&matrix)
                .axis_scalar_multiplication("component", &scales)
                .write_result_to(NewObject)
                .unwrap();
            assert_eq!(
                result.observe().unwrap().native_values::<$kind>().unwrap(),
                &[$two, $zero, $four, $zero, $zero, $zero]
            );
            let mut destination = matrix.try_clone().unwrap();
            (&matrix)
                .axis_scalar_multiplication("component", &scales)
                .write_result_to(&mut destination)
                .unwrap();
            assert_eq!(
                destination
                    .observe()
                    .unwrap()
                    .native_values::<$kind>()
                    .unwrap(),
                &[$two, $zero, $four, $zero, $zero, $zero]
            );
        }};
    }
    check!(i8, 0_i8, 1_i8, 2_i8, 3_i8, 4_i8);
    check!(i16, 0_i16, 1_i16, 2_i16, 3_i16, 4_i16);
    check!(i32, 0_i32, 1_i32, 2_i32, 3_i32, 4_i32);
    check!(i64, 0_i64, 1_i64, 2_i64, 3_i64, 4_i64);
    check!(i128, 0_i128, 1_i128, 2_i128, 3_i128, 4_i128);
    check!(isize, 0_isize, 1_isize, 2_isize, 3_isize, 4_isize);
    check!(u8, 0_u8, 1_u8, 2_u8, 3_u8, 4_u8);
    check!(u16, 0_u16, 1_u16, 2_u16, 3_u16, 4_u16);
    check!(u32, 0_u32, 1_u32, 2_u32, 3_u32, 4_u32);
    check!(u64, 0_u64, 1_u64, 2_u64, 3_u64, 4_u64);
    check!(u128, 0_u128, 1_u128, 2_u128, 3_u128, 4_u128);
    check!(usize, 0_usize, 1_usize, 2_usize, 3_usize, 4_usize);
    check!(f32, 0_f32, 1_f32, 2_f32, 3_f32, 4_f32);
    check!(f64, 0_f64, 1_f64, 2_f64, 3_f64, 4_f64);
    check!(
        ComplexValue<f32>,
        ComplexValue::new(0_f32, 0.),
        ComplexValue::new(1_f32, 0.),
        ComplexValue::new(2_f32, 0.),
        ComplexValue::new(3_f32, 0.),
        ComplexValue::new(4_f32, 0.)
    );
    check!(
        ComplexValue<f64>,
        ComplexValue::new(0_f64, 0.),
        ComplexValue::new(1_f64, 0.),
        ComplexValue::new(2_f64, 0.),
        ComplexValue::new(3_f64, 0.),
        ComplexValue::new(4_f64, 0.)
    );
}

#[test]
fn a_middle_component_axis_and_reversed_views_preserve_the_scaling_coordinates() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([
        Axis::with_integer_indices(-1..=0)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_labels(["x", "y", "z"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("sample"))
            .unwrap(),
    ])
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    source
        .with_initializer((1..=12).map(f64::from).collect::<Vec<_>>())
        .unwrap();
    let mut scales = Tensor::declare([source.axes()[0].clone(), source.axes()[2].clone()])
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    scales.with_initializer(vec![2_f64, 3., 4., 5.]).unwrap();
    let product = (&source)
        .axis_scalar_multiplication("component", &scales)
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        product.observe().unwrap().native_values::<f64>().unwrap(),
        &[2., 6., 6., 12., 10., 18., 28., 40., 36., 50., 44., 60.]
    );
    let reversed = source
        .view(
            Selection::new()
                .select_progression("sample", 2, -1, 2)
                .unwrap(),
        )
        .unwrap();
    let reversed_scales = scales
        .view(
            Selection::new()
                .select_progression("sample", 2, -1, 2)
                .unwrap(),
        )
        .unwrap();
    let result = (&reversed)
        .axis_scalar_multiplication("component", &reversed_scales)
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        result.observe().unwrap().native_values::<f64>().unwrap(),
        &[6., 2., 12., 6., 18., 10., 40., 28., 50., 36., 60., 44.]
    );
}

#[test]
fn retained_fill_then_scaling_binds_future_requirements_once_and_reads_in_order() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("particle"))
            .unwrap(),
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    ])
    .unwrap();
    source.with_initializer(initialization::zeros()).unwrap();
    let mut source = source
        .with_integer_bounds(IntegerBounds::inclusive(0..=100).unwrap())
        .unwrap();
    let fill = (&mut source)
        .constant_assignment(&staged_math::integer!(3))
        .write_result_to(ThisObject)
        .unwrap();
    let mut scales = Tensor::declare([source.axes()[0].clone()])
        .unwrap()
        .with_representation::<u8>()
        .unwrap();
    scales.with_initializer(vec![2_u8, 5]).unwrap();
    let scale = (&mut source)
        .axis_scalar_multiplication("component", &scales)
        .write_result_to(ThisObject)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&source)
        .with_transition(UpdatePlan::ordered((fill, scale)))
        .prepare(&context)
        .unwrap();
    assert_eq!(prepared.representation_of(&source).unwrap(), "u8");
    let mut state = prepared.instantiate().unwrap();
    state.execute().unwrap();
    assert_eq!(
        state
            .observe(&source)
            .unwrap()
            .native_values::<u8>()
            .unwrap(),
        &[6, 6, 6, 15, 15, 15]
    );
    state.execute().unwrap();
    assert_eq!(
        state
            .observe(&source)
            .unwrap()
            .native_values::<u8>()
            .unwrap(),
        &[6, 6, 6, 15, 15, 15]
    );
}

#[test]
fn assignment_errors_preserve_values_and_selected_filling_changes_only_its_region() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([Axis::with_length(4)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    source.with_initializer(vec![1_f32, 2., 3., 4.]).unwrap();
    let mut source = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut wrong = Scalar::declare()
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    wrong.with_initializer(7_f64).unwrap();
    let wrong = wrong
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&mut source)
            .constant_assignment(&wrong)
            .write_result_to(ThisObject)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Representation
    );
    let mut value = staged_math::scalar::Scalar::declare().unwrap();
    value.with_initializer(staged_math::real!(9)).unwrap();
    let value = value
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&mut source
        .view_mut(
            Selection::new()
                .select_progression("entry", 4, -2, 2)
                .unwrap(),
        )
        .unwrap())
        .constant_assignment(&value)
        .write_result_to(ThisObject)
        .unwrap();
    assert_eq!(
        source.observe().unwrap().native_values::<f32>().unwrap(),
        &[1., 9., 3., 9.]
    );
}

#[test]
fn frobenius_metrics_are_distinct_from_operator_norm_and_preserve_component_precision() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($native:ty,$real:ty,$values:expr) => {{
            let mut matrix = Matrix::declare(
                Axis::with_length(2)
                    .and_then(|declared_axis| declared_axis.with_name("row"))
                    .unwrap(),
                Axis::with_length(2)
                    .and_then(|declared_axis| declared_axis.with_name("column"))
                    .unwrap(),
            )
            .unwrap()
            .with_representation::<$native>()
            .unwrap();
            matrix.with_initializer($values).unwrap();
            let matrix = matrix
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let norm = (&matrix)
                .frobenius_norm()
                .write_result_to(NewObject.codomain::<Real>())
                .unwrap();
            let actual = norm.observe().unwrap().native_value::<$real>().unwrap();
            assert!((actual - 13.).abs() <= 16. * <$real>::EPSILON * 13.);
            let squared = (&matrix)
                .squared_frobenius_norm()
                .write_result_to(NewObject.codomain::<Real>())
                .unwrap();
            assert!(
                (squared.observe().unwrap().native_value::<$real>().unwrap() - 169.).abs()
                    <= 16. * <$real>::EPSILON * 169.
            );
            let mut destination = Scalar::declare()
                .unwrap()
                .with_representation::<$real>()
                .unwrap();
            destination.with_initializer(0 as $real).unwrap();
            let mut destination = destination
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            (&matrix)
                .frobenius_norm()
                .write_result_to(&mut destination)
                .unwrap();
            assert_eq!(
                destination
                    .observe()
                    .unwrap()
                    .native_value::<$real>()
                    .unwrap(),
                actual
            );
            let normalized = (&matrix)
                .frobenius_normalization()
                .write_result_to(NewObject)
                .unwrap();
            let unit = (&normalized)
                .frobenius_norm()
                .write_result_to(NewObject.codomain::<Real>())
                .unwrap()
                .observe()
                .unwrap()
                .native_value::<$real>()
                .unwrap();
            assert!((unit - 1.).abs() <= 16. * <$real>::EPSILON);
            let consumed = matrix
                .frobenius_norm()
                .write_result_to(NewObject.codomain::<Real>())
                .unwrap();
            assert_eq!(
                consumed.representation_name(),
                std::any::type_name::<$real>()
            );
        }};
    }
    check!(f32, f32, vec![3_f32, 4., 0., 12.]);
    check!(f64, f64, vec![3_f64, 4., 0., 12.]);
    check!(
        ComplexValue<f32>,
        f32,
        vec![
            ComplexValue::new(3_f32, 4.),
            ComplexValue::new(0., 0.),
            ComplexValue::new(0., 0.),
            ComplexValue::new(0., 12.)
        ]
    );
    check!(
        ComplexValue<f64>,
        f64,
        vec![
            ComplexValue::new(3_f64, 4.),
            ComplexValue::new(0., 0.),
            ComplexValue::new(0., 0.),
            ComplexValue::new(0., 12.)
        ]
    );
    let mut diagonal = Matrix::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    diagonal.with_initializer(vec![3_f64, 0., 0., 4.]).unwrap();
    let diagonal = diagonal
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&diagonal)
            .frobenius_norm()
            .write_result_to(NewObject.codomain::<Real>())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        5.
    );
}

#[test]
fn integer_real_destinations_bind_directly_without_an_f32_intermediate() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Scalar::declare()
        .unwrap()
        .with_representation::<u128>()
        .unwrap();
    source.with_initializer(u128::MAX).unwrap();
    let source = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut magnitude = Scalar::declare()
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    magnitude.with_initializer(0_f64).unwrap();
    let mut magnitude = magnitude
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&source)
            .absolute_value()
            .write_result_to(NewObject.codomain::<Real>())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Overflow
    );
    (&source)
        .absolute_value()
        .write_result_to(&mut magnitude)
        .unwrap();
    assert_eq!(
        magnitude.observe().unwrap().native_value::<f64>().unwrap(),
        u128::MAX as f64
    );
    let mut vector = Vector::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<u128>()
    .unwrap();
    vector.with_initializer(vec![u128::MAX, 0]).unwrap();
    let vector = vector
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&vector)
        .euclidean_norm()
        .write_result_to(&mut magnitude)
        .unwrap();
    assert_eq!(
        magnitude.observe().unwrap().native_value::<f64>().unwrap(),
        u128::MAX as f64
    );
    let mut matrix = Matrix::declare(
        Axis::with_length(1)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<u128>()
    .unwrap();
    matrix.with_initializer(vec![u128::MAX, 0]).unwrap();
    let matrix = matrix
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&matrix)
        .frobenius_norm()
        .write_result_to(&mut magnitude)
        .unwrap();
    assert_eq!(
        magnitude.observe().unwrap().native_value::<f64>().unwrap(),
        u128::MAX as f64
    );
    let mut entries = Matrix::declare(matrix.axes()[0].clone(), matrix.axes()[1].clone())
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    entries.with_initializer(vec![0_f64; 2]).unwrap();
    let mut entries = entries
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&matrix)
        .absolute_value()
        .write_result_to(&mut entries)
        .unwrap();
    assert_eq!(
        entries.observe().unwrap().native_values::<f64>().unwrap(),
        &[u128::MAX as f64, 0.]
    );
}

#[test]
fn existing_field_precision_is_never_changed_to_fit_a_metric_destination() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Vector::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    source.with_initializer(vec![3_f64, 4.]).unwrap();
    let source = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut destination = staged_math::scalar::Scalar::declare().unwrap();
    destination.with_initializer(staged_math::real!(7)).unwrap();
    let mut destination = destination
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&source)
            .euclidean_norm()
            .write_result_to(&mut destination)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Representation
    );
    assert_eq!(
        destination
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        7.
    );
}

#[test]
fn deferred_real_destinations_and_consumed_errors_preserve_declared_bindings() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Vector::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<i16>()
    .unwrap();
    source.with_initializer(vec![3_i16, 4]).unwrap();
    let mut destination = Scalar::declare()
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    destination.with_initializer(0_f64).unwrap();
    let update = (&source)
        .euclidean_norm()
        .write_result_to(&mut destination)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&source)
        .include(&destination)
        .with_transition(UpdatePlan::ordered((update,)))
        .prepare(&context)
        .unwrap();
    let mut state = prepared.instantiate().unwrap();
    state.execute().unwrap();
    assert_eq!(
        state
            .observe(&destination)
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        5.
    );
    let mut empty = Vector::declare(
        Axis::with_length(0)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap();
    empty.with_initializer(initialization::zeros()).unwrap();
    let empty = empty
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let failure = empty
        .maximum_absolute_magnitude()
        .write_result_to(NewObject.codomain::<Real>())
        .err()
        .unwrap();
    assert_eq!(failure.error().kind(), ErrorKind::Domain);
    assert!(failure.into_source().component_axis().is_empty());
}

#[cfg(feature = "sparse")]
#[test]
fn sparse_fill_batch_scaling_and_real_metric_destinations_keep_sparse_storage() {
    use staged_math::tensor::Storage;
    let context = ExecutionContext::cpu().unwrap();
    let mut matrix = Matrix::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("particle"))
            .unwrap(),
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    matrix
        .with_initializer(vec![(vec![1.into(), 2.into()], 2_f32)])
        .unwrap();
    let mut matrix = matrix
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut value = staged_math::scalar::Scalar::declare().unwrap();
    value.with_initializer(staged_math::real!(3)).unwrap();
    let value = value
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&mut matrix)
        .constant_assignment(&value)
        .write_result_to(ThisObject)
        .unwrap();
    assert_eq!(matrix.storage(), Storage::Sparse);
    let mut scales = Vector::declare(matrix.row_axis().clone())
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    scales.with_initializer(vec![0_f32, 2.]).unwrap();
    let scales = scales
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&mut matrix)
        .axis_scalar_multiplication("component", &scales)
        .write_result_to(ThisObject)
        .unwrap();
    assert_eq!(
        matrix.observe().unwrap().native_values::<f32>().unwrap(),
        &[0., 0., 0., 6., 6., 6.]
    );
    assert_eq!(matrix.storage(), Storage::Sparse);
}
