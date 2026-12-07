#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject,
    domain::Real,
    execution::ExecutionContext,
    scalar::{ComplexValue, IntegerBounds, Scalar},
    tensor::{Axis, Selection, Tensor},
};
fn axes() -> Vec<Axis> {
    vec![
        Axis::with_labels(["a", "b"])
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_integer_indices(-1..=1)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    ]
}
#[test]
fn checked_arithmetic_conversions_and_permutations_have_independent_results() {
    let environment = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare(axes())
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    source.with_initializer(vec![1i16, 2, 3, 4, 5, 6]).unwrap();
    let product = (&source)
        .hadamard_product(&source)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        product
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<i16>()
            .unwrap(),
        &[1, 4, 9, 16, 25, 36]
    );
    let difference = (&source)
        .tensor_subtraction(&source)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        difference
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<i16>()
            .unwrap(),
        &[0; 6]
    );
    let transposed = (&source)
        .axis_permutation(["column", "row"])
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        transposed
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<i16>()
            .unwrap(),
        &[1, 4, 2, 5, 3, 6]
    );
    let copy = (&transposed)
        .independent_copy()
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        copy.prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<i16>()
            .unwrap(),
        &[1, 4, 2, 5, 3, 6]
    );
    let converted = (&product)
        .exact_conversion::<f32>()
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        converted
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[1., 4., 9., 16., 25., 36.]
    );
    let mut small = staged_math::scalar::Scalar::declare().unwrap();
    small.with_initializer(staged_math::integer!(120)).unwrap();
    let small = small
        .with_integer_bounds(IntegerBounds::inclusive(0u8..=120).unwrap())
        .unwrap();
    let squared = (&small)
        .scalar_multiplication(&small)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        squared
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<u16>()
            .unwrap(),
        14400
    );
    let mut overflow = Tensor::declare([Axis::with_length(1)
        .and_then(|declared_axis| declared_axis.with_name("n"))
        .unwrap()])
    .unwrap()
    .with_representation::<i8>()
    .unwrap();
    overflow.with_initializer(vec![i8::MIN]).unwrap();
    assert_eq!(
        (&overflow)
            .negation()
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Overflow
    );
}
#[test]
fn explicit_index_contractions_reductions_broadcasts_and_strides_match_reference() {
    let environment = ExecutionContext::cpu().unwrap();
    let mut left = Tensor::declare(axes())
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    left.with_initializer(vec![1f32, 2., 3., 4., 5., 6.])
        .unwrap();
    let mut right = Tensor::declare([
        Axis::with_integer_indices(-1..=1)
            .and_then(|declared_axis| declared_axis.with_name("contract"))
            .unwrap(),
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("output"))
            .unwrap(),
    ])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    right
        .with_initializer(vec![7f32, 8., 9., 10., 11., 12.])
        .unwrap();
    let product = (&left)
        .contraction(&right, [("column", "contract")])
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        product
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[58., 64., 139., 154.]
    );
    let reduced = (&left)
        .axis_summation(["row"])
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        reduced
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[5., 7., 9.]
    );
    let mut scalar = Scalar::declare()
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    scalar.with_initializer(vec![2f32]).unwrap();
    assert_eq!(
        (&left)
            .scalar_multiplication(&scalar)
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[2., 4., 6., 8., 10., 12.]
    );
    let row = left
        .view(Selection::new().fix_index("row", "a").unwrap())
        .unwrap();
    let broadcast = (&row)
        .broadcasting(axes(), [2])
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        broadcast
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[1., 2., 3., 1., 2., 3.]
    );
    let mut wrong = Tensor::declare([Axis::with_length(3)
        .and_then(|declared_axis| declared_axis.with_name("contract"))
        .unwrap()])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    wrong.with_initializer(vec![1f32; 3]).unwrap();
    assert!(
        (&left)
            .contraction(&wrong, [("column", "contract")])
            .write_result_to(NewObject)
            .is_err()
    );
    let mut empty = Tensor::declare([
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("a"))
            .unwrap(),
        Axis::with_length(0)
            .and_then(|declared_axis| declared_axis.with_name("b"))
            .unwrap(),
    ])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    empty.with_initializer(Vec::<f32>::new()).unwrap();
    let sum = (&empty)
        .axis_summation(["b"])
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        sum.prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[0., 0.]
    );
}
#[test]
fn complex_metrics_preserve_component_width_and_reject_conflicts() {
    let environment = ExecutionContext::cpu().unwrap();
    let mut values = Tensor::declare([Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("component"))
        .unwrap()])
    .unwrap()
    .with_representation::<staged_math::scalar::ComplexValue<f64>>()
    .unwrap();
    values
        .with_initializer(vec![
            ComplexValue::<f64>::new(3., 4.),
            ComplexValue::new(0., 12.),
        ])
        .unwrap();
    let magnitudes = (&values)
        .absolute_value()
        .write_result_to(NewObject.codomain::<Real>())
        .unwrap();
    assert_eq!(
        magnitudes
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[5., 12.]
    );
    let norm = (&values)
        .euclidean_norm()
        .write_result_to(NewObject.codomain::<Real>())
        .unwrap();
    assert_eq!(
        norm.prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        13.
    );
    let conflict = magnitudes.with_representation::<f32>().unwrap();
    assert_eq!(
        conflict.prepare(&environment).err().unwrap().kind(),
        ErrorKind::Representation
    );
}

#[test]
fn vector_products_trace_and_scaled_normalization_match_mathematics() {
    use staged_math::tensor::{Matrix, Vector};
    let environment = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_labels(["x", "y", "z"])
        .and_then(|declared_axis| declared_axis.with_name("component"))
        .unwrap();
    let mut a = Vector::declare(axis.clone())
        .unwrap()
        .with_representation::<i32>()
        .unwrap();
    a.with_initializer(vec![1i32, 2, 3]).unwrap();
    let mut b = Vector::declare(axis)
        .unwrap()
        .with_representation::<i32>()
        .unwrap();
    b.with_initializer(vec![4i32, 5, 6]).unwrap();
    assert_eq!(
        (&a).bilinear_inner_product(&b)
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<i32>()
            .unwrap(),
        32
    );
    assert_eq!(
        (&a).cross_product(&b)
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<i32>()
            .unwrap(),
        &[-3, 6, -3]
    );
    assert_eq!(
        (&a).exterior_product(&b)
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<i32>()
            .unwrap(),
        &[0, -3, -6, 3, 0, -3, 6, 3, 0]
    );
    let mut matrix = Matrix::declare(
        Axis::with_integer_indices(-1..=0)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_integer_indices(-1..=0)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    matrix.with_initializer(vec![1f64, 2., 3., 4.]).unwrap();
    assert_eq!(
        (&matrix)
            .trace()
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        5.
    );
    let mut huge = Vector::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    huge.with_initializer(vec![f32::MAX, f32::MAX]).unwrap();
    let normalized = (&huge)
        .euclidean_normalization()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap()
        .observe()
        .unwrap();
    for value in normalized.native_values::<f32>().unwrap() {
        assert!((*value - std::f32::consts::FRAC_1_SQRT_2).abs() < 2. * f32::EPSILON);
    }
    assert!(
        (&huge)
            .euclidean_norm()
            .write_result_to(NewObject.codomain::<Real>())
            .unwrap()
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .is_err()
    );
    let mut zero = Vector::declare(
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    zero.with_initializer(vec![0f32; 3]).unwrap();
    assert_eq!(
        (&zero)
            .euclidean_normalization()
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Domain
    );
    let mut components = Vector::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<staged_math::scalar::ComplexValue<f32>>()
    .unwrap();
    components
        .with_initializer(vec![
            ComplexValue::<f32>::new(1., 2.),
            ComplexValue::new(3., 4.),
        ])
        .unwrap();
    assert_eq!(
        (&components)
            .bilinear_inner_product(&components)
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<ComplexValue<f32>>()
            .unwrap(),
        ComplexValue::new(-10., 28.)
    );
    assert_eq!(
        (&components)
            .hermitian_inner_product(&components)
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<ComplexValue<f32>>()
            .unwrap(),
        ComplexValue::new(30., 0.)
    );
}

#[test]
fn per_axis_norms_preserve_free_axes_and_handle_empty_vectors() {
    let environment = ExecutionContext::cpu().unwrap();
    let mut values = Tensor::declare([
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("sample"))
            .unwrap(),
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    ])
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    values
        .with_initializer(vec![3f64, 4., 0., 0., 0., 12.])
        .unwrap();
    let norms = (&values)
        .axis_euclidean_norms("component")
        .write_result_to(NewObject.codomain::<Real>())
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap()
        .observe()
        .unwrap();
    assert_eq!(norms.axes()[0].name(), Some("sample"));
    assert_eq!(norms.native_values::<f64>().unwrap(), &[5., 12.]);
    let units = (&values)
        .axis_euclidean_normalization("component")
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap()
        .observe()
        .unwrap();
    assert_eq!(
        units.native_values::<f64>().unwrap(),
        &[0.6, 0.8, 0., 0., 0., 1.]
    );
    let by_column = (&values)
        .axis_euclidean_norms("sample")
        .write_result_to(NewObject.codomain::<Real>())
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap()
        .observe()
        .unwrap();
    assert_eq!(by_column.native_values::<f64>().unwrap(), &[3., 4., 12.]);
    let mut empty = Tensor::declare([
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("sample"))
            .unwrap(),
        Axis::with_length(0)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    ])
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    empty.with_initializer(Vec::<f64>::new()).unwrap();
    assert_eq!(
        (&empty)
            .axis_euclidean_norms("component")
            .write_result_to(NewObject.codomain::<Real>())
            .unwrap()
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[0., 0.]
    );
}

#[test]
fn ready_vector_algebra_matches_deferred_values_and_preserves_failed_destinations() {
    use staged_math::{
        ThisObject,
        tensor::{Matrix, Vector},
    };
    let environment = ExecutionContext::cpu().unwrap();
    let mut a = Vector::declare(
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    a.with_initializer(vec![3f64, 4., 0.]).unwrap();
    let a = a
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&a).euclidean_norm()
            .write_result_to(NewObject.codomain::<Real>())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        5.
    );
    assert_eq!(
        (&a).hermitian_inner_product(&a)
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        25.
    );
    assert_eq!(
        (&a).cross_product(&a)
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[0., 0., 0.]
    );
    let units = (&a)
        .euclidean_normalization()
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        units.observe().unwrap().native_values::<f64>().unwrap(),
        &[0.6, 0.8, 0.]
    );
    let mut rows = Tensor::declare([
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("sample"))
            .unwrap(),
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    ])
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    rows.with_initializer(vec![3f64, 4., 0., 0.]).unwrap();
    let mut rows = rows
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&mut rows)
            .axis_euclidean_normalization("component")
            .write_result_to(ThisObject)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Domain
    );
    assert_eq!(
        rows.observe().unwrap().native_values::<f64>().unwrap(),
        &[3., 4., 0., 0.]
    );
    let mut matrix = Matrix::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<i32>()
    .unwrap();
    matrix.with_initializer(vec![1i32, 2, 3, 4]).unwrap();
    let matrix = matrix
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&matrix)
            .trace()
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<i32>()
            .unwrap(),
        5
    );
    let mut empty = Tensor::declare([Axis::with_length(0)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    empty.with_initializer(Vec::<f32>::new()).unwrap();
    let empty = empty
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&empty)
            .maximum_absolute_magnitude()
            .write_result_to(NewObject.codomain::<Real>())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Domain
    );
}

#[test]
fn empty_algebra_checks_free_cardinality_without_overflowing_unused_products() {
    let environment = ExecutionContext::cpu().unwrap();
    let mut empty = Tensor::declare([
        Axis::with_length(0)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
        Axis::with_length(usize::MAX)
            .and_then(|declared_axis| declared_axis.with_name("a"))
            .unwrap(),
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("b"))
            .unwrap(),
    ])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    empty.with_initializer(Vec::<f32>::new()).unwrap();
    let invalid = (&empty)
        .axis_euclidean_norms("component")
        .write_result_to(NewObject.codomain::<Real>());
    assert!(invalid.is_err());
    assert_eq!(
        (&empty)
            .axis_euclidean_normalization("component")
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&environment)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Indices
    );
    let mut empty = Tensor::declare([
        Axis::with_length(0)
            .and_then(|declared_axis| declared_axis.with_name("free"))
            .unwrap(),
        Axis::with_length(usize::MAX)
            .and_then(|declared_axis| declared_axis.with_name("a"))
            .unwrap(),
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("b"))
            .unwrap(),
    ])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    empty.with_initializer(Vec::<f32>::new()).unwrap();
    let reduced = (&empty)
        .axis_summation(["a", "b"])
        .write_result_to(NewObject)
        .unwrap();
    assert!(
        reduced
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap()
            .is_empty()
    );
}
