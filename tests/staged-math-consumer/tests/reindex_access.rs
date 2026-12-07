#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject, ThisObject,
    execution::{ExecutionContext, ObjectCollection, UpdatePlan},
    initialization,
    scalar::IntegerBounds,
    tensor::{Axis, Index, Matrix, Tensor, Vector},
};

#[test]
fn explicit_axis_renaming_admits_gram_products_without_implicit_alignment() {
    let context = ExecutionContext::cpu().unwrap();
    let mut matrix = Matrix::declare(
        Axis::with_integer_indices(-1..=0)
            .and_then(|declared_axis| declared_axis.with_name("sample"))
            .unwrap(),
        Axis::with_labels(["x", "y"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    matrix.with_initializer(vec![1_f64, 2., 3., 4.]).unwrap();
    let transpose = (&matrix)
        .hermitian_transpose()
        .write_result_to(NewObject)
        .unwrap()
        .renamed_view([("sample", "dual_sample")])
        .unwrap();
    let gram = (&matrix)
        .matrix_multiplication(&transpose)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(gram.row_axis().name(), Some("sample"));
    assert_eq!(gram.column_axis().name(), Some("dual_sample"));
    let ready = gram
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        ready.observe().unwrap().native_values::<f64>().unwrap(),
        &[5., 11., 11., 25.]
    );
    assert_eq!(
        ready
            .observe()
            .unwrap()
            .native_value_at::<f64>(0, -1)
            .unwrap(),
        11.
    );
    let matrix = matrix
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let transposed = (&matrix)
        .hermitian_transpose()
        .write_result_to(NewObject)
        .unwrap();
    let transposed = transposed
        .axis_renaming([("sample", "dual_sample")])
        .write_result_to(NewObject)
        .unwrap();
    let gram = (&matrix)
        .matrix_multiplication(&transposed)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        gram.observe().unwrap().native_values::<f64>().unwrap(),
        &[5., 11., 11., 25.]
    );
    assert!(
        matrix
            .observe()
            .unwrap()
            .native_value_at::<f32>(-1, "x")
            .is_err()
    );
}

#[test]
fn reindexing_is_an_explicit_bijection_and_independent_results_preserve_source_metadata() {
    let context = ExecutionContext::cpu().unwrap();
    let mut vector = Vector::declare(
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<i16>()
    .unwrap();
    vector.with_initializer(vec![1_i16, 2, 3]).unwrap();
    let renamed = vector.renamed_view([("component", "direction")]).unwrap();
    let reindexed = renamed
        .reindexed_view([Axis::with_labels(["x", "y", "z"])
            .and_then(|declared_axis| declared_axis.with_name("direction"))
            .unwrap()])
        .unwrap();
    assert_eq!(
        reindexed
            .element_view("y")
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<i16>()
            .unwrap(),
        2
    );
    let original = vector
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut copy = (&original)
        .axis_reindexing([Axis::with_labels(["x", "y", "z"])
            .and_then(|declared_axis| declared_axis.with_name("direction"))
            .unwrap()])
        .write_result_to(NewObject)
        .unwrap();
    copy.write_native_element("y", 8_i16).unwrap();
    assert_eq!(
        copy.observe_element("y")
            .unwrap()
            .native_value::<i16>()
            .unwrap(),
        8
    );
    assert_eq!(
        original
            .observe_element(2)
            .unwrap()
            .native_value::<i16>()
            .unwrap(),
        2
    );
    assert_eq!(original.component_axis().name(), Some("component"));
    let failure = copy
        .axis_reindexing([Axis::with_length(4)
            .and_then(|declared_axis| declared_axis.with_name("bad"))
            .unwrap()])
        .write_result_to(NewObject)
        .err()
        .unwrap();
    assert_eq!(failure.error().kind(), ErrorKind::Indices);
    let recovered = failure.into_source();
    assert_eq!(
        recovered
            .observe()
            .unwrap()
            .native_value_at::<i16>("y")
            .unwrap(),
        8
    );
    assert!(vector.renamed_view([("unknown", "direction")]).is_err());
    assert!(
        vector
            .renamed_view([("component", "direction"), ("component", "duplicate")])
            .is_err()
    );
}

#[test]
fn element_access_validates_complete_coordinates_and_preserves_failed_writes() {
    let context = ExecutionContext::cpu().unwrap();
    let mut matrix = Matrix::declare(
        Axis::with_integer_indices(-1..=0)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_labels(["x", "y"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<i16>()
    .unwrap();
    matrix.with_initializer(vec![1_i16, 2, 3, 4]).unwrap();
    let matrix = matrix
        .with_integer_bounds(IntegerBounds::inclusive(0..=9).unwrap())
        .unwrap();
    let mut ready = matrix
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let before = ready.observe().unwrap();
    assert_eq!(
        ready
            .write_native_element(-1, "x", 10_i16)
            .unwrap_err()
            .kind(),
        ErrorKind::Domain
    );
    assert_eq!(
        ready
            .write_native_element(-1, "x", 7_i8)
            .unwrap_err()
            .kind(),
        ErrorKind::Representation
    );
    ready.write_native_element(-1, "x", 7_i16).unwrap();
    assert_eq!(before.native_value_at::<i16>(-1, "x").unwrap(), 1);
    assert_eq!(
        ready
            .observe_element(-1, "x")
            .unwrap()
            .native_value::<i16>()
            .unwrap(),
        7
    );
    assert_eq!(
        ready.observe().unwrap().native_values::<i16>().unwrap(),
        &[7, 2, 3, 4]
    );
    let observed = ready.observe().unwrap().into_tensor();
    assert_eq!(
        observed
            .native_value_at::<i16>([("component", Index::from("y")), ("row", Index::from(0))])
            .unwrap(),
        4
    );
    for coordinates in [
        vec![("row", Index::from(0))],
        vec![("row", Index::from(0)), ("row", Index::from(-1))],
        vec![("unknown", Index::from(0)), ("component", Index::from("x"))],
    ] {
        assert!(observed.native_value_at::<i16>(coordinates).is_err());
    }
    let mut scalar = Tensor::declare([]).unwrap();
    scalar.with_initializer(initialization::ones()).unwrap();
    assert_eq!(
        scalar
            .element_view([] as [(&str, Index); 0])
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        1.
    );
}

#[test]
fn reindexed_aliases_retain_original_owner_coordinates_and_type_requirements() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([Axis::with_length(3)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap();
    source.with_initializer(initialization::zeros()).unwrap();
    let source = source
        .with_integer_bounds(IntegerBounds::inclusive(0..=9).unwrap())
        .unwrap();
    let mut alias = source
        .reindexed_view([Axis::with_labels(["x", "y", "z"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap()])
        .unwrap();
    let mut increment = Tensor::declare(alias.axes().to_vec())
        .unwrap()
        .with_representation::<u8>()
        .unwrap();
    increment.with_initializer(vec![1_u8, 2, 3]).unwrap();
    let update = (&mut alias)
        .tensor_addition(&increment)
        .write_result_to(ThisObject)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&source)
        .include(&alias)
        .with_transition(UpdatePlan::ordered((update,)))
        .prepare(&context)
        .unwrap();
    let mut state = prepared.instantiate().unwrap();
    state.execute().unwrap();
    state.execute().unwrap();
    assert_eq!(
        state
            .observe(&source)
            .unwrap()
            .native_values::<u8>()
            .unwrap(),
        &[2, 4, 6]
    );
    assert_eq!(
        state
            .observe(&alias)
            .unwrap()
            .native_value_at::<u8>([("component", Index::from("y"))])
            .unwrap(),
        4
    );
    assert!(source.renamed_view([("site", "")]).is_err());
}
