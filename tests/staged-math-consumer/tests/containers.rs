#![cfg(feature = "tensor")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject, ThisObject, initialization, real,
    tensor::{Axis, Matrix, Selection, Tensor, Vector},
};

#[test]
fn ranked_wrappers_add_no_storage_fields_to_definitions_or_ready_owners() {
    use staged_math::tensor::{
        MatrixObservation, MatrixState, MatrixUpdate, PreparedMatrix, PreparedTensor,
        PreparedVector, TensorObservation, TensorState, TensorUpdate, VectorObservation,
        VectorState, VectorUpdate,
    };
    macro_rules! same_layout {
        ($wrapper:ty, $tensor:ty) => {
            assert_eq!(
                std::mem::size_of::<$wrapper>(),
                std::mem::size_of::<$tensor>()
            );
            assert_eq!(
                std::mem::align_of::<$wrapper>(),
                std::mem::align_of::<$tensor>()
            );
        };
    }
    same_layout!(Vector, Tensor);
    same_layout!(Matrix, Tensor);
    same_layout!(PreparedVector, PreparedTensor);
    same_layout!(PreparedMatrix, PreparedTensor);
    same_layout!(VectorState, TensorState);
    same_layout!(MatrixState, TensorState);
    same_layout!(VectorObservation, TensorObservation);
    same_layout!(MatrixObservation, TensorObservation);
    same_layout!(VectorUpdate, TensorUpdate);
    same_layout!(MatrixUpdate, TensorUpdate);
}

#[test]
fn constructors_preserve_mathematical_arguments_and_reject_invalid_orders() {
    let rows = Axis::with_integer_indices(-1..=0)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap();
    let columns = Axis::with_labels(["x", "y", "z"])
        .and_then(|declared_axis| declared_axis.with_name("component"))
        .unwrap();
    let mut matrix = Matrix::declare(rows.clone(), columns.clone()).unwrap();
    matrix.with_initializer(initialization::zeros()).unwrap();
    assert_eq!(matrix.row_axis(), &rows);
    assert_eq!(matrix.column_axis(), &columns);
    assert_eq!(matrix.axes(), &[rows.clone(), columns.clone()]);
    assert_eq!(
        Matrix::from_tensor(matrix.as_tensor()).unwrap().axes(),
        matrix.axes()
    );
    assert_eq!(
        Vector::from_tensor(matrix.as_tensor()).unwrap_err().kind(),
        ErrorKind::Indices
    );
    assert_eq!(matrix.axes().len(), 2);
    let mut vector = Vector::declare(columns.clone()).unwrap();
    vector.with_initializer(initialization::ones()).unwrap();
    assert_eq!(vector.component_axis(), &columns);
    assert_eq!(
        Vector::from_tensor(vector.as_tensor()).unwrap().axes(),
        vector.axes()
    );
    assert_eq!(
        Matrix::from_tensor(vector.as_tensor()).unwrap_err().kind(),
        ErrorKind::Indices
    );
    let mut scalar_tensor = Tensor::declare([]).unwrap();
    scalar_tensor
        .with_initializer(initialization::zeros())
        .unwrap();
    assert!(Vector::from_tensor(&scalar_tensor).is_err());
    assert!(Matrix::from_tensor(&scalar_tensor).is_err());
    assert!(
        Matrix::declare(rows.clone(), rows)
            .and_then(|mut declaration| {
                declaration.with_initializer(initialization::zeros())?;
                Ok(declaration)
            })
            .is_err()
    );
    assert!(
        Matrix::declare(matrix.row_axis().clone(), columns.clone())
            .and_then(|mut declaration| {
                declaration.with_initializer(vec![1_f32; 5])?;
                Ok(declaration)
            })
            .is_err()
    );
    assert!(
        Vector::declare(columns)
            .and_then(|mut declaration| {
                declaration.with_initializer(vec![1_f32; 2])?;
                Ok(declaration)
            })
            .is_err()
    );
}

#[test]
fn wrappers_use_the_same_destination_grammar_and_keep_updates_owned() {
    fn require_owned<T: Send + Sync + 'static>(_: T) {}
    let axis = Axis::with_length(3)
        .and_then(|declared_axis| declared_axis.with_name("component"))
        .unwrap();
    let mut vector = Vector::declare(axis.clone()).unwrap();
    vector.with_initializer(initialization::zeros()).unwrap();
    let mut increment = Vector::declare(axis.clone()).unwrap();
    increment
        .with_initializer(initialization::constant(real!(0.5)))
        .unwrap();
    let update = (&mut vector)
        .tensor_addition(&increment)
        .write_result_to(ThisObject)
        .unwrap();
    assert_eq!(update.destination_axes(), update.value_axes());
    require_owned(update);
    let sum: Vector = (&vector)
        .tensor_addition(&increment)
        .write_result_to(NewObject)
        .unwrap();
    let mut destination = sum.clone();
    require_owned(
        (&vector)
            .tensor_addition(&increment)
            .write_result_to(&mut destination)
            .unwrap(),
    );
    let mut wrong = Vector::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap();
    wrong.with_initializer(initialization::zeros()).unwrap();
    assert_eq!(
        (&vector)
            .tensor_addition(&increment)
            .write_result_to(&mut wrong)
            .unwrap_err()
            .kind(),
        ErrorKind::Indices
    );
    assert_eq!(wrong.component_axis().len(), 2);
    let mut matrix = Matrix::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        axis,
    )
    .unwrap();
    matrix.with_initializer(initialization::zeros()).unwrap();
    let increment = matrix.clone();
    let update = (&mut matrix)
        .tensor_addition(&increment)
        .write_result_to(ThisObject)
        .unwrap();
    assert_eq!(update.destination_axes(), update.value_axes());
    require_owned(update);
    let sum: Matrix = (&matrix)
        .tensor_addition(&increment)
        .write_result_to(NewObject)
        .unwrap();
    require_owned(
        (&matrix)
            .tensor_addition(&increment)
            .write_result_to(&mut sum.clone())
            .unwrap(),
    );
    let reduced_row = matrix
        .view(Selection::new().fix_index("row", 1).unwrap())
        .unwrap();
    assert_eq!(
        Vector::from_tensor(&reduced_row).unwrap().axes(),
        &matrix.axes()[1..]
    );
}

#[cfg(feature = "cpu")]
#[test]
fn vector_and_matrix_execution_preserve_every_native_numerical_representation() {
    use staged_math::{
        domain::NumericDomain,
        execution::ExecutionContext,
        scalar::{ComplexValue, Representation, ScalarArithmetic},
    };
    fn check<R: Representation + ScalarArithmetic>(source: Vec<R>, doubled: &[R], total: R)
    where
        R::Domain: NumericDomain,
    {
        let context = ExecutionContext::cpu().unwrap();
        let mut vector = Vector::declare(
            Axis::with_labels(["x", "y"])
                .and_then(|declared_axis| declared_axis.with_name("component"))
                .unwrap(),
        )
        .unwrap()
        .with_representation::<R>()
        .unwrap();
        vector.with_initializer(source.clone()).unwrap();
        let sum = (&vector)
            .tensor_addition(&vector)
            .write_result_to(NewObject)
            .unwrap();
        let plan = sum.prepare(&context).unwrap();
        assert_eq!(context.resident_bytes(), 0);
        assert!(
            plan.binding_report()
                .objects
                .iter()
                .all(|binding| binding.representation == std::any::type_name::<R>())
        );
        let first = plan.instantiate().unwrap();
        let second = plan.instantiate().unwrap();
        assert_eq!(context.resident_bytes(), 2 * std::mem::size_of_val(doubled));
        let observed = first.observe().unwrap();
        assert_eq!(observed.native_values::<R>().unwrap(), doubled);
        assert_eq!(observed.component_axis(), vector.component_axis());
        assert_eq!(
            second.observe().unwrap().native_values::<R>().unwrap(),
            doubled
        );
        drop((first, second));
        assert_eq!(context.resident_bytes(), 0);
        assert_eq!(
            (&vector)
                .summation()
                .write_result_to(NewObject)
                .unwrap()
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap()
                .observe()
                .unwrap()
                .native_value::<R>()
                .unwrap(),
            total
        );
        let mut matrix = Matrix::declare(
            Axis::with_integer_indices(-1..=-1)
                .and_then(|declared_axis| declared_axis.with_name("row"))
                .unwrap(),
            vector.component_axis().clone(),
        )
        .unwrap()
        .with_representation::<R>()
        .unwrap();
        matrix.with_initializer(source).unwrap();
        let doubled_matrix: Matrix = (&matrix)
            .tensor_addition(&matrix)
            .write_result_to(NewObject)
            .unwrap();
        let state = doubled_matrix
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let observed = state.observe().unwrap();
        assert_eq!(observed.native_values::<R>().unwrap(), doubled);
        assert_eq!(observed.row_axis(), matrix.row_axis());
        assert_eq!(observed.column_axis(), matrix.column_axis());
        let bytes = context.resident_bytes();
        let tensor_owner = state.into_tensor();
        assert_eq!(
            context.resident_bytes(),
            bytes,
            "forgetting the wrapper moves storage rather than copying it"
        );
        assert_eq!(
            tensor_owner
                .observe()
                .unwrap()
                .native_values::<R>()
                .unwrap(),
            doubled
        );
        drop(tensor_owner);
        assert_eq!(context.resident_bytes(), 0);
    }
    macro_rules! integer { ($($kind:ty),*) => {$(check(vec![1 as $kind, 2 as $kind], &[2 as $kind, 4 as $kind], 3 as $kind);)*}; }
    integer!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
    );
    check(
        vec![ComplexValue::new(1_f32, 2.0), ComplexValue::new(2.0, -1.0)],
        &[ComplexValue::new(2.0, 4.0), ComplexValue::new(4.0, -2.0)],
        ComplexValue::new(3.0, 1.0),
    );
    check(
        vec![ComplexValue::new(1_f64, 2.0), ComplexValue::new(2.0, -1.0)],
        &[ComplexValue::new(2.0, 4.0), ComplexValue::new(4.0, -2.0)],
        ComplexValue::new(3.0, 1.0),
    );
}

#[cfg(feature = "cpu")]
#[test]
fn matrix_order_and_ready_borrows_follow_rows_then_columns() {
    use staged_math::execution::ExecutionContext;
    let context = ExecutionContext::cpu().unwrap();
    let mut matrix = Matrix::declare(
        Axis::with_integer_indices(-1..=0)
            .and_then(|declared_axis| declared_axis.with_name("site"))
            .unwrap(),
        Axis::with_labels(["x", "y", "z"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    matrix
        .with_initializer(vec![1_f64, 2.0, 4.0, 8.0, 16.0, 32.0])
        .unwrap();
    let mut state = matrix
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let observation = state.observe().unwrap();
    assert_eq!(
        observation.native_values::<f64>().unwrap(),
        &[1., 2., 4., 8., 16., 32.]
    );
    assert_eq!(observation.byte_len(), 48);
    assert!(observation.native_values::<f32>().is_err());
    let column = state
        .view(Selection::new().fix_index("component", "y").unwrap())
        .unwrap();
    assert_eq!(
        column.observe().unwrap().native_values::<f64>().unwrap(),
        &[2., 16.]
    );
    assert_eq!(context.resident_bytes(), 48);
    drop(column);
    let regions = state
        .split_views_mut([
            Selection::new().select_range("site", -1..=-1).unwrap(),
            Selection::new().select_range("site", 0..=0).unwrap(),
        ])
        .unwrap();
    assert_eq!(regions.len(), 2);
    drop(regions);
    assert_eq!(
        state
            .split_views_mut([Selection::new(), Selection::new()])
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Aliasing
    );
    let owner = state.into_tensor();
    let snapshot = observation.into_tensor();
    assert_eq!(
        snapshot.native_values::<f64>().unwrap(),
        &[1., 2., 4., 8., 16., 32.]
    );
    drop(owner);
    assert_eq!(context.resident_bytes(), 0);
}

#[cfg(feature = "cpu")]
#[test]
fn wrapping_a_definition_preserves_shared_identity_and_single_initialization() {
    use staged_math::execution::{CpuResources, ExecutionContext};
    // Two arrays suffice for one shared source and its result. Duplicating the
    // source during wrapping would require three arrays and fail admission.
    let context = ExecutionContext::builder()
        .cpu_resources(
            CpuResources::process()
                .unwrap()
                .with_memory_limit(2 * 2 * std::mem::size_of::<f64>()),
        )
        .build()
        .unwrap();
    let mut tensor = Tensor::declare([Axis::with_labels(["x", "y"])
        .and_then(|declared_axis| declared_axis.with_name("component"))
        .unwrap()])
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    tensor.with_initializer(vec![1_f64, 2.0]).unwrap();
    let vector = Vector::from_tensor(&tensor).unwrap();
    let sum = (&tensor)
        .tensor_addition(vector.as_tensor())
        .write_result_to(NewObject)
        .unwrap();
    let prepared = sum.prepare(&context).unwrap();
    assert_eq!(prepared.binding_report().objects.len(), 2);
    let state = prepared.instantiate().unwrap();
    assert_eq!(
        state.observe().unwrap().native_values::<f64>().unwrap(),
        &[2.0, 4.0]
    );
    drop(state);
    assert_eq!(context.resident_bytes(), 0);
    assert_eq!(
        vector.with_representation::<f32>().unwrap_err().kind(),
        ErrorKind::Representation
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[cfg(feature = "cpu")]
#[test]
fn binding_empty_cases_and_failure_diagnostics_are_identical_to_tensor_execution() {
    use staged_math::{execution::ExecutionContext, integer, scalar::IntegerBounds};
    let context = ExecutionContext::cpu().unwrap();
    let mut counts = Vector::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap();
    counts
        .with_initializer(initialization::constant(integer!(100)))
        .unwrap();
    let counts = counts
        .with_integer_bounds(IntegerBounds::inclusive(0..=200).unwrap())
        .unwrap();
    let doubled = (&counts)
        .tensor_addition(&counts)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        doubled
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .representation_name(),
        "u16"
    );
    assert!(
        doubled
            .with_representation::<u8>()
            .unwrap()
            .prepare(&context)
            .is_err()
    );
    let mut flags = Vector::declare(
        Axis::with_labels(["active", "visible"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<bool>()
    .unwrap();
    flags.with_initializer(vec![false, true]).unwrap();
    assert_eq!(
        flags
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<bool>()
            .unwrap(),
        &[false, true]
    );
    let mut invalid = Matrix::declare(
        Axis::with_integer_indices(-1..=-1)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_labels(["bad"])
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    invalid.with_initializer(vec![f32::NAN]).unwrap();
    let error = invalid
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::NonFinite);
    assert!(error.to_string().contains("row=-1, column=\"bad\""));
    let mut matrix = Matrix::declare(
        Axis::with_length(0)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(usize::MAX)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    )
    .unwrap();
    matrix.with_initializer(initialization::zeros()).unwrap();
    assert!(
        matrix
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        (&matrix)
            .summation()
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        0.0
    );
    assert_eq!(context.resident_bytes(), 0);
}
