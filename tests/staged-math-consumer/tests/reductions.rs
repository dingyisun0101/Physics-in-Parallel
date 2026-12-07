#![cfg(feature = "cpu")]
use staged_math::{
    MathematicalOperations, NewObject,
    execution::ExecutionContext,
    initialization,
    scalar::{ComplexValue, IntegerBounds, Scalar},
    tensor::{Axis, Selection, Tensor},
};

#[test]
fn selected_integer_sums_bind_for_every_partial_sum_before_execution() {
    let context = ExecutionContext::cpu().unwrap();
    let mut coefficient = Scalar::declare().unwrap();
    coefficient
        .with_initializer(staged_math::integer!(100))
        .unwrap();
    let coefficient = coefficient
        .with_integer_bounds(IntegerBounds::inclusive(100..=100).unwrap())
        .unwrap();
    let mut source = Tensor::declare([
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    ])
    .unwrap();
    source
        .with_initializer(initialization::constant(coefficient))
        .unwrap();
    let rows = (&source)
        .axis_summation(["column"])
        .write_result_to(NewObject)
        .unwrap();
    let values = rows
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(values.representation_name(), "u16");
    assert_eq!(
        values.observe().unwrap().native_values::<u16>().unwrap(),
        &[300, 300]
    );
    let columns = (&source)
        .axis_summation(["row"])
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(columns.representation_name(), "u8");
    assert_eq!(
        columns.observe().unwrap().native_values::<u8>().unwrap(),
        &[200; 3]
    );
    let total = (&source)
        .axis_summation(["row", "column"])
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        total.observe().unwrap().native_values::<u16>().unwrap(),
        &[600]
    );
    assert_eq!(
        rows.with_representation::<u8>()
            .unwrap()
            .prepare(&context)
            .err()
            .unwrap()
            .kind(),
        staged_math::ErrorKind::Representation
    );

    let ready = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(ready.representation_name(), "u8");
    let error = (&ready)
        .axis_summation(["column"])
        .write_result_to(NewObject)
        .err()
        .unwrap();
    assert_eq!(error.kind(), staged_math::ErrorKind::Representation);
    assert_eq!(
        ready.observe().unwrap().native_values::<u8>().unwrap(),
        &[100; 6]
    );
    let wider = ready.try_clone_exact_as::<u16>().unwrap();
    let result = (&wider)
        .axis_summation(["column"])
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        result.observe().unwrap().native_values::<u16>().unwrap(),
        &[300; 2]
    );
    let mut negative = Tensor::declare([Axis::with_length(3)
        .and_then(|declared_axis| declared_axis.with_name("term"))
        .unwrap()])
    .unwrap();
    negative
        .with_initializer(initialization::constant(
            {
                let mut scalar_literal = staged_math::scalar::Scalar::declare().unwrap();
                scalar_literal
                    .with_initializer(staged_math::integer!(-100))
                    .unwrap();
                scalar_literal
            }
            .with_integer_bounds(IntegerBounds::inclusive(-100..=-100).unwrap())
            .unwrap(),
        ))
        .unwrap();
    let sum = (&negative)
        .axis_summation(["term"])
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        sum.observe().unwrap().native_values::<i16>().unwrap(),
        &[-300]
    );
}

#[test]
fn diagonal_integer_axis_sums_use_one_contribution_but_full_sums_need_more() {
    let context = ExecutionContext::cpu().unwrap();
    let mut coefficient = staged_math::scalar::Scalar::declare().unwrap();
    coefficient
        .with_initializer(staged_math::integer!(7))
        .unwrap();
    let coefficient = coefficient
        .with_integer_bounds(IntegerBounds::inclusive(0..=7).unwrap())
        .unwrap();
    let axis = Axis::with_length(50)
        .and_then(|declared_axis| declared_axis.with_name("row"))
        .unwrap();
    let mut source = Tensor::declare([axis.clone(), axis.with_name("column").unwrap()]).unwrap();
    source
        .with_initializer(initialization::canonical_entries(
            staged_math::tensor::Storage::Diagonal,
            initialization::constant(coefficient),
        ))
        .unwrap();
    for name in ["row", "column"] {
        let reduced = (&source)
            .axis_summation([name])
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        assert_eq!(reduced.representation_name(), "u8");
        assert_eq!(
            reduced.observe().unwrap().native_values::<u8>().unwrap(),
            &[7; 50]
        );
    }
    let total = (&source)
        .axis_summation(["row", "column"])
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        total.observe().unwrap().native_values::<u16>().unwrap(),
        &[350]
    );
}

#[test]
fn selected_integer_sum_proofs_handle_order_zero_and_empty_huge_metadata() {
    let context = ExecutionContext::cpu().unwrap();
    let mut coefficient = staged_math::scalar::Scalar::declare().unwrap();
    coefficient
        .with_initializer(staged_math::integer!(100))
        .unwrap();
    let coefficient = coefficient
        .with_integer_bounds(IntegerBounds::inclusive(100..=100).unwrap())
        .unwrap();
    let mut scalar = Tensor::declare([]).unwrap();
    scalar
        .with_initializer(initialization::constant(coefficient.clone()))
        .unwrap();
    let sum = (&scalar)
        .axis_summation([] as [&str; 0])
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        sum.observe().unwrap().native_values::<u8>().unwrap(),
        &[100]
    );
    let mut empty = Tensor::declare([
        Axis::with_length(0)
            .and_then(|declared_axis| declared_axis.with_name("empty"))
            .unwrap(),
        Axis::with_length(usize::MAX)
            .and_then(|declared_axis| declared_axis.with_name("first"))
            .unwrap(),
        Axis::with_length(usize::MAX)
            .and_then(|declared_axis| declared_axis.with_name("second"))
            .unwrap(),
    ])
    .unwrap();
    empty
        .with_initializer(initialization::constant(coefficient))
        .unwrap();
    let reduced = (&empty)
        .axis_summation(["first", "second"])
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert!(
        reduced
            .observe()
            .unwrap()
            .native_values::<u8>()
            .unwrap()
            .is_empty()
    );
    let total = (&empty)
        .axis_summation(["empty", "first", "second"])
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        total.observe().unwrap().native_values::<u8>().unwrap(),
        &[0]
    );
}

#[test]
fn full_summation_returns_a_scalar_in_logical_order_and_source_precision() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([Axis::with_length(4)
        .and_then(|declared_axis| declared_axis.with_name("sample"))
        .unwrap()])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    source
        .with_initializer(vec![1e20_f32, 1.0, -1e20, 3.0])
        .unwrap();
    let total = (&source).summation().write_result_to(NewObject).unwrap();
    let plan = total.prepare(&context).unwrap();
    assert!(
        plan.binding_report()
            .objects
            .last()
            .unwrap()
            .axes
            .is_empty()
    );
    assert_eq!(context.resident_bytes(), 0);
    let state = plan.instantiate().unwrap();
    assert_eq!(state.observe().unwrap().native_value::<f32>().unwrap(), 3.0);
    assert_eq!(context.resident_bytes(), 4);
    drop(state);
    assert_eq!(context.resident_bytes(), 0);

    let mut complex = Tensor::declare([Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("sample"))
        .unwrap()])
    .unwrap()
    .with_representation::<staged_math::scalar::ComplexValue<f64>>()
    .unwrap();
    complex
        .with_initializer(vec![
            ComplexValue::new(1_f64, 2.0),
            ComplexValue::new(3_f64, -4.0),
        ])
        .unwrap();
    assert_eq!(
        (&complex)
            .summation()
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<ComplexValue<f64>>()
            .unwrap(),
        ComplexValue::new(4.0, -2.0)
    );
}

#[test]
fn strided_and_empty_summation_follow_mathematical_selection() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([
        Axis::with_integer_indices(-2..=2)
            .and_then(|declared_axis| declared_axis.with_name("site"))
            .unwrap(),
        Axis::with_labels(["x", "y"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    ])
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    source
        .with_initializer((0..10).map(f64::from).collect::<Vec<_>>())
        .unwrap();
    let component = source
        .view(Selection::new().fix_index("component", "y").unwrap())
        .unwrap();
    let state = (&component)
        .summation()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        state.observe().unwrap().native_value::<f64>().unwrap(),
        25.0
    );
    assert_eq!(context.resident_bytes(), 8);
    drop(state);
    let mut empty = Tensor::declare([
        Axis::with_length(0)
            .and_then(|declared_axis| declared_axis.with_name("empty"))
            .unwrap(),
        Axis::with_length(usize::MAX)
            .and_then(|declared_axis| declared_axis.with_name("large"))
            .unwrap(),
    ])
    .unwrap();
    empty.with_initializer(initialization::zeros()).unwrap();
    let state = (&empty)
        .summation()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        state
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap()
            .to_bits(),
        0_f32.to_bits()
    );
    assert_eq!(context.resident_bytes(), 4);
}

#[test]
fn integer_binding_accounts_for_partial_sums_even_with_a_tighter_result_bound() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([Axis::with_length(4)
        .and_then(|declared_axis| declared_axis.with_name("sample"))
        .unwrap()])
    .unwrap();
    source.with_initializer(initialization::ones()).unwrap();
    let source = source
        .with_integer_bounds(IntegerBounds::inclusive(-100..=100).unwrap())
        .unwrap();
    let total = (&source)
        .summation()
        .write_result_to(NewObject)
        .unwrap()
        .with_integer_bounds(IntegerBounds::inclusive(0..=100).unwrap())
        .unwrap();
    let prepared = total.prepare(&context).unwrap();
    assert!(
        prepared
            .binding_report()
            .objects
            .iter()
            .all(|object| object.representation == "i16")
    );
    assert!(
        prepared
            .binding_report()
            .objects
            .last()
            .unwrap()
            .intermediate_integer_bounds
            .is_some()
    );
    assert_eq!(
        prepared
            .instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<i16>()
            .unwrap(),
        4
    );
    assert!(
        total
            .with_representation::<i8>()
            .unwrap()
            .prepare(&context)
            .is_err()
    );
}

#[test]
fn intermediate_overflow_never_masquerades_as_a_valid_final_sum() {
    let context = ExecutionContext::cpu().unwrap();
    let mut floats = Tensor::declare([Axis::with_length(3)
        .and_then(|declared_axis| declared_axis.with_name("sample"))
        .unwrap()])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    floats
        .with_initializer(vec![f32::MAX, f32::MAX, -f32::MAX])
        .unwrap();
    let total = (&floats).summation().write_result_to(NewObject).unwrap();
    assert!(
        total
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap()
            .to_string()
            .contains("Overflow")
    );
    assert_eq!(context.resident_bytes(), 0);
    // Wrapping would hide the overflowing partial sum and return i8::MAX.
    let mut integers = Tensor::declare([Axis::with_length(3)
        .and_then(|declared_axis| declared_axis.with_name("sample"))
        .unwrap()])
    .unwrap()
    .with_representation::<i8>()
    .unwrap();
    integers.with_initializer(vec![i8::MAX, 1, -1]).unwrap();
    let total = (&integers).summation().write_result_to(NewObject).unwrap();
    for _ in 0..2 {
        assert!(
            total
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .err()
                .unwrap()
                .to_string()
                .contains("Overflow")
        );
        assert_eq!(context.resident_bytes(), 0);
    }
}
