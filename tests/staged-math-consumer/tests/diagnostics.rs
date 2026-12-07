#![cfg(feature = "scalar-cpu")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject, execution::ExecutionContext, real, scalar::Scalar,
};

#[test]
fn literal_binding_preserves_nonzero_magnitude_or_explains_the_failed_requirement() {
    let context = ExecutionContext::cpu().unwrap();
    let mut tiny = staged_math::scalar::Scalar::declare().unwrap();
    tiny.with_initializer(real!(1e-100)).unwrap();
    let prepared = tiny.prepare(&context).unwrap();
    assert_eq!(
        prepared
            .binding_report()
            .objects
            .last()
            .unwrap()
            .representation,
        "f64"
    );
    assert_eq!(
        prepared
            .instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        1e-100_f64
    );
    assert_eq!(
        tiny.with_representation::<f32>()
            .unwrap()
            .prepare(&context)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Representation
    );
    let mut unavailable = staged_math::scalar::Scalar::declare().unwrap();
    unavailable.with_initializer(real!(1e-9999)).unwrap();
    let unavailable = unavailable.prepare(&context).err().unwrap();
    assert_eq!(unavailable.kind(), ErrorKind::Representation);
    assert!(unavailable.to_string().contains("underflows"));
    assert_eq!(
        {
            let mut scalar_literal = staged_math::scalar::Scalar::declare().unwrap();
            scalar_literal.with_initializer(real!(0e-9999)).unwrap();
            scalar_literal
        }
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

#[test]
fn deferred_scalar_failures_preserve_the_numerical_category_and_operation() {
    let context = ExecutionContext::cpu().unwrap();
    let mut maximum = Scalar::declare()
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    maximum.with_initializer(f64::MAX).unwrap();
    let total = (&maximum)
        .scalar_addition(&maximum)
        .write_result_to(NewObject)
        .unwrap();
    for _ in 0..2 {
        let error = total
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap();
        assert_eq!(error.kind(), ErrorKind::Overflow);
        let text = error.to_string();
        for detail in ["addition", "object", "f64", "entry []"] {
            assert!(text.contains(detail), "{text}");
        }
        assert_eq!(context.resident_bytes(), 0);
    }
    let mut invalid = Scalar::declare()
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    invalid.with_initializer(f32::NAN).unwrap();
    assert_eq!(
        invalid
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::NonFinite
    );
}

#[cfg(feature = "cpu")]
#[test]
fn deferred_tensor_failures_identify_original_logical_labels_and_partial_sum() {
    use staged_math::{
        scalar::IntegerBounds,
        tensor::{Axis, Selection, Tensor},
    };
    let context = ExecutionContext::cpu().unwrap();
    let axes = [
        Axis::with_integer_indices(-2..=0)
            .and_then(|declared_axis| declared_axis.with_name("site"))
            .unwrap(),
        Axis::with_labels(["x", "y"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    ];
    let mut values = Tensor::declare(axes)
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    values
        .with_initializer(vec![1_f32, 1.0, 1.0, f32::MAX, 1.0, f32::MAX])
        .unwrap();
    let component = values
        .view(Selection::new().fix_index("component", "y").unwrap())
        .unwrap();
    let total = (&component).summation().write_result_to(NewObject).unwrap();
    let error = total
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::Overflow);
    assert!(error.to_string().contains("summation partial sum"));
    assert!(error.to_string().contains("site=0"));
    let combined = (&values)
        .tensor_addition(&values)
        .write_result_to(NewObject)
        .unwrap();
    let error = combined
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::Overflow);
    assert!(error.to_string().contains("site=-1, component=\"y\""));
    let mut invalid = Tensor::declare([Axis::with_integer_indices(-5..=-3)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap()
    .with_representation::<i16>()
    .unwrap();
    invalid.with_initializer(vec![0_i16, 101, 0]).unwrap();
    let invalid = invalid
        .with_integer_bounds(IntegerBounds::inclusive(0..=100).unwrap())
        .unwrap();
    let error = invalid
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::Domain);
    assert!(error.to_string().contains("site=-4"));
    assert!(error.to_string().contains("101"));
    assert_eq!(context.resident_bytes(), 0);
}

#[cfg(feature = "cpu")]
#[test]
fn impossible_payload_capacity_returns_an_error_without_publishing_state() {
    use staged_math::{
        initialization,
        tensor::{Axis, Tensor},
    };
    let context = ExecutionContext::cpu().unwrap();
    let mut impossible = Tensor::declare([Axis::with_length(usize::MAX)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap();
    impossible
        .with_initializer(initialization::zeros())
        .unwrap();
    let impossible = impossible
        .with_domain::<staged_math::domain::Boolean>()
        .unwrap();
    let error = impossible
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::Execution);
    assert!(error.to_string().contains("Resource"), "{error}");
    assert_eq!(context.resident_bytes(), 0);
}

#[cfg(feature = "cpu")]
#[test]
fn general_collection_errors_use_the_report_object_instead_of_a_kernel_local_zero() {
    use staged_math::{
        execution::ObjectCollection,
        tensor::{Axis, Tensor},
    };
    let context = ExecutionContext::cpu().unwrap();
    let mut independent = staged_math::scalar::Scalar::declare().unwrap();
    independent.with_initializer(real!(0.25)).unwrap();
    let axes = [Axis::with_integer_indices(-4..=-3)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()];
    let mut populations = Tensor::declare(axes.clone())
        .unwrap()
        .with_representation::<u8>()
        .unwrap();
    populations.with_initializer(vec![0_u8, 2]).unwrap();
    let mut removals = Tensor::declare(axes)
        .unwrap()
        .with_representation::<u8>()
        .unwrap();
    removals.with_initializer(vec![1_u8, 0]).unwrap();
    let result = (&populations)
        .tensor_subtraction(&removals)
        .write_result_to(NewObject)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&independent)
        .include(&result)
        .prepare(&context)
        .unwrap();
    let expected = prepared.binding_report().outputs[1];
    assert!(expected > 0);
    let error = prepared.instantiate().err().unwrap();
    assert_eq!(error.kind(), ErrorKind::Overflow);
    let message = error.to_string();
    for detail in [
        format!("object {expected}"),
        "subtraction".into(),
        "u8".into(),
        "site=-4".into(),
    ] {
        assert!(message.contains(&detail), "{message}");
    }
    assert!(!message.contains("object 0"), "{message}");
    assert_eq!(context.resident_bytes(), 0);
}

#[cfg(feature = "cpu")]
#[test]
fn general_builtin_sums_and_lifetime_checks_keep_original_coordinates() {
    use staged_math::{
        execution::ObjectCollection,
        scalar::IntegerBounds,
        tensor::{Axis, Tensor},
    };
    let context = ExecutionContext::cpu().unwrap();
    let mut independent = staged_math::scalar::Scalar::declare().unwrap();
    independent.with_initializer(real!(0.25)).unwrap();
    let mut source = Tensor::declare([Axis::with_index_progression(9, -2, 3)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    source
        .with_initializer(vec![f32::MAX, f32::MAX, -f32::MAX])
        .unwrap();
    // A primitive forces the general graph's builtin sum rather than its fast-path compiler.
    let conjugated = (&source).conjugation().write_result_to(NewObject).unwrap();
    let total = (&conjugated)
        .summation()
        .write_result_to(NewObject)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&independent)
        .include(&total)
        .prepare(&context)
        .unwrap();
    let expected = prepared.binding_report().outputs[1];
    let error = prepared.instantiate().err().unwrap();
    assert_eq!(error.kind(), ErrorKind::Overflow);
    let message = error.to_string();
    assert!(message.contains(&format!("object {expected}")), "{message}");
    assert!(
        message.contains("summation partial sum") && message.contains("site=7"),
        "{message}"
    );

    let mut source = Tensor::declare([Axis::with_integer_indices(-4..=-3)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap()
    .with_representation::<i16>()
    .unwrap();
    source.with_initializer(vec![0_i16, 5]).unwrap();
    let copy = (&source)
        .independent_copy()
        .write_result_to(NewObject)
        .unwrap()
        .with_integer_bounds(IntegerBounds::inclusive(0..=4).unwrap())
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&independent)
        .include(&copy)
        .prepare(&context)
        .unwrap();
    let expected = prepared.binding_report().outputs[1];
    let error = prepared.instantiate().err().unwrap();
    assert_eq!(error.kind(), ErrorKind::Domain);
    let message = error.to_string();
    assert!(message.contains(&format!("object {expected}")), "{message}");
    assert!(
        message.contains("site=-3") && message.contains("5"),
        "{message}"
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[cfg(feature = "cpu")]
#[test]
fn retained_error_identifies_the_failing_future_operation_and_poisons_once() {
    use staged_math::{
        ThisObject,
        execution::{ObjectCollection, UpdatePlan},
        tensor::{Axis, Tensor},
    };
    let context = ExecutionContext::cpu().unwrap();
    let mut independent = staged_math::scalar::Scalar::declare().unwrap();
    independent.with_initializer(real!(0.25)).unwrap();
    let axis = Axis::with_integer_indices(-2..=-2)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap();
    let mut population = Tensor::declare([axis.clone()])
        .unwrap()
        .with_representation::<i8>()
        .unwrap();
    population.with_initializer(vec![120_i8]).unwrap();
    let mut negative_increment = Tensor::declare([axis])
        .unwrap()
        .with_representation::<i8>()
        .unwrap();
    negative_increment.with_initializer(vec![-5_i8]).unwrap();
    let update = (&mut population)
        .tensor_subtraction(&negative_increment)
        .write_result_to(ThisObject)
        .unwrap();
    let experiment = ObjectCollection::new()
        .include(&independent)
        .include(&population)
        .with_transition(UpdatePlan::ordered((update,)));
    let prepared = experiment.prepare(&context).unwrap();
    let expected = prepared.binding_report().objects.last().unwrap().object;
    let mut state = prepared.instantiate().unwrap();
    state.execute().unwrap();
    let error = state.execute().unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Overflow);
    let message = error.to_string();
    assert!(message.contains(&format!("object {expected}")), "{message}");
    assert!(
        message.contains("site=-2") && message.contains("subtraction"),
        "{message}"
    );
    assert!(!message.contains("object 0"), "{message}");
    assert_eq!(state.completed_steps(), 1);
    assert!(state.is_failed());
    assert!(state.execute().is_err());
    drop((state, prepared));
    assert_eq!(context.resident_bytes(), 0);
}

#[cfg(feature = "algorithms")]
#[test]
fn dense_native_product_and_triangular_errors_retain_the_graph_report_identity() {
    use staged_math::{
        execution::ObjectCollection,
        tensor::{Axis, Matrix, Vector},
    };
    let context = ExecutionContext::cpu().unwrap();
    let mut independent = staged_math::scalar::Scalar::declare().unwrap();
    independent.with_initializer(real!(0.25)).unwrap();
    let mut operator = Matrix::declare(
        Axis::with_integer_indices(-1..=-1)
            .and_then(|declared_axis| declared_axis.with_name("equation"))
            .unwrap(),
        Axis::with_labels(["x"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    operator.with_initializer(vec![f32::MAX]).unwrap();
    let mut right = Matrix::declare(
        Axis::with_labels(["x"])
            .and_then(|declared_axis| declared_axis.with_name("input"))
            .unwrap(),
        Axis::with_labels(["stress"])
            .and_then(|declared_axis| declared_axis.with_name("response"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    right.with_initializer(vec![2_f32]).unwrap();
    let result = (&operator)
        .matrix_multiplication(&right)
        .write_result_to(NewObject)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&independent)
        .include(&result)
        .prepare(&context)
        .unwrap();
    let expected = prepared.binding_report().outputs[1];
    let error = prepared.instantiate().err().unwrap();
    assert_eq!(error.kind(), ErrorKind::Overflow);
    let message = error.to_string();
    for detail in [
        format!("object {expected}"),
        "matrix multiplication".into(),
        "equation=-1".into(),
        "response=\"stress\"".into(),
    ] {
        assert!(message.contains(&detail), "{message}");
    }
    assert!(!message.contains("object 0"), "{message}");

    let equation = Axis::with_integer_indices(-1..=0)
        .and_then(|declared_axis| declared_axis.with_name("equation"))
        .unwrap();
    let mut operator = Matrix::declare(equation.clone(), equation.with_name("unknown").unwrap())
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    operator.with_initializer(vec![1_f64, 0., 1., 1.]).unwrap();
    let mut right = Vector::declare(equation)
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    right.with_initializer(vec![1_f64, 1.]).unwrap();
    let result = (&operator)
        .upper_triangular_solve(&right)
        .write_result_to(NewObject)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&independent)
        .include(&result)
        .prepare(&context)
        .unwrap();
    let expected = prepared.binding_report().outputs[1];
    let error = prepared.instantiate().err().unwrap();
    assert_eq!(error.kind(), ErrorKind::Domain);
    let message = error.to_string();
    for detail in [
        format!("object {expected}"),
        "upper triangular".into(),
        "equation=0".into(),
        "unknown=-1".into(),
    ] {
        assert!(message.contains(&detail), "{message}");
    }
    assert!(!message.contains("object 0"), "{message}");
    assert_eq!(context.resident_bytes(), 0);
}
