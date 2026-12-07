#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject, ThisObject,
    execution::{ExecutionContext, ObjectCollection, UpdatePlan},
    initialization, real,
    tensor::{Axis, Matrix, Tensor, Vector},
};

/// Deferred and ready forms agree for products, reductions, broadcasts and explicit copies.
#[test]
fn ready_products_reductions_and_supplied_destinations_preserve_index_contracts() {
    let context = ExecutionContext::cpu().unwrap();
    let mut left = Tensor::declare([
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("inner"))
            .unwrap(),
    ])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    left.with_initializer(vec![1_f32, 2., 3., 4., 5., 6.])
        .unwrap();
    let mut right = Tensor::declare([
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("inner"))
            .unwrap(),
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    ])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    right
        .with_initializer(vec![1_f32, 2., 3., 4., 5., 6.])
        .unwrap();
    let product = (&left)
        .contraction(&right, [("inner", "inner")])
        .write_result_to(NewObject)
        .unwrap();
    let mut destination = Tensor::declare(product.axes().to_vec()).unwrap();
    destination
        .with_initializer(initialization::zeros())
        .unwrap();
    let mut destination = destination
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let left = left
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let right = right
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&left)
        .contraction(&right, [("inner", "inner")])
        .write_result_to(&mut destination)
        .unwrap();
    assert_eq!(
        destination
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[22., 28., 49., 64.]
    );
    assert_eq!(
        product
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[22., 28., 49., 64.]
    );
    let sum = (&left)
        .axis_summation(["inner"])
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        sum.observe().unwrap().native_values::<f32>().unwrap(),
        &[6., 15.]
    );
    assert_eq!(
        (&left)
            .summation()
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        21.
    );
    let transposed = (&left)
        .axis_permutation(["inner", "row"])
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        transposed
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[1., 4., 2., 5., 3., 6.]
    );
    let broadcast = (&sum)
        .broadcasting(
            [
                Axis::with_length(2)
                    .and_then(|declared_axis| declared_axis.with_name("copy"))
                    .unwrap(),
                sum.axes()[0].clone(),
            ],
            [2],
        )
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        broadcast.observe().unwrap().native_values::<f32>().unwrap(),
        &[6., 15., 6., 15.]
    );
    let failure = left
        .contraction(&right, [("missing", "inner")])
        .write_result_to(NewObject)
        .err()
        .unwrap();
    assert_eq!(failure.error().kind(), ErrorKind::Indices);
    let mut left = failure.into_source();
    let before = left.observe().unwrap();
    assert_eq!(
        (&mut left)
            .axis_summation(["inner"])
            .write_result_to(ThisObject)
            .unwrap_err()
            .kind(),
        ErrorKind::Indices
    );
    assert_eq!(
        left.observe().unwrap().native_values::<f32>().unwrap(),
        before.native_values::<f32>().unwrap()
    );
}

/// Ranked wrappers expose the same scalar actions, ownership recovery and domain restrictions.
#[test]
fn ranked_ownership_scalar_actions_and_specialized_domains_are_uniform() {
    let context = ExecutionContext::cpu().unwrap();
    let mut definition = Matrix::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    definition
        .with_initializer(vec![1_f32, 2., 3., 4.])
        .unwrap();
    let mut matrix = definition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut scale = staged_math::scalar::Scalar::declare().unwrap();
    scale.with_initializer(real!(2.0)).unwrap();
    let scale = scale
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&mut matrix)
        .scalar_multiplication(&scale)
        .write_result_to(ThisObject)
        .unwrap();
    assert_eq!(
        matrix.observe().unwrap().native_values::<f32>().unwrap(),
        &[2., 4., 6., 8.]
    );
    let moved = matrix
        .scalar_division(&scale)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        moved.observe().unwrap().native_values::<f32>().unwrap(),
        &[1., 2., 3., 4.]
    );
    assert_eq!(
        (&moved)
            .transpose()
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[1., 3., 2., 4.]
    );
    let mut vector = Vector::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<i16>()
    .unwrap();
    vector.with_initializer(vec![i16::MAX, 1]).unwrap();
    let mut vector = vector
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut increments = Vector::declare(vector.component_axis().clone())
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    increments.with_initializer(vec![1_i16, 2]).unwrap();
    let increments = increments
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let failure = vector
        .tensor_addition(&increments)
        .write_result_to(NewObject)
        .err()
        .unwrap();
    assert_eq!(failure.error().kind(), ErrorKind::Overflow);
    vector = failure.into_source();
    vector.write_native_values(&[8_i16, -8]).unwrap();
    let mut divisors = Vector::declare(vector.component_axis().clone())
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    divisors.with_initializer(vec![3_i16, 3]).unwrap();
    let divisors = divisors
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let quotient = vector
        .floor_division(&divisors)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        quotient.observe().unwrap().native_values::<i16>().unwrap(),
        &[2, -3]
    );
    let mut boolean = Vector::declare(
        Axis::with_labels(["x", "y"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<bool>()
    .unwrap();
    boolean.with_initializer(vec![true, false]).unwrap();
    let boolean = boolean
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        boolean
            .logical_negation()
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<bool>()
            .unwrap(),
        &[false, true]
    );
}

/// Ranked update forwarding participates in retained execution without object-specific engines.
#[test]
fn ranked_scalar_actions_and_normalization_attach_to_a_retained_transition() {
    let context = ExecutionContext::cpu().unwrap();
    let mut vector = Vector::declare(
        Axis::with_labels(["x", "y"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    vector.with_initializer(vec![3_f32, 4.]).unwrap();
    let mut scale = staged_math::scalar::Scalar::declare().unwrap();
    scale.with_initializer(real!(2.0)).unwrap();
    let scaling = (&mut vector)
        .scalar_multiplication(&scale)
        .write_result_to(ThisObject)
        .unwrap();
    let normalization = (&mut vector)
        .euclidean_normalization()
        .write_result_to(ThisObject)
        .unwrap();
    let mut state = ObjectCollection::new()
        .include(&vector)
        .with_transition(UpdatePlan::ordered((scaling, normalization)))
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    state.execute().unwrap();
    assert_eq!(
        state
            .observe(&vector)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[0.6, 0.8]
    );
}

/// Strided selected arithmetic updates only its borrowed region and rejects partial failures.
#[test]
fn selected_ready_arithmetic_keeps_the_owner_and_lifetime_bounds() {
    use staged_math::tensor::Selection;
    let context = ExecutionContext::cpu().unwrap();
    let mut owner = Tensor::declare([
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_labels(["x", "y"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    ])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    owner.with_initializer(vec![1_f32, 2., 3., 4.]).unwrap();
    let mut owner = owner
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut increment = staged_math::scalar::Scalar::declare().unwrap();
    increment.with_initializer(real!(2.0)).unwrap();
    let increment = increment
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let selection = Selection::new().fix_index("component", "y").unwrap();
    let independent = owner.view(selection.clone()).unwrap().try_clone().unwrap();
    let mut region = owner.view_mut(selection).unwrap();
    (&mut region)
        .scalar_multiplication(&increment)
        .write_result_to(ThisObject)
        .unwrap();
    drop(region);
    assert_eq!(
        owner.observe().unwrap().native_values::<f32>().unwrap(),
        &[1., 4., 3., 8.]
    );
    assert_eq!(
        independent
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[2., 4.]
    );
    let mut negative = staged_math::scalar::Scalar::declare().unwrap();
    negative.with_initializer(real!(-1.0)).unwrap();
    let negative = negative
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut selected = owner
        .view_mut(Selection::new().fix_index("component", "x").unwrap())
        .unwrap();
    (&mut selected)
        .scalar_multiplication(&negative)
        .write_result_to(ThisObject)
        .unwrap();
    assert_eq!(
        (&mut selected)
            .square_root()
            .write_result_to(ThisObject)
            .unwrap_err()
            .kind(),
        ErrorKind::Domain
    );
    drop(selected);
    assert_eq!(
        owner.observe().unwrap().native_values::<f32>().unwrap(),
        &[-1., 4., -3., 8.]
    );
}
