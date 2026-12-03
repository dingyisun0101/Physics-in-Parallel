#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind, NewObject, ThisObject, WriteResultTo,
    domain::{Boolean, Integer, Real},
    execution::{ExecutionContext, ObjectCollection, UpdatePlan},
    initialization, input, real,
    tensor::{Axis, Matrix, Tensor, Vector},
};

/// Deferred and ready forms agree for products, reductions, broadcasts and explicit copies.
#[test]
fn ready_products_reductions_and_supplied_destinations_preserve_index_contracts() {
    let context = ExecutionContext::cpu().unwrap();
    let left = Tensor::<Real>::from_initializer(
        [
            Axis::with_length(2)
                .and_then(|declared_axis| declared_axis.with_name("row"))
                .unwrap(),
            Axis::with_length(3)
                .and_then(|declared_axis| declared_axis.with_name("inner"))
                .unwrap(),
        ],
        input::native_values(vec![1_f32, 2., 3., 4., 5., 6.]),
    )
    .unwrap();
    let right = Tensor::<Real>::from_initializer(
        [
            Axis::with_length(3)
                .and_then(|declared_axis| declared_axis.with_name("inner"))
                .unwrap(),
            Axis::with_length(2)
                .and_then(|declared_axis| declared_axis.with_name("column"))
                .unwrap(),
        ],
        input::native_values(vec![1_f32, 2., 3., 4., 5., 6.]),
    )
    .unwrap();
    let product = (&left)
        .write_result_to(NewObject)
        .contraction(&right, [("inner", "inner")])
        .unwrap();
    let mut destination =
        Tensor::from_initializer(product.axes().to_vec(), initialization::zeros())
            .unwrap()
            .initialize(&context)
            .unwrap();
    let left = left.initialize(&context).unwrap();
    let right = right.initialize(&context).unwrap();
    (&left)
        .write_result_to(&mut destination)
        .contraction(&right, [("inner", "inner")])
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
            .initialize(&context)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[22., 28., 49., 64.]
    );
    let sum = (&left)
        .write_result_to(NewObject)
        .axis_summation(["inner"])
        .unwrap();
    assert_eq!(
        sum.observe().unwrap().native_values::<f32>().unwrap(),
        &[6., 15.]
    );
    assert_eq!(
        (&left)
            .write_result_to(NewObject)
            .summation()
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        21.
    );
    let transposed = (&left)
        .write_result_to(NewObject)
        .axis_permutation(["inner", "row"])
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
        .write_result_to(NewObject)
        .broadcasting(
            [
                Axis::with_length(2)
                    .and_then(|declared_axis| declared_axis.with_name("copy"))
                    .unwrap(),
                sum.axes()[0].clone(),
            ],
            [2],
        )
        .unwrap();
    assert_eq!(
        broadcast.observe().unwrap().native_values::<f32>().unwrap(),
        &[6., 15., 6., 15.]
    );
    let failure = left
        .write_result_to(NewObject)
        .contraction(&right, [("missing", "inner")])
        .err()
        .unwrap();
    assert_eq!(failure.error().kind(), ErrorKind::Indices);
    let mut left = failure.into_source();
    let before = left.observe().unwrap();
    assert_eq!(
        (&mut left)
            .write_result_to(ThisObject)
            .axis_summation(["inner"])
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
    let definition = Matrix::<Real>::from_initializer(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
        input::native_values(vec![1_f32, 2., 3., 4.]),
    )
    .unwrap();
    let mut matrix = definition.initialize(&context).unwrap();
    let scale = real!(2.0).initialize(&context).unwrap();
    (&mut matrix)
        .write_result_to(ThisObject)
        .scalar_multiplication(&scale)
        .unwrap();
    assert_eq!(
        matrix.observe().unwrap().native_values::<f32>().unwrap(),
        &[2., 4., 6., 8.]
    );
    let moved = matrix
        .write_result_to(NewObject)
        .scalar_division(&scale)
        .unwrap();
    assert_eq!(
        moved.observe().unwrap().native_values::<f32>().unwrap(),
        &[1., 2., 3., 4.]
    );
    assert_eq!(
        (&moved)
            .write_result_to(NewObject)
            .transpose()
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[1., 3., 2., 4.]
    );
    let mut vector = Vector::<Integer>::from_initializer(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
        input::native_values(vec![i16::MAX, 1]),
    )
    .unwrap()
    .initialize(&context)
    .unwrap();
    let increments = Vector::from_initializer(
        vector.component_axis().clone(),
        input::native_values(vec![1_i16, 2]),
    )
    .unwrap()
    .initialize(&context)
    .unwrap();
    let failure = vector
        .write_result_to(NewObject)
        .tensor_addition(&increments)
        .err()
        .unwrap();
    assert_eq!(failure.error().kind(), ErrorKind::Overflow);
    vector = failure.into_source();
    vector.write_native_values(&[8_i16, -8]).unwrap();
    let divisors = Vector::from_initializer(
        vector.component_axis().clone(),
        input::native_values(vec![3_i16, 3]),
    )
    .unwrap()
    .initialize(&context)
    .unwrap();
    let quotient = vector
        .write_result_to(NewObject)
        .floor_division(&divisors)
        .unwrap();
    assert_eq!(
        quotient.observe().unwrap().native_values::<i16>().unwrap(),
        &[2, -3]
    );
    let boolean = Vector::<Boolean>::from_initializer(
        Axis::with_labels(["x", "y"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
        input::native_values(vec![true, false]),
    )
    .unwrap()
    .initialize(&context)
    .unwrap();
    assert_eq!(
        boolean
            .write_result_to(NewObject)
            .logical_negation()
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
    let mut vector = Vector::<Real>::from_initializer(
        Axis::with_labels(["x", "y"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
        input::native_values(vec![3_f32, 4.]),
    )
    .unwrap();
    let scale = real!(2.0);
    let scaling = (&mut vector)
        .write_result_to(ThisObject)
        .scalar_multiplication(&scale)
        .unwrap();
    let normalization = (&mut vector)
        .write_result_to(ThisObject)
        .euclidean_normalization()
        .unwrap();
    let mut state = ObjectCollection::new()
        .include(&vector)
        .with_transition(UpdatePlan::ordered((scaling, normalization)))
        .initialize(&context)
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
    let mut owner = Tensor::<Real>::from_initializer(
        [
            Axis::with_length(2)
                .and_then(|declared_axis| declared_axis.with_name("row"))
                .unwrap(),
            Axis::with_labels(["x", "y"])
                .and_then(|declared_axis| declared_axis.with_name("component"))
                .unwrap(),
        ],
        input::native_values(vec![1_f32, 2., 3., 4.]),
    )
    .unwrap()
    .initialize(&context)
    .unwrap();
    let increment = real!(2.0).initialize(&context).unwrap();
    let selection = Selection::new().fix_index("component", "y").unwrap();
    let independent = owner.view(selection.clone()).unwrap().try_clone().unwrap();
    let mut region = owner.view_mut(selection).unwrap();
    (&mut region)
        .write_result_to(ThisObject)
        .scalar_multiplication(&increment)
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
    let negative = real!(-1.0).initialize(&context).unwrap();
    let mut selected = owner
        .view_mut(Selection::new().fix_index("component", "x").unwrap())
        .unwrap();
    (&mut selected)
        .write_result_to(ThisObject)
        .scalar_multiplication(&negative)
        .unwrap();
    assert_eq!(
        (&mut selected)
            .write_result_to(ThisObject)
            .square_root()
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
