//! Mathematical argument positions work independently of optional axis names.
#![cfg(feature = "cpu")]
use staged_math::{
    MathematicalOperations, NewObject, ThisObject,
    domain::{Axis, Selection},
    execution::ExecutionContext,
    tensor::{Matrix, Tensor, Vector},
};

#[test]
fn unnamed_views_preserve_argument_roles_and_native_writes() {
    let context = ExecutionContext::cpu().unwrap();
    let mut values =
        Tensor::declare([Axis::with_length(2).unwrap(), Axis::with_length(3).unwrap()])
            .unwrap()
            .with_representation::<i16>()
            .unwrap();
    values.with_initializer(vec![1_i16, 2, 3, 4, 5, 6]).unwrap();
    let mut state = values
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let second_row = state
        .view(Selection::new().fix_index(1, 2).unwrap())
        .unwrap();
    assert_eq!(second_row.axes().len(), 1);
    assert_eq!(
        second_row
            .observe()
            .unwrap()
            .native_values::<i16>()
            .unwrap(),
        [4, 5, 6]
    );
    drop(second_row);
    state
        .write_native_element([(1, 2.into()), (2, 3.into())], 9_i16)
        .unwrap();
    assert_eq!(
        state.observe().unwrap().native_values::<i16>().unwrap(),
        [1, 2, 3, 4, 5, 9]
    );
    let regions = state
        .split_views_mut([
            Selection::new().fix_index(1, 1).unwrap(),
            Selection::new().fix_index(1, 2).unwrap(),
        ])
        .unwrap();
    assert_eq!(regions.len(), 2);
}

#[test]
fn unnamed_matrix_products_and_permutations_use_mathematical_positions() {
    let context = ExecutionContext::cpu().unwrap();
    let mut matrix = Matrix::declare(Axis::with_length(2).unwrap(), Axis::with_length(3).unwrap())
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    matrix.with_initializer(vec![1_i16, 2, 3, 4, 5, 6]).unwrap();
    let transpose = (&matrix).transpose().write_result_to(NewObject).unwrap();
    let result = (&matrix)
        .matrix_multiplication(&transpose)
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        result.observe().unwrap().native_values::<i16>().unwrap(),
        [14, 32, 32, 77]
    );
    let permuted = matrix
        .as_tensor()
        .axis_permutation([2, 1])
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        permuted.observe().unwrap().native_values::<i16>().unwrap(),
        [1, 4, 2, 5, 3, 6]
    );
}

#[test]
fn names_and_positions_are_independent_and_duplicate_aliases_error() {
    let row = Axis::with_length(2).unwrap().with_name("row").unwrap();
    let column = Axis::with_length(2).unwrap();
    assert_eq!(column.name(), None);
    assert_eq!(row.name(), Some("row"));
    assert!(row.with_name("").is_err());
    assert!(Selection::new().fix_index(0, 1).is_err());
    assert!(Selection::new().fix_index(-1, 1).is_err());
    let mut values = Tensor::declare([row, column])
        .unwrap()
        .with_representation::<i8>()
        .unwrap();
    values.with_initializer(vec![1_i8; 4]).unwrap();
    let duplicate = Selection::new()
        .fix_index("row", 1)
        .unwrap()
        .fix_index(1, 1)
        .unwrap();
    assert!(values.view(duplicate).is_err());
    assert!(
        values
            .view(Selection::new().fix_index(3, 1).unwrap())
            .is_err()
    );
}

#[cfg(feature = "transforms")]
#[test]
fn fourier_selection_keeps_zero_frequency_labels_separate_from_axis_positions() {
    use staged_math::{
        algorithm::fourier::FourierNormalization,
        domain::{Complex, Real},
    };
    let context = ExecutionContext::cpu().unwrap();
    let signal_axis = Axis::with_length(4).unwrap();
    let mut signal = Tensor::declare([signal_axis.clone()])
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    signal.with_initializer(vec![1_f32, 2., 3., 4.]).unwrap();
    let spectrum = (&signal)
        .discrete_fourier_transform(
            1,
            Axis::with_integer_indices(0..=2).unwrap(),
            FourierNormalization::Inverse,
        )
        .write_result_to(NewObject.codomain::<Complex>())
        .unwrap();
    let reconstructed = (&spectrum)
        .inverse_discrete_fourier_transform(1, signal_axis, FourierNormalization::Inverse)
        .write_result_to(NewObject.codomain::<Real>())
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        reconstructed
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [1., 2., 3., 4.]
    );
}

#[cfg(feature = "serde")]
#[test]
fn persistence_retains_absent_names_and_custom_mathematical_indices() {
    let original = Axis::with_integer_indices(-2..=2).unwrap();
    let encoded = serde_json::to_vec(&original).unwrap();
    let restored: Axis = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(restored, original);
    assert_eq!(restored.name(), None);
}
#[test]
fn broadcasting_uses_explicit_argument_maps_even_when_names_suggest_another_map() {
    let context = ExecutionContext::cpu().unwrap();
    let named = Axis::with_length(2)
        .unwrap()
        .with_name("component")
        .unwrap();
    let mut source = Tensor::declare([named.clone()])
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    source.with_initializer(vec![1_f32, 2.]).unwrap();
    let target = [named.clone(), named.with_name("copy").unwrap()];
    let broadcast = (&source)
        .broadcasting(target.clone(), [2])
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        broadcast
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[1., 2., 1., 2.]
    );
    let source = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let broadcast = (&source)
        .broadcasting(target.clone(), ["copy"])
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        broadcast.observe().unwrap().native_values::<f32>().unwrap(),
        &[1., 2., 1., 2.]
    );
    assert!(
        (&source)
            .broadcasting(target.clone(), [0_usize; 0])
            .write_result_to(NewObject)
            .is_err()
    );
    assert!(
        (&source)
            .broadcasting(target.clone(), [3])
            .write_result_to(NewObject)
            .is_err()
    );
    assert!(
        (&broadcast)
            .broadcasting(target, [1, 1])
            .write_result_to(NewObject)
            .is_err()
    );
}

#[test]
fn matrix_and_selected_ready_scaling_accept_positions_without_names() {
    let context = ExecutionContext::cpu().unwrap();
    let mut matrix = Matrix::declare(Axis::with_length(2).unwrap(), Axis::with_length(2).unwrap())
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    matrix.with_initializer(vec![1_f32, 2., 3., 4.]).unwrap();
    let mut scales = Vector::declare(Axis::with_length(2).unwrap())
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    scales.with_initializer(vec![10_f32, 20.]).unwrap();
    let scaled = (&matrix)
        .axis_scalar_multiplication(2, &scales)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        scaled
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[10., 20., 60., 80.]
    );
    let mut matrix = matrix
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut selected_scale = Tensor::declare([Axis::with_length(1).unwrap()])
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    selected_scale.with_initializer(vec![10_f32]).unwrap();
    let selected_scale = selected_scale
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    {
        let mut selected = matrix
            .view_mut(Selection::new().select_range(1, 1..=1).unwrap())
            .unwrap();
        (&mut selected)
            .axis_scalar_multiplication(2, &selected_scale)
            .write_result_to(ThisObject)
            .unwrap();
    }
    assert_eq!(
        matrix.observe().unwrap().native_values::<f32>().unwrap(),
        &[10., 20., 3., 4.]
    );
}
