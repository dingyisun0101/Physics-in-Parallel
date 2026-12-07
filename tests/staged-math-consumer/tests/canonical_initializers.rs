#![cfg(feature = "cpu")]
use staged_math::{
    MathematicalOperations, NewObject, Result,
    execution::ExecutionContext,
    initialization::{self, InitializerRecipe},
    real,
    scalar::IntegerBounds,
    tensor::{Axis, Matrix, Storage, Tensor},
};

/// A mathematical recipe composes without knowing its eventual component precision.
struct SquaredEntries;
impl InitializerRecipe<Tensor> for SquaredEntries {
    fn define(self, axes: &[Axis]) -> Result<Tensor> {
        let mut entries = Tensor::declare(axes.to_vec())?;
        entries.with_initializer(
            initialization::arithmetic_progression()
                .first_term(real!(1))
                .common_difference(real!(1)),
        )?;
        (&entries)
            .hadamard_product(&entries)
            .write_result_to(NewObject)
    }
}

#[test]
fn canonical_recipes_compose_and_precision_is_selected_only_at_preparation() {
    let context = ExecutionContext::cpu().unwrap();
    for storage in [
        Storage::Diagonal,
        Storage::UpperTriangular,
        Storage::StrictUpperTriangular,
        Storage::LowerTriangular,
        Storage::StrictLowerTriangular,
    ] {
        let axis = Axis::with_integer_indices(-1..=1)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap();
        let mut definition =
            Matrix::declare(axis.clone(), axis.with_name("column").unwrap()).unwrap();
        definition
            .with_initializer(initialization::canonical_entries(storage, SquaredEntries))
            .unwrap();
        let prepared = definition.prepare(&context).unwrap();
        assert_eq!(context.resident_bytes(), 0);
        let narrow = prepared.instantiate().unwrap();
        let wide = definition
            .with_representation::<f64>()
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        assert_eq!(narrow.storage(), storage);
        assert_eq!(narrow.representation_name(), "f32");
        assert_eq!(wide.representation_name(), "f64");
        let mut next = 1_f32;
        let expected: Vec<_> = (0..3)
            .flat_map(|row| (0..3).map(move |column| (row, column)))
            .map(|(row, column)| {
                let canonical = match storage {
                    Storage::Diagonal => row == column,
                    Storage::UpperTriangular => row <= column,
                    Storage::StrictUpperTriangular => row < column,
                    Storage::LowerTriangular => row >= column,
                    Storage::StrictLowerTriangular => row > column,
                    _ => unreachable!(),
                };
                if canonical {
                    let value = next * next;
                    next += 1.;
                    value
                } else {
                    0.
                }
            })
            .collect();
        assert_eq!(
            narrow.observe().unwrap().native_values::<f32>().unwrap(),
            expected
        );
        assert_eq!(
            wide.observe().unwrap().native_values::<f64>().unwrap(),
            expected
                .iter()
                .map(|value| f64::from(*value))
                .collect::<Vec<_>>()
        );
    }
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn million_entry_diagonal_uses_compact_work_and_native_input_is_not_cast() {
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length(1_000_000)
        .and_then(|declared_axis| declared_axis.with_name("row"))
        .unwrap();
    let mut definition = Matrix::declare(axis.clone(), axis.with_name("column").unwrap()).unwrap();
    definition
        .with_initializer(initialization::canonical_entries(
            Storage::Diagonal,
            initialization::zeros(),
        ))
        .unwrap();
    let definition = definition
        .with_integer_bounds(IntegerBounds::inclusive(0_u8..=7).unwrap())
        .unwrap();
    let matrix = definition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(matrix.representation_name(), "u8");
    assert_eq!(context.resident_bytes(), 1_000_000);
    assert_eq!(matrix.observe().unwrap().stored_entry_count(), 1_000_000);
    drop(matrix);
    let axis = Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("row"))
        .unwrap();
    let mut definition = Matrix::declare(axis.clone(), axis.with_name("column").unwrap())
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    definition
        .with_initializer(initialization::canonical_entries(
            Storage::Diagonal,
            vec![2_i16, 7],
        ))
        .unwrap();
    assert!(definition.clone().with_representation::<i32>().is_err());
    let matrix = definition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        matrix.observe().unwrap().native_values::<i16>().unwrap(),
        &[2, 0, 0, 7]
    );
}

#[test]
fn canonical_recipe_validates_shape_cardinality_and_empty_support() {
    let context = ExecutionContext::cpu().unwrap();
    let axes = [
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    ];
    assert!(
        Tensor::declare(axes.clone())
            .and_then(|mut declaration| {
                declaration.with_initializer(initialization::canonical_entries(
                    Storage::Dense,
                    initialization::zeros(),
                ))?;
                Ok(declaration)
            })
            .is_err()
    );
    assert!(
        Tensor::declare(axes.clone())
            .and_then(|mut declaration| {
                declaration.with_initializer(initialization::canonical_entries(
                    Storage::Diagonal,
                    initialization::zeros(),
                ))?;
                Ok(declaration)
            })
            .is_err()
    );
    assert!(
        Tensor::declare(axes.clone())
            .and_then(|mut declaration| {
                declaration.with_initializer(initialization::canonical_entries(
                    Storage::UpperTriangular,
                    vec![1_f32; 4],
                ))?;
                Ok(declaration)
            })
            .is_err()
    );
    let mut matrix = Tensor::declare(axes)
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    matrix
        .with_initializer(initialization::canonical_entries(
            Storage::UpperTriangular,
            vec![1_f32, 2., 3., 4., 5.],
        ))
        .unwrap();
    let matrix = matrix
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        matrix.observe().unwrap().native_values::<f32>().unwrap(),
        &[1., 2., 3., 0., 4., 5.]
    );
    let mut empty = Tensor::declare([
        Axis::with_length(0)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(4)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    ])
    .unwrap();
    empty
        .with_initializer(initialization::canonical_entries(
            Storage::LowerTriangular,
            initialization::ones(),
        ))
        .unwrap();
    let empty = empty
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert!(
        empty
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap()
            .is_empty()
    );
}
