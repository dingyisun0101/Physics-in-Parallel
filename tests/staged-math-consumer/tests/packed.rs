#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject, ThisObject,
    execution::{ExecutionContext, ObjectCollection, UpdatePlan},
    initialization, input,
    scalar::ComplexValue,
    tensor::{Axis, Index, Matrix, Selection, Storage, Tensor},
};

const FORMATS: [Storage; 5] = [
    Storage::Diagonal,
    Storage::UpperTriangular,
    Storage::StrictUpperTriangular,
    Storage::LowerTriangular,
    Storage::StrictLowerTriangular,
];

fn supported(format: Storage, row: usize, column: usize) -> bool {
    match format {
        Storage::Diagonal => row == column,
        Storage::UpperTriangular => row <= column,
        Storage::StrictUpperTriangular => row < column,
        Storage::LowerTriangular => row >= column,
        Storage::StrictLowerTriangular => row > column,
        _ => unreachable!(),
    }
}
fn axes(rows: usize, columns: usize) -> [Axis; 2] {
    [
        Axis::with_length(rows)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(columns)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    ]
}

#[test]
fn compact_owners_cover_every_native_width_without_casts_or_sparse_dependency() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($r:ty, $zero:expr, $value:expr) => {{
            for format in FORMATS {
                let values = (0..9)
                    .map(|position| {
                        if supported(format, position / 3, position % 3) {
                            $value
                        } else {
                            $zero
                        }
                    })
                    .collect::<Vec<$r>>();
                let mut definition = Matrix::declare(axes(3, 3)[0].clone(), axes(3, 3)[1].clone())
                    .unwrap()
                    .with_representation::<$r>()
                    .unwrap();
                definition.with_initializer(values.clone()).unwrap();
                let definition = definition.with_storage(format).unwrap();
                let prepared = definition.prepare(&context).unwrap();
                assert_eq!(context.resident_bytes(), 0);
                let mut ready = prepared.instantiate().unwrap();
                let independent = prepared.instantiate().unwrap();
                let count = (0..9)
                    .filter(|position| supported(format, position / 3, position % 3))
                    .count();
                assert_eq!(ready.storage(), format);
                assert_eq!(
                    context.resident_bytes(),
                    2 * count * std::mem::size_of::<$r>()
                );
                let observed = ready.observe().unwrap();
                assert_eq!(observed.stored_entry_count(), count);
                assert_eq!(observed.native_values::<$r>().unwrap(), values);
                {
                    let saved = independent.encoded_object().unwrap();
                    assert_eq!(saved.schema_version(), input::ENCODED_OBJECT_SCHEMA_VERSION);
                    assert_eq!(saved.compact_storage(), Some(format));
                    assert_eq!(
                        saved.encoded_bytes().len(),
                        count * std::mem::size_of::<$r>()
                    );
                    let restored = (|| -> staged_math::Result<staged_math::tensor::Tensor> {
                        let source = &saved;
                        let declaration =
                            staged_math::tensor::Tensor::declare(source.axes().to_vec())?;
                        let mut declaration = declaration.with_representation::<$r>()?;
                        declaration.with_initializer(source.clone())?;
                        Ok(declaration)
                    })()
                    .unwrap()
                    .prepare(&context)
                    .and_then(|prepared| prepared.instantiate())
                    .unwrap();
                    assert_eq!(restored.storage(), format);
                    assert_eq!(
                        restored.observe().unwrap().native_values::<$r>().unwrap(),
                        values
                    );
                }
                assert_eq!(observed.stored_entry_count(), count);
                assert_eq!(ready.try_clone_as::<$r>().unwrap().storage(), format);
                ready.write_native_values(&[$zero; 9]).unwrap();
                assert_eq!(
                    independent
                        .observe()
                        .unwrap()
                        .native_values::<$r>()
                        .unwrap(),
                    values
                );
                let dense = independent.try_clone_with_storage(Storage::Dense).unwrap();
                assert_eq!(
                    dense.observe().unwrap().native_values::<$r>().unwrap(),
                    values
                );
                let packed = dense.try_clone_with_storage(format).unwrap();
                assert_eq!(
                    packed.observe().unwrap().native_values::<$r>().unwrap(),
                    values
                );
                drop((ready, independent, dense, packed));
                assert_eq!(context.resident_bytes(), 0);
            }
        }};
    }
    check!(i8, 0_i8, -7_i8);
    check!(i16, 0_i16, -7_i16);
    check!(i32, 0_i32, -7_i32);
    check!(i64, 0_i64, -7_i64);
    check!(i128, 0_i128, i128::MIN);
    check!(isize, 0_isize, -7_isize);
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
        ComplexValue::new(-2_f32, 3.)
    );
    check!(
        ComplexValue<f64>,
        ComplexValue::new(0_f64, 0.),
        ComplexValue::new(-2_f64, 3.)
    );
}

#[test]
fn rectangular_empty_and_singleton_support_matches_independent_coordinates() {
    let context = ExecutionContext::cpu().unwrap();
    for (rows, columns) in [
        (0, 0),
        (0, 4),
        (4, 0),
        (1, 1),
        (1, 4),
        (4, 1),
        (2, 5),
        (5, 2),
        (4, 4),
    ] {
        for format in FORMATS {
            if format == Storage::Diagonal && rows != columns {
                continue;
            }
            let values = (0..rows)
                .flat_map(|row| {
                    (0..columns).map(move |column| {
                        if supported(format, row, column) {
                            (row * 7 + column + 1) as i32
                        } else {
                            0
                        }
                    })
                })
                .collect::<Vec<_>>();
            let mut definition = Tensor::declare(axes(rows, columns))
                .unwrap()
                .with_representation::<i32>()
                .unwrap();
            definition.with_initializer(values.clone()).unwrap();
            let definition = definition.with_storage(format).unwrap();
            let ready = definition
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let observation = ready.observe().unwrap();
            assert_eq!(observation.native_values::<i32>().unwrap(), values);
            assert_eq!(
                observation.stored_entry_count(),
                (0..rows)
                    .flat_map(|row| (0..columns).map(move |column| (row, column)))
                    .filter(|&(row, column)| supported(format, row, column))
                    .count()
            );
        }
    }
    for format in FORMATS {
        assert_eq!(
            Tensor::declare([Axis::with_length(3)
                .and_then(|declared_axis| declared_axis.with_name("entry"))
                .unwrap()])
            .and_then(|mut declaration| {
                declaration.with_initializer(initialization::zeros())?;
                Ok(declaration)
            })
            .unwrap()
            .with_storage(format)
            .unwrap()
            .prepare(&context)
            .err()
            .unwrap()
            .kind(),
            ErrorKind::Indices
        );
    }
    let mut wrong_diagonal = Tensor::declare(axes(2, 3)).unwrap();
    wrong_diagonal
        .with_initializer(initialization::zeros())
        .unwrap();
    let wrong_diagonal = wrong_diagonal.with_storage(Storage::Diagonal).unwrap();
    assert_eq!(
        wrong_diagonal.prepare(&context).err().unwrap().kind(),
        ErrorKind::Indices
    );
}

#[test]
fn structural_failures_are_transactional_and_include_original_coordinates() {
    let context = ExecutionContext::cpu().unwrap();
    let mut definition = Tensor::declare(axes(2, 2))
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    definition
        .with_initializer(vec![1_f32, 2., 0., 3.])
        .unwrap();
    let definition = definition.with_storage(Storage::UpperTriangular).unwrap();
    let mut ready = definition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let error = ready.write_native_values(&[9_f32, 8., 7., 6.]).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Domain);
    assert!(error.to_string().contains("row=2"), "{error}");
    assert!(error.to_string().contains("column=1"), "{error}");
    assert_eq!(
        ready.observe().unwrap().native_values::<f32>().unwrap(),
        &[1., 2., 0., 3.]
    );
    assert_eq!(
        ready
            .write_native_element(
                [("row", Index::Integer(2)), ("column", Index::Integer(1))],
                -0_f32
            )
            .unwrap_err()
            .kind(),
        ErrorKind::Domain
    );
    ready
        .write_native_element(
            [("row", Index::Integer(1)), ("column", Index::Integer(2))],
            -0_f32,
        )
        .unwrap();
    assert_eq!(
        ready.observe().unwrap().native_values::<f32>().unwrap()[1].to_bits(),
        (-0_f32).to_bits()
    );
    let mut conflicting = Tensor::declare(axes(2, 2))
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    conflicting
        .with_initializer(vec![0_f32, 0., -0., 0.])
        .unwrap();
    let conflicting = conflicting.with_storage(Storage::UpperTriangular).unwrap();
    assert_eq!(
        conflicting
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Domain
    );
}

#[test]
fn views_permutations_and_retained_writes_keep_the_original_owner_support() {
    let context = ExecutionContext::cpu().unwrap();
    let mut definition = Tensor::declare(axes(3, 3))
        .unwrap()
        .with_representation::<i32>()
        .unwrap();
    definition
        .with_initializer(vec![1_i32, 2, 3, 0, 4, 5, 0, 0, 6])
        .unwrap();
    let mut definition = definition.with_storage(Storage::UpperTriangular).unwrap();
    let transposed = definition.permuted_view(["column", "row"]).unwrap();
    let selected = transposed
        .view(Selection::new().fix_index("column", 2).unwrap())
        .unwrap();
    let collection = ObjectCollection::new()
        .include(&definition)
        .include(&selected)
        .prepare(&context)
        .unwrap()
        .instantiate()
        .unwrap();
    assert_eq!(
        collection
            .observe(&selected)
            .unwrap()
            .native_values::<i32>()
            .unwrap(),
        &[2, 4, 0]
    );
    let mut addend = Tensor::declare(axes(3, 3))
        .unwrap()
        .with_representation::<i32>()
        .unwrap();
    addend
        .with_initializer(vec![1_i32, 2, 3, 0, 4, 5, 0, 0, 6])
        .unwrap();
    let update = (&mut definition)
        .tensor_addition(&addend)
        .write_result_to(ThisObject)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&definition)
        .with_transition(UpdatePlan::ordered((update,)))
        .prepare(&context)
        .unwrap();
    let mut run = prepared.instantiate().unwrap();
    run.execute().unwrap();
    assert_eq!(
        run.observe(&definition)
            .unwrap()
            .native_values::<i32>()
            .unwrap(),
        &[2, 4, 6, 0, 8, 10, 0, 0, 12]
    );
    let mut ready = definition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut views = ready
        .split_views_mut([
            Selection::new().fix_index("row", 1).unwrap(),
            Selection::new().fix_index("row", 2).unwrap(),
        ])
        .unwrap();
    views[0].write_native_values(&[8_i32, 9, 10]).unwrap();
    assert!(views[1].write_native_values(&[7_i32, 4, 5]).is_err());
    drop(views);
    assert_eq!(
        ready.observe().unwrap().native_values::<i32>().unwrap(),
        &[8, 9, 10, 0, 4, 5, 0, 0, 6]
    );
}

#[test]
fn a_million_diagonal_entries_do_not_allocate_or_observe_a_trillion_zeros() {
    let context = ExecutionContext::cpu().unwrap();
    let mut ready = Tensor::declare(axes(1_000_000, 1_000_000)).unwrap();
    ready.with_initializer(initialization::zeros()).unwrap();
    let mut ready = ready
        .with_storage(Storage::Diagonal)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(context.resident_bytes(), 4_000_000);
    ready
        .write_native_element(
            [
                ("row", Index::Integer(999_999)),
                ("column", Index::Integer(999_999)),
            ],
            4_f32,
        )
        .unwrap();
    assert_eq!(
        ready
            .observe_element([
                ("row", Index::Integer(999_999)),
                ("column", Index::Integer(999_999))
            ])
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        4.
    );
    assert_eq!(
        ready
            .observe_element([
                ("row", Index::Integer(999_999)),
                ("column", Index::Integer(1))
            ])
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        0.
    );
    assert_eq!(context.resident_bytes(), 4_000_000);
    let independent = ready.try_clone().unwrap();
    assert_eq!(context.resident_bytes(), 8_000_000);
    assert_eq!(
        independent
            .observe_element([
                ("row", Index::Integer(999_999)),
                ("column", Index::Integer(999_999))
            ])
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        4.
    );
}

#[test]
fn algebra_and_destinations_preserve_structure_or_require_an_explicit_conversion() {
    let context = ExecutionContext::cpu().unwrap();
    let mut left = Matrix::declare(axes(2, 2)[0].clone(), axes(2, 2)[1].clone())
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    left.with_initializer(vec![1_i16, 2, 0, 3]).unwrap();
    let left = left.with_storage(Storage::UpperTriangular).unwrap();
    let mut right = Matrix::declare(axes(2, 2)[0].clone(), axes(2, 2)[1].clone())
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    right.with_initializer(vec![2_i16, 1, 0, 4]).unwrap();
    let right = right.with_storage(Storage::UpperTriangular).unwrap();
    let definition = (&left)
        .matrix_multiplication(&right)
        .write_result_to(NewObject)
        .unwrap();
    let product = definition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(product.storage(), Storage::UpperTriangular);
    assert_eq!(
        product.observe().unwrap().native_values::<i16>().unwrap(),
        &[2, 9, 0, 12]
    );
    let mut ready_left = left
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let ready_right = right
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut destination = product.try_clone_with_storage(Storage::Dense).unwrap();
    (&ready_left)
        .matrix_multiplication(&ready_right)
        .write_result_to(&mut destination)
        .unwrap();
    assert_eq!(destination.storage(), Storage::Dense);
    assert_eq!(
        destination
            .observe()
            .unwrap()
            .native_values::<i16>()
            .unwrap(),
        &[2, 9, 0, 12]
    );
    (&mut ready_left)
        .matrix_multiplication(&ready_right)
        .write_result_to(ThisObject)
        .unwrap();
    assert_eq!(ready_left.storage(), Storage::UpperTriangular);
    assert_eq!(
        ready_left
            .observe()
            .unwrap()
            .native_values::<i16>()
            .unwrap(),
        &[2, 9, 0, 12]
    );
    let mut general = Matrix::declare(axes(2, 2)[0].clone(), axes(2, 2)[1].clone())
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    general.with_initializer(vec![1_i16, 0, 1, 1]).unwrap();
    let general = general
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&ready_left)
            .matrix_multiplication(&general)
            .write_result_to(NewObject)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Domain
    );
    let dense = ready_left.try_clone_with_storage(Storage::Dense).unwrap();
    let result = (&dense)
        .matrix_multiplication(&general)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        result.observe().unwrap().native_values::<i16>().unwrap(),
        &[11, 9, 12, 12]
    );
    assert_eq!(
        ready_left
            .observe()
            .unwrap()
            .native_values::<i16>()
            .unwrap(),
        &[2, 9, 0, 12]
    );
}

#[test]
fn explicit_zero_support_does_not_erase_signed_zeros_or_silently_change_persistence() {
    let context = ExecutionContext::cpu().unwrap();
    let mut ready = Tensor::declare(axes(2, 2))
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    ready.with_initializer(vec![-0_f64, 0., 0., 3.]).unwrap();
    let mut ready = ready
        .with_storage(Storage::Diagonal)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let observation = ready.observe().unwrap();
    let entries = observation.stored_entries::<f64>().unwrap();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].native_value().to_bits(), (-0_f64).to_bits());
    assert_eq!(
        observation.stored_entries::<f32>().unwrap_err().kind(),
        ErrorKind::Representation
    );
    let saved = ready.encoded_object().unwrap();
    let restored = (|| -> staged_math::Result<staged_math::tensor::Tensor> {
        let source = &saved;
        let declaration = staged_math::tensor::Tensor::declare(source.axes().to_vec())?;
        let mut declaration = declaration.with_representation::<f64>()?;
        declaration.with_initializer(source.clone())?;
        Ok(declaration)
    })()
    .unwrap()
    .prepare(&context)
    .and_then(|prepared| prepared.instantiate())
    .unwrap();
    assert_eq!(restored.storage(), Storage::Diagonal);
    assert_eq!(
        restored.observe().unwrap().native_values::<f64>().unwrap()[0].to_bits(),
        (-0_f64).to_bits()
    );
    ready.write_native_values(&[2_f64, 0., 0., 4.]).unwrap();
    assert_eq!(entries[0].native_value().to_bits(), (-0_f64).to_bits());
    let dense = ready.try_clone_with_storage(Storage::Dense).unwrap();
    let encoded = dense.encoded_object().unwrap();
    let restored = (|| -> staged_math::Result<staged_math::tensor::Tensor> {
        let source = &encoded;
        let declaration = staged_math::tensor::Tensor::declare(source.axes().to_vec())?;
        let mut declaration = declaration.with_representation::<f64>()?;
        declaration.with_initializer(source.clone())?;
        Ok(declaration)
    })()
    .unwrap()
    .with_storage(Storage::Diagonal)
    .unwrap()
    .prepare(&context)
    .and_then(|prepared| prepared.instantiate())
    .unwrap();
    assert_eq!(
        restored.observe().unwrap().native_values::<f64>().unwrap(),
        &[2., 0., 0., 4.]
    );
}

#[test]
fn minimal_integer_binding_checks_canonical_values_and_one_background_witness() {
    use staged_math::scalar::IntegerBounds;
    let context = ExecutionContext::cpu().unwrap();
    let mut definition = Tensor::declare(axes(1_000_000, 1_000_000)).unwrap();
    definition
        .with_initializer(initialization::zeros())
        .unwrap();
    let definition = definition
        .with_integer_bounds(IntegerBounds::inclusive(0..=7).unwrap())
        .unwrap()
        .with_storage(Storage::Diagonal)
        .unwrap();
    let ready = definition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(ready.representation_name(), "u8");
    assert_eq!(context.resident_bytes(), 1_000_000);
    for format in FORMATS {
        let shape = axes(3, 3);
        let values = (0..9)
            .map(|p| {
                if supported(format, p / 3, p % 3) {
                    1_u8
                } else {
                    0
                }
            })
            .collect::<Vec<_>>();
        let mut invalid = Tensor::declare(shape)
            .unwrap()
            .with_representation::<u8>()
            .unwrap();
        invalid.with_initializer(values).unwrap();
        let invalid = invalid
            .with_integer_bounds(IntegerBounds::inclusive(1..=7).unwrap())
            .unwrap()
            .with_storage(format)
            .unwrap();
        let error = invalid
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap();
        assert_eq!(error.kind(), ErrorKind::Domain);
        let expected = match format {
            Storage::Diagonal | Storage::LowerTriangular => "row=1, column=2",
            Storage::UpperTriangular => "row=2, column=1",
            _ => "row=1, column=1",
        };
        assert!(error.to_string().contains(expected), "{format:?}: {error}");
        let mut values = (0..9)
            .map(|p| {
                if supported(format, p / 3, p % 3) {
                    1_u8
                } else {
                    0
                }
            })
            .collect::<Vec<_>>();
        let first = values.iter().position(|value| *value == 1).unwrap();
        values[first] = 8;
        let mut invalid = Tensor::declare(axes(3, 3))
            .unwrap()
            .with_representation::<u8>()
            .unwrap();
        invalid.with_initializer(values).unwrap();
        let invalid = invalid
            .with_integer_bounds(IntegerBounds::inclusive(0..=7).unwrap())
            .unwrap()
            .with_storage(format)
            .unwrap();
        let error = invalid
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap();
        assert_eq!(error.kind(), ErrorKind::Domain);
        assert!(
            error
                .to_string()
                .contains(&format!("row={}, column={}", first / 3 + 1, first % 3 + 1)),
            "{error}"
        );
    }
    assert_eq!(context.resident_bytes(), 1_000_000);
}

#[test]
fn scalar_and_vector_results_do_not_inherit_matrix_only_support_from_a_borrow() {
    use staged_math::{scalar::Scalar, tensor::Vector};
    let context = ExecutionContext::cpu().unwrap();
    let mut matrix = Matrix::declare(axes(2, 2)[0].clone(), axes(2, 2)[1].clone())
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    matrix.with_initializer(vec![1_i16, 2, 0, 3]).unwrap();
    let matrix = matrix.with_storage(Storage::UpperTriangular).unwrap();
    let entry = matrix.element_view(1, 2).unwrap();
    let mut increment = Scalar::declare()
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    increment.with_initializer(1_i16).unwrap();
    let sum = (&entry)
        .scalar_addition(&increment)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        sum.prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<i16>()
            .unwrap(),
        3
    );
    let ready_entry = entry
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let ready_increment = increment
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let ready_sum = (&ready_entry)
        .scalar_addition(&ready_increment)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        ready_sum.observe().unwrap().native_value::<i16>().unwrap(),
        3
    );
    assert_eq!(
        ready_entry
            .try_clone()
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<i16>()
            .unwrap(),
        2
    );
    let row = Vector::from_tensor(
        &matrix
            .as_tensor()
            .view(Selection::new().fix_index("row", 1).unwrap())
            .unwrap(),
    )
    .unwrap();
    let mut increments = Vector::declare(row.component_axis().clone())
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    increments.with_initializer(vec![1_i16, 1]).unwrap();
    let sum = (&row)
        .tensor_addition(&increments)
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(sum.storage(), Storage::Dense);
    assert_eq!(
        sum.observe().unwrap().native_values::<i16>().unwrap(),
        &[2, 3]
    );
    assert_eq!(
        matrix
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .storage(),
        Storage::UpperTriangular
    );
}

#[test]
fn zero_preserving_unary_operations_keep_structural_zeros_and_cast_canonical_entries_only() {
    let context = ExecutionContext::cpu().unwrap();
    let mut definition = Tensor::declare(axes(1_000_000, 1_000_000)).unwrap();
    definition
        .with_initializer(initialization::canonical_entries(
            Storage::Diagonal,
            initialization::constant(staged_math::real!(2)),
        ))
        .unwrap();
    let definition = definition.with_representation::<f64>().unwrap();
    let source = definition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let negated = (&source).negation().write_result_to(NewObject).unwrap();
    assert_eq!(negated.storage(), Storage::Diagonal);
    assert_eq!(
        negated
            .observe_element([("row", 1.into()), ("column", 2.into())])
            .unwrap()
            .native_value::<f64>()
            .unwrap()
            .to_bits(),
        0_f64.to_bits()
    );
    assert_eq!(
        negated
            .observe_element([("row", 1.into()), ("column", 1.into())])
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        -2.
    );
    let converted = source.try_clone_exact_as::<f32>().unwrap();
    assert_eq!(converted.storage(), Storage::Diagonal);
    assert_eq!(converted.representation_name(), "f32");
    assert_eq!(context.resident_bytes(), 20_000_000);
    drop((source, negated, converted));
    let mut complex = Tensor::declare(axes(2, 2))
        .unwrap()
        .with_representation::<staged_math::scalar::ComplexValue<f64>>()
        .unwrap();
    complex
        .with_initializer(initialization::canonical_entries(
            Storage::Diagonal,
            vec![ComplexValue::new(2_f64, 3.), ComplexValue::new(4., -0.)],
        ))
        .unwrap();
    let complex = complex
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let conjugated = (&complex).conjugation().write_result_to(NewObject).unwrap();
    let values = conjugated.observe().unwrap();
    let values = values.native_values::<ComplexValue<f64>>().unwrap();
    assert_eq!(values[0], ComplexValue::new(2., -3.));
    assert_eq!(values[1].re.to_bits(), 0_f64.to_bits());
    assert_eq!(values[1].im.to_bits(), 0_f64.to_bits());
    assert_eq!(values[3].im.to_bits(), 0_f64.to_bits());
}
