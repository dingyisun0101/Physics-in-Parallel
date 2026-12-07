#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject,
    execution::ExecutionContext,
    initialization, real,
    scalar::{ComplexValue, IntegerBounds, Scalar},
    tensor::{Axis, Matrix, Storage, Tensor, Vector},
};

/// Exact immutable scalar requirements let the binder derive every prefix range.
fn bounded_integer(value: i16) -> Scalar {
    let mut coefficient = Scalar::declare().unwrap();
    coefficient
        .with_initializer(
            staged_math::initialization::Initializer::from_integer_decimal(value.to_string())
                .unwrap(),
        )
        .unwrap();
    coefficient
        .with_integer_bounds(IntegerBounds::inclusive(value..=value).unwrap())
        .unwrap()
}

#[test]
fn progression_uses_every_numeric_representation_and_both_storage_formats() {
    let environment = ExecutionContext::cpu().unwrap();
    let formats = [
        Storage::Dense,
        #[cfg(feature = "sparse")]
        Storage::Sparse,
    ];
    macro_rules! check {
        ($first:expr,$difference:expr,$expected:expr,$native:ty) => {{
            for storage in formats {
                let mut values = Vector::declare(
                    Axis::with_length(4)
                        .and_then(|declared_axis| declared_axis.with_name("term"))
                        .unwrap(),
                )
                .unwrap()
                .with_representation::<$native>()
                .unwrap();
                values
                    .with_initializer(
                        initialization::arithmetic_progression()
                            .first_term(
                                Scalar::declare()
                                    .and_then(|declaration| {
                                        declaration.with_representation::<$native>()
                                    })
                                    .and_then(|mut declaration| {
                                        declaration.with_initializer($first)?;
                                        Ok(declaration)
                                    })
                                    .unwrap(),
                            )
                            .common_difference(
                                Scalar::declare()
                                    .and_then(|declaration| {
                                        declaration.with_representation::<$native>()
                                    })
                                    .and_then(|mut declaration| {
                                        declaration.with_initializer($difference)?;
                                        Ok(declaration)
                                    })
                                    .unwrap(),
                            ),
                    )
                    .unwrap();
                let values = values
                    .with_storage(storage)
                    .unwrap()
                    .prepare(&environment)
                    .and_then(|prepared| prepared.instantiate())
                    .unwrap();
                assert_eq!(
                    values.representation_name(),
                    std::any::type_name::<$native>()
                );
                assert_eq!(values.storage(), storage);
                assert_eq!(
                    values
                        .observe()
                        .unwrap()
                        .native_values::<$native>()
                        .unwrap(),
                    &$expected
                );
            }
        }};
    }
    macro_rules! primitives {($($native:ty),*)=>{$(
        check!(1 as $native,2 as $native,[1 as $native,3 as $native,5 as $native,7 as $native],$native);
    )*};}
    primitives!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
    );
    macro_rules! complex {($($component:ty),*)=>{$(
        check!(ComplexValue::new(1 as $component,-1 as $component),
               ComplexValue::new(2 as $component,1 as $component),
               [ComplexValue::new(1 as $component,-1 as $component),ComplexValue::new(3 as $component,0 as $component),
                ComplexValue::new(5 as $component,1 as $component),ComplexValue::new(7 as $component,2 as $component)],
               ComplexValue<$component>);
    )*};}
    complex!(f32, f64);
    assert_eq!(environment.resident_bytes(), 0);
}

#[test]
fn exact_prefix_bounds_select_integer_width_before_filling_and_precision_stays_late() {
    let environment = ExecutionContext::cpu().unwrap();
    let mut values = Vector::declare(
        Axis::with_length(200)
            .and_then(|declared_axis| declared_axis.with_name("term"))
            .unwrap(),
    )
    .unwrap();
    values
        .with_initializer(
            initialization::arithmetic_progression()
                .first_term(bounded_integer(0))
                .common_difference(bounded_integer(2)),
        )
        .unwrap();
    let prepared = values.prepare(&environment).unwrap();
    assert_eq!(environment.resident_bytes(), 0);
    let initialized = prepared.instantiate().unwrap();
    assert_eq!(initialized.representation_name(), "u16");
    assert_eq!(
        initialized
            .observe()
            .unwrap()
            .native_values::<u16>()
            .unwrap(),
        &(0..200).map(|n| n * 2).collect::<Vec<_>>()
    );
    let mut backwards = Vector::declare(
        Axis::with_length(4)
            .and_then(|declared_axis| declared_axis.with_name("term"))
            .unwrap(),
    )
    .unwrap();
    backwards
        .with_initializer(
            initialization::arithmetic_progression()
                .first_term(bounded_integer(3))
                .common_difference(bounded_integer(-2)),
        )
        .unwrap();
    let backwards = backwards
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        backwards.observe().unwrap().native_values::<i8>().unwrap(),
        &[3, 1, -1, -3]
    );

    let mut values = Vector::declare(
        Axis::with_length(9)
            .and_then(|declared_axis| declared_axis.with_name("term"))
            .unwrap(),
    )
    .unwrap();
    values
        .with_initializer(
            initialization::arithmetic_progression()
                .first_term(real!(0.1))
                .common_difference(real!(0.1)),
        )
        .unwrap();
    let narrow = values
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let wide = values
        .with_representation::<f64>()
        .unwrap()
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut first = 0.1_f32;
    let narrow_reference = (0..9)
        .map(|_| {
            let value = first;
            first += 0.1_f32;
            value
        })
        .collect::<Vec<_>>();
    let mut first = 0.1_f64;
    let wide_reference = (0..9)
        .map(|_| {
            let value = first;
            first += 0.1_f64;
            value
        })
        .collect::<Vec<_>>();
    assert_eq!(
        narrow.observe().unwrap().native_values::<f32>().unwrap(),
        narrow_reference
    );
    assert_eq!(
        wide.observe().unwrap().native_values::<f64>().unwrap(),
        wide_reference
    );
}

#[test]
fn explicit_middle_axis_repeats_terms_in_declared_order_and_composes() {
    let environment = ExecutionContext::cpu().unwrap();
    let axes = [
        Axis::with_labels(["a", "b"])
            .and_then(|declared_axis| declared_axis.with_name("sample"))
            .unwrap(),
        Axis::with_index_progression(3, -2, 3)
            .and_then(|declared_axis| declared_axis.with_name("position"))
            .unwrap(),
        Axis::with_labels(["x", "y"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    ];
    let mut grid = Tensor::declare(axes).unwrap();
    grid.with_initializer(
        initialization::arithmetic_progression()
            .first_term(bounded_integer(2))
            .common_difference(bounded_integer(3))
            .along_axis("position"),
    )
    .unwrap();
    let squares = (&grid)
        .hadamard_product(&grid)
        .write_result_to(NewObject)
        .unwrap();
    let values = grid
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        values.observe().unwrap().native_values::<u8>().unwrap(),
        &[2, 2, 5, 5, 8, 8, 2, 2, 5, 5, 8, 8]
    );
    assert_eq!(
        squares
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<u8>()
            .unwrap(),
        &[4, 4, 25, 25, 64, 64, 4, 4, 25, 25, 64, 64]
    );
    let mut matrix = Matrix::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    )
    .unwrap();
    matrix
        .with_initializer(
            initialization::arithmetic_progression()
                .first_term(real!(2))
                .common_difference(real!(-0.5))
                .along_axis("column"),
        )
        .unwrap();
    let matrix = matrix
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        matrix.observe().unwrap().native_values::<f32>().unwrap(),
        &[2., 1.5, 1., 2., 1.5, 1.]
    );
}

#[test]
fn empty_and_singleton_sequences_do_not_evaluate_unused_additions() {
    let environment = ExecutionContext::cpu().unwrap();
    for length in [0, 1] {
        let mut definition = Vector::declare(
            Axis::with_length(length)
                .and_then(|declared_axis| declared_axis.with_name("term"))
                .unwrap(),
        )
        .unwrap()
        .with_representation::<i8>()
        .unwrap();
        definition
            .with_initializer(
                initialization::arithmetic_progression()
                    .first_term(
                        Scalar::declare()
                            .and_then(|declaration| declaration.with_representation::<i8>())
                            .and_then(|mut declaration| {
                                declaration.with_initializer(i8::MAX)?;
                                Ok(declaration)
                            })
                            .unwrap(),
                    )
                    .common_difference(
                        Scalar::declare()
                            .and_then(|declaration| declaration.with_representation::<i8>())
                            .and_then(|mut declaration| {
                                declaration.with_initializer(1_i8)?;
                                Ok(declaration)
                            })
                            .unwrap(),
                    ),
            )
            .unwrap();
        let values = definition
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap();
        assert_eq!(values.native_values::<i8>().unwrap(), &[i8::MAX][..length]);
    }
    // Empty output does not evaluate a progression hidden by another empty axis.
    let mut values = Tensor::declare([
        Axis::with_length(usize::MAX)
            .and_then(|declared_axis| declared_axis.with_name("term"))
            .unwrap(),
        Axis::with_length(0)
            .and_then(|declared_axis| declared_axis.with_name("empty"))
            .unwrap(),
        Axis::with_length(usize::MAX)
            .and_then(|declared_axis| declared_axis.with_name("huge"))
            .unwrap(),
    ])
    .unwrap();
    values
        .with_initializer(
            initialization::arithmetic_progression()
                .first_term(real!(1))
                .common_difference(real!(1))
                .along_axis("term"),
        )
        .unwrap();
    let values = values
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert!(
        values
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap()
            .is_empty()
    );
    let mut empty_integer = Tensor::declare([
        Axis::with_length(4)
            .and_then(|declared_axis| declared_axis.with_name("term"))
            .unwrap(),
        Axis::with_length(0)
            .and_then(|declared_axis| declared_axis.with_name("empty"))
            .unwrap(),
    ])
    .unwrap()
    .with_representation::<i8>()
    .unwrap();
    empty_integer
        .with_initializer(
            initialization::arithmetic_progression()
                .first_term(bounded_integer(127).with_representation::<i8>().unwrap())
                .common_difference(bounded_integer(1))
                .along_axis("term"),
        )
        .unwrap();
    let empty_integer = empty_integer
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert!(
        empty_integer
            .observe()
            .unwrap()
            .native_values::<i8>()
            .unwrap()
            .is_empty()
    );
    let mut negative_zero = Vector::declare(
        Axis::with_length(1)
            .and_then(|declared_axis| declared_axis.with_name("term"))
            .unwrap(),
    )
    .unwrap();
    negative_zero
        .with_initializer(
            initialization::arithmetic_progression()
                .first_term(real!(-0.0))
                .common_difference(real!(0)),
        )
        .unwrap();
    let negative_zero = negative_zero
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .unwrap()
        .observe()
        .unwrap();
    assert_eq!(
        negative_zero.native_values::<f32>().unwrap()[0].to_bits(),
        (-0_f32).to_bits()
    );
}

#[test]
fn invalid_axes_bindings_and_overflow_report_errors_without_a_partial_owner() {
    let environment = ExecutionContext::cpu().unwrap();
    let axes = [
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    ];
    for axis in [None, Some("missing")] {
        let mut initializer = initialization::arithmetic_progression()
            .first_term(real!(0))
            .common_difference(real!(1));
        if let Some(axis) = axis {
            initializer = initializer.along_axis(axis);
        }
        assert_eq!(
            Tensor::declare(axes.clone())
                .and_then(|mut declaration| {
                    declaration.with_initializer(initializer)?;
                    Ok(declaration)
                })
                .unwrap_err()
                .kind(),
            ErrorKind::Indices
        );
    }
    let mut conflicting = Vector::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("term"))
            .unwrap(),
    )
    .unwrap();
    conflicting
        .with_initializer(
            initialization::arithmetic_progression()
                .first_term(
                    Scalar::declare()
                        .and_then(|mut declaration| {
                            declaration.with_initializer(1_f32)?;
                            Ok(declaration)
                        })
                        .unwrap(),
                )
                .common_difference(
                    Scalar::declare()
                        .and_then(|mut declaration| {
                            declaration.with_initializer(1_f64)?;
                            Ok(declaration)
                        })
                        .unwrap(),
                ),
        )
        .unwrap();
    assert_eq!(
        conflicting.prepare(&environment).err().unwrap().kind(),
        ErrorKind::Representation
    );
    let mut overflow = Vector::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("term"))
            .unwrap(),
    )
    .unwrap();
    overflow
        .with_initializer(
            initialization::arithmetic_progression()
                .first_term(
                    Scalar::declare()
                        .and_then(|declaration| {
                            let mut declaration = declaration.with_representation::<u128>()?;
                            declaration.with_initializer(u128::MAX)?;
                            Ok(declaration)
                        })
                        .unwrap(),
                )
                .common_difference(
                    Scalar::declare()
                        .and_then(|declaration| {
                            let mut declaration = declaration.with_representation::<u128>()?;
                            declaration.with_initializer(1_u128)?;
                            Ok(declaration)
                        })
                        .unwrap(),
                ),
        )
        .unwrap();
    assert_eq!(
        overflow
            .prepare(&environment)
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Overflow
    );
    let mut field_overflow = Vector::declare(
        Axis::with_integer_indices(-2..=-1)
            .and_then(|declared_axis| declared_axis.with_name("term"))
            .unwrap(),
    )
    .unwrap();
    field_overflow
        .with_initializer(
            initialization::arithmetic_progression()
                .first_term(
                    Scalar::declare()
                        .and_then(|mut declaration| {
                            declaration.with_initializer(f32::MAX)?;
                            Ok(declaration)
                        })
                        .unwrap(),
                )
                .common_difference(
                    Scalar::declare()
                        .and_then(|mut declaration| {
                            declaration.with_initializer(f32::MAX)?;
                            Ok(declaration)
                        })
                        .unwrap(),
                ),
        )
        .unwrap();
    let error = field_overflow
        .prepare(&environment)
        .and_then(|prepared| prepared.instantiate())
        .err()
        .unwrap();
    assert!(error.to_string().contains("-1"), "{error}");
    assert_eq!(environment.resident_bytes(), 0);
}

#[test]
fn complex_terms_reuse_the_normal_cartesian_first_binding_contract() {
    let environment = ExecutionContext::cpu().unwrap();
    let first = Scalar::from_cartesian(&real!(1), &real!(-1)).unwrap();
    let difference = Scalar::from_cartesian(&real!(0.5), &real!(2)).unwrap();
    let mut definition = Vector::declare(
        Axis::with_labels(["start", "middle", "end"])
            .and_then(|declared_axis| declared_axis.with_name("term"))
            .unwrap(),
    )
    .unwrap();
    definition
        .with_initializer(
            initialization::arithmetic_progression()
                .first_term(first)
                .common_difference(difference),
        )
        .unwrap();
    let definition = definition
        .with_representation::<ComplexValue<f64>>()
        .unwrap();
    let prepared = definition.prepare(&environment).unwrap();
    let mut first = prepared.instantiate().unwrap();
    let second = prepared.instantiate().unwrap();
    first
        .write_native_values(&[ComplexValue::new(0_f64, 0.); 3])
        .unwrap();
    assert_eq!(
        second
            .observe()
            .unwrap()
            .native_values::<ComplexValue<f64>>()
            .unwrap(),
        &[
            ComplexValue::new(1., -1.),
            ComplexValue::new(1.5, 1.),
            ComplexValue::new(2., 3.)
        ]
    );
}
