#![cfg(feature = "cpu")]
//! Independent logical folds check every compact traversal against its mathematical entries.
use staged_math::{
    MathematicalOperations, NewObject,
    execution::ExecutionContext,
    initialization,
    scalar::{ComplexValue, IntegerBounds},
    tensor::{Axis, Selection, Storage, Tensor},
};

const FORMATS: [Storage; 5] = [
    Storage::Diagonal,
    Storage::UpperTriangular,
    Storage::StrictUpperTriangular,
    Storage::LowerTriangular,
    Storage::StrictLowerTriangular,
];
fn support(storage: Storage, row: usize, column: usize) -> bool {
    match storage {
        Storage::Diagonal => row == column,
        Storage::UpperTriangular => row <= column,
        Storage::StrictUpperTriangular => row < column,
        Storage::LowerTriangular => row >= column,
        Storage::StrictLowerTriangular => row > column,
        Storage::Dense | Storage::Symmetric => true,
        #[cfg(feature = "sparse")]
        Storage::Sparse => true,
        _ => unreachable!(),
    }
}
fn axes(length: usize) -> [Axis; 2] {
    let row = Axis::with_length(length)
        .and_then(|declared_axis| declared_axis.with_name("row"))
        .unwrap();
    [row.clone(), row.with_name("column").unwrap()]
}

#[test]
fn ordered_compact_sums_and_pairings_cover_all_numeric_widths() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {($($native:ty),*)=>{$(
        for format in FORMATS {
            let logical=(0..9).map(|entry|if support(format,entry/3,entry%3){2 as $native}else{0 as $native}).collect::<Vec<_>>();
            let sum=logical.iter().fold(0 as $native,|sum,value|sum+value);
            let dot=logical.iter().fold(0 as $native,|sum,value|sum+value*value);
            let mut definition = Tensor::declare(axes(3)).unwrap().with_representation::<$native>().unwrap();
            definition.with_initializer(logical).unwrap();
            let definition = definition.with_storage(format).unwrap();
            assert_eq!((&definition).summation().write_result_to(NewObject).unwrap().prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap().observe().unwrap().native_value::<$native>().unwrap(),sum);
            assert_eq!((&definition).bilinear_inner_product(&definition).write_result_to(NewObject).unwrap().prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap().observe().unwrap().native_value::<$native>().unwrap(),dot);
            let ready=definition.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
            assert_eq!((&ready).summation().write_result_to(NewObject).unwrap().observe().unwrap().native_value::<$native>().unwrap(),sum);
            assert_eq!((&ready).hermitian_inner_product(&ready).write_result_to(NewObject).unwrap().observe().unwrap().native_value::<$native>().unwrap(),dot);
        }
    )*};}
    check!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn unequal_supports_dense_sparse_and_reflected_operands_match_logical_pairing() {
    let context = ExecutionContext::cpu().unwrap();
    let formats = [
        Storage::Dense,
        Storage::Symmetric,
        #[cfg(feature = "sparse")]
        Storage::Sparse,
        Storage::Diagonal,
        Storage::UpperTriangular,
        Storage::StrictUpperTriangular,
        Storage::LowerTriangular,
        Storage::StrictLowerTriangular,
    ];
    for left_format in formats {
        for right_format in formats {
            let left_values = (0..16)
                .map(|entry| {
                    if support(left_format, entry / 4, entry % 4) {
                        2_f64
                    } else {
                        0.
                    }
                })
                .collect::<Vec<_>>();
            let right_values = (0..16)
                .map(|entry| {
                    if support(right_format, entry / 4, entry % 4) {
                        3_f64
                    } else {
                        0.
                    }
                })
                .collect::<Vec<_>>();
            let expected = left_values
                .iter()
                .zip(&right_values)
                .fold(0_f64, |sum, (left, right)| sum + left * right);
            let mut left = Tensor::declare(axes(4))
                .unwrap()
                .with_representation::<f64>()
                .unwrap();
            left.with_initializer(left_values).unwrap();
            let left = left
                .with_storage(left_format)
                .unwrap()
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let mut right = Tensor::declare(axes(4))
                .unwrap()
                .with_representation::<f64>()
                .unwrap();
            right.with_initializer(right_values).unwrap();
            let right = right
                .with_storage(right_format)
                .unwrap()
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            assert_eq!(
                (&left)
                    .bilinear_inner_product(&right)
                    .write_result_to(NewObject)
                    .unwrap()
                    .observe()
                    .unwrap()
                    .native_value::<f64>()
                    .unwrap(),
                expected,
                "{left_format:?} / {right_format:?}"
            );
        }
    }
    // Rectangular supports have different canonical row lengths and include empty rows.
    for format in FORMATS
        .into_iter()
        .filter(|format| *format != Storage::Diagonal)
    {
        let logical = (0..15)
            .map(|entry| {
                if support(format, entry / 3, entry % 3) {
                    2_f32
                } else {
                    0.
                }
            })
            .collect::<Vec<_>>();
        let expected = logical.iter().fold(0_f32, |sum, value| sum + value);
        let mut source = Tensor::declare([
            Axis::with_length(5)
                .and_then(|declared_axis| declared_axis.with_name("row"))
                .unwrap(),
            Axis::with_length(3)
                .and_then(|declared_axis| declared_axis.with_name("column"))
                .unwrap(),
        ])
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
        source.with_initializer(logical).unwrap();
        let source = source
            .with_storage(format)
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        assert_eq!(
            (&source)
                .summation()
                .write_result_to(NewObject)
                .unwrap()
                .observe()
                .unwrap()
                .native_value::<f32>()
                .unwrap(),
            expected
        );
    }
}

#[test]
fn floating_and_complex_bits_preserve_cancellation_signed_zero_and_conjugation() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {($($component:ty),*)=>{$(
        for format in FORMATS {
            let entries=[1e20 as $component,1 as $component,-1e20 as $component,3 as $component,-0.0 as $component,0.0 as $component];
            let mut next=0;
            let logical=(0..9).map(|ordinal|if support(format,ordinal/3,ordinal%3){let value=entries[next%entries.len()];next+=1;value}else{0 as $component}).collect::<Vec<_>>();
            let expected=logical.iter().fold(0 as $component,|sum,value|sum+value);
            let mut source = Tensor::declare(axes(3)).unwrap().with_representation::<$component>().unwrap();
            source.with_initializer(logical.clone()).unwrap();
            let source = source.with_storage(format).unwrap().prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
            assert_eq!((&source).summation().write_result_to(NewObject).unwrap().observe().unwrap().native_value::<$component>().unwrap().to_bits(),expected.to_bits());
            let mut ones = Tensor::declare(axes(3)).unwrap().with_representation::<$component>().unwrap();
            ones.with_initializer(vec![1 as $component;9]).unwrap();
            let ones = ones.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
            assert_eq!((&source).bilinear_inner_product(&ones).write_result_to(NewObject).unwrap().observe().unwrap().native_value::<$component>().unwrap().to_bits(),expected.to_bits());
            let complex=logical.iter().map(|&value|ComplexValue::new(value,-value)).collect::<Vec<_>>();
            // An implicit complex background is positive zero in both components.
            let complex=complex.into_iter().enumerate().map(|(ordinal,value)|if support(format,ordinal/3,ordinal%3){value}else{ComplexValue::new(0 as $component,0 as $component)}).collect::<Vec<_>>();
            let right_values=logical.iter().map(|_|ComplexValue::new(1 as $component,0 as $component)).collect::<Vec<_>>();
            let expected_sum=complex.iter().fold(ComplexValue::new(0 as $component,0 as $component),|sum,value|sum+*value);
            let expected_dot=complex.iter().zip(&right_values).fold(ComplexValue::new(0 as $component,0 as $component),|sum,(left,right)|sum+left.conj()*(*right));
            let mut source = Tensor::declare(axes(3)).unwrap().with_representation::<ComplexValue<$component>>().unwrap();
            source.with_initializer(complex).unwrap();
            let source = source.with_storage(format).unwrap().prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
            let mut right = Tensor::declare(axes(3)).unwrap().with_representation::<ComplexValue<$component>>().unwrap();
            right.with_initializer(right_values).unwrap();
            let right = right.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
            let sum=(&source).summation().write_result_to(NewObject).unwrap().observe().unwrap().native_value::<ComplexValue<$component>>().unwrap();
            let dot=(&source).hermitian_inner_product(&right).write_result_to(NewObject).unwrap().observe().unwrap().native_value::<ComplexValue<$component>>().unwrap();
            assert_eq!((sum.re.to_bits(),sum.im.to_bits()),(expected_sum.re.to_bits(),expected_sum.im.to_bits()));
            assert_eq!((dot.re.to_bits(),dot.im.to_bits()),(expected_dot.re.to_bits(),expected_dot.im.to_bits()));
            let values=(0..9).map(|ordinal|if support(format,ordinal/3,ordinal%3){ComplexValue::new(2 as $component,-3 as $component)}else{ComplexValue::new(0 as $component,0 as $component)}).collect::<Vec<_>>();
            let expected=values.iter().fold(ComplexValue::new(0 as $component,0 as $component),|sum,&value|sum+value.conj()*value);
            let mut source = Tensor::declare(axes(3)).unwrap().with_representation::<ComplexValue<$component>>().unwrap();
            source.with_initializer(values).unwrap();
            let source = source.with_storage(format).unwrap().prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
            assert_eq!((&source).hermitian_inner_product(&source).write_result_to(NewObject).unwrap().observe().unwrap().native_value::<ComplexValue<$component>>().unwrap(),expected);

        }
    )*};}
    check!(f32, f64);
}

#[test]
fn selections_and_permutations_keep_their_own_logical_order() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare(axes(3))
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    source
        .with_initializer(vec![1e20_f32, 0., 0., 0., 1., 0., 0., 0., -1e20])
        .unwrap();
    let source = source.with_storage(Storage::Diagonal).unwrap();
    let reversed = source
        .view(
            Selection::new()
                .select_progression("row", 3, -1, 3)
                .unwrap(),
        )
        .unwrap();
    let ready = reversed
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&ready)
            .summation()
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap()
            .to_bits(),
        0_f32.to_bits()
    );
    let mut dense = Tensor::declare(ready.axes().to_vec())
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    dense.with_initializer(vec![1_f32; 9]).unwrap();
    let dense = dense
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&ready)
            .bilinear_inner_product(&dense)
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap()
            .to_bits(),
        0_f32.to_bits()
    );
    let transposed = (&source)
        .axis_permutation(["column", "row"])
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        (&transposed)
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
        0.
    );
}

#[test]
fn empty_singleton_and_million_entry_diagonals_need_only_canonical_memory() {
    let context = ExecutionContext::cpu().unwrap();
    for entries in [0, 1, 1_048_576] {
        let mut source = Tensor::declare(axes(entries)).unwrap();
        source
            .with_initializer(initialization::canonical_entries(
                Storage::Diagonal,
                initialization::ones(),
            ))
            .unwrap();
        let source = source
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        assert_eq!(context.resident_bytes(), entries * size_of::<f32>());
        let sum = (&source).summation().write_result_to(NewObject).unwrap();
        assert_eq!(
            sum.observe().unwrap().native_value::<f32>().unwrap(),
            entries as f32
        );
        let dot = (&source)
            .hermitian_inner_product(&source)
            .write_result_to(NewObject)
            .unwrap();
        assert_eq!(
            dot.observe().unwrap().native_value::<f32>().unwrap(),
            entries as f32
        );
        for name in ["row", "column"] {
            let result = (&source)
                .axis_summation([name])
                .write_result_to(NewObject)
                .unwrap();
            let observation = result.observe().unwrap();
            let values = observation.native_values::<f32>().unwrap();
            assert_eq!(values.len(), entries);
            assert!(values.iter().all(|&value| value == 1.));
        }
    }
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn diagonal_full_sum_and_pairing_bind_minimal_safe_integer_widths() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare(axes(5000)).unwrap();
    source
        .with_initializer(initialization::canonical_entries(
            Storage::Diagonal,
            initialization::constant(
                {
                    let mut scalar_literal = staged_math::scalar::Scalar::declare().unwrap();
                    scalar_literal
                        .with_initializer(staged_math::integer!(7))
                        .unwrap();
                    scalar_literal
                }
                .with_integer_bounds(IntegerBounds::inclusive(0..=7).unwrap())
                .unwrap(),
            ),
        ))
        .unwrap();
    let sum = (&source)
        .summation()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(sum.observe().unwrap().native_value::<u16>().unwrap(), 35000);
    let dot = (&source)
        .bilinear_inner_product(&source)
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        dot.observe().unwrap().native_value::<u32>().unwrap(),
        245000
    );
    let source = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(source.representation_name(), "u8");
    assert!((&source).summation().write_result_to(NewObject).is_err());
    assert!(
        (&source)
            .bilinear_inner_product(&source)
            .write_result_to(NewObject)
            .is_err()
    );
    assert_eq!(source.observe().unwrap().stored_entry_count(), 5000);
}

#[test]
fn checked_replay_reports_first_original_coordinate_and_preserves_ready_inputs() {
    let context = ExecutionContext::cpu().unwrap();
    let row = Axis::with_integer_indices(-1..=1)
        .and_then(|declared_axis| declared_axis.with_name("row"))
        .unwrap();
    let index_axes = [row.clone(), row.with_name("column").unwrap()];
    let mut source = Tensor::declare(index_axes)
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    source
        .with_initializer(vec![f32::MAX, 0., 0., 0., f32::MAX, 0., 0., 0., -f32::MAX])
        .unwrap();
    let source = source
        .with_storage(Storage::Diagonal)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let error = (&source)
        .summation()
        .write_result_to(NewObject)
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("row=0, column=0"), "{error}");
    let error = (&source)
        .bilinear_inner_product(&source)
        .write_result_to(NewObject)
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("row=-1, column=-1"), "{error}");
    let mut destination = staged_math::scalar::Scalar::declare()
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    destination.with_initializer(42_f32).unwrap();
    let mut destination = destination
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert!(
        (&source)
            .summation()
            .write_result_to(&mut destination)
            .is_err()
    );
    assert!(
        (&source)
            .bilinear_inner_product(&source)
            .write_result_to(&mut destination)
            .is_err()
    );
    assert_eq!(
        destination
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        42.
    );
    drop(destination);

    assert_eq!(
        source
            .observe()
            .unwrap()
            .stored_entries::<f32>()
            .unwrap()
            .iter()
            .map(|entry| entry.native_value())
            .collect::<Vec<_>>(),
        [f32::MAX, f32::MAX, -f32::MAX]
    );
    let mut integers = Tensor::declare(axes(3))
        .unwrap()
        .with_representation::<i8>()
        .unwrap();
    integers
        .with_initializer(vec![100_i8, 0, 0, 0, 100, 0, 0, 0, -100])
        .unwrap();
    let integers = integers
        .with_storage(Storage::Diagonal)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let error = (&integers)
        .summation()
        .write_result_to(NewObject)
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("row=2, column=2"), "{error}");
    assert_eq!(
        context.resident_bytes(),
        3 * size_of::<f32>() + 3 * size_of::<i8>()
    );
}

#[test]
fn reflected_sums_include_both_mirrors_and_empty_supports_use_positive_zero() {
    let context = ExecutionContext::cpu().unwrap();
    for format in [Storage::Symmetric, Storage::Antisymmetric] {
        let mut source = Tensor::declare(axes(3)).unwrap();
        source
            .with_initializer(initialization::canonical_entries(
                format,
                initialization::constant(staged_math::real!(2)),
            ))
            .unwrap();
        let source = source
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let sum = (&source).summation().write_result_to(NewObject).unwrap();
        assert_eq!(
            sum.observe().unwrap().native_value::<f32>().unwrap(),
            if format == Storage::Symmetric {
                18.
            } else {
                0.
            }
        );
        let dot = (&source)
            .hermitian_inner_product(&source)
            .write_result_to(NewObject)
            .unwrap();
        assert_eq!(
            dot.observe().unwrap().native_value::<f32>().unwrap(),
            if format == Storage::Symmetric {
                36.
            } else {
                24.
            }
        );
    }
    for format in FORMATS {
        for length in [0, 1] {
            let mut source = Tensor::declare(axes(length)).unwrap();
            source
                .with_initializer(initialization::canonical_entries(
                    format,
                    initialization::zeros(),
                ))
                .unwrap();
            let source = source
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            assert_eq!(
                (&source)
                    .summation()
                    .write_result_to(NewObject)
                    .unwrap()
                    .observe()
                    .unwrap()
                    .native_value::<f32>()
                    .unwrap()
                    .to_bits(),
                0_f32.to_bits()
            );
            assert_eq!(
                (&source)
                    .bilinear_inner_product(&source)
                    .write_result_to(NewObject)
                    .unwrap()
                    .observe()
                    .unwrap()
                    .native_value::<f32>()
                    .unwrap()
                    .to_bits(),
                0_f32.to_bits()
            );
        }
    }
}
