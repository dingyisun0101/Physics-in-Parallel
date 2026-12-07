#![cfg(feature = "sparse")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject, ThisObject,
    domain::Real,
    execution::{ExecutionContext, ObjectCollection, UpdatePlan},
    initialization, input,
    scalar::ComplexValue,
    tensor::{Axis, Index, Matrix, Selection, Storage, Tensor},
};

#[test]
fn every_native_representation_keeps_sparse_binding_and_independent_owners() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($kind:ty,$zero:expr,$one:expr) => {{
            let mut definition = Tensor::declare([Axis::with_length(3)
                .and_then(|declared_axis| declared_axis.with_name("entry"))
                .unwrap()])
            .unwrap()
            .with_representation::<$kind>()
            .unwrap();
            definition
                .with_initializer(vec![$zero, $one, $zero])
                .unwrap();
            let definition = definition.with_storage(Storage::Sparse).unwrap();
            let prepared = definition.prepare(&context).unwrap();
            assert_eq!(context.resident_bytes(), 0);
            assert_eq!(
                prepared.binding_report().objects[prepared.binding_report().outputs[0]].storage,
                "sparse"
            );
            let mut first = prepared.instantiate().unwrap();
            let second = prepared.instantiate().unwrap();
            assert_eq!(first.storage(), Storage::Sparse);
            assert_eq!(
                first.observe().unwrap().native_values::<$kind>().unwrap(),
                &[$zero, $one, $zero]
            );
            first
                .write_native_element([("entry", Index::Integer(2))], $zero)
                .unwrap();
            assert_eq!(
                second.observe().unwrap().native_values::<$kind>().unwrap(),
                &[$zero, $one, $zero]
            );
            {
                let encoded = second.encoded_object().unwrap();
                assert!(encoded.is_sparse());
                assert_eq!(
                    encoded.schema_version(),
                    input::ENCODED_OBJECT_SCHEMA_VERSION
                );
                assert_eq!(
                    encoded.encoded_bytes().len(),
                    8 + std::mem::size_of::<$kind>()
                );
                let restored = (|| -> staged_math::Result<staged_math::tensor::Tensor> {
                    let source = &encoded;
                    let mut declaration =
                        staged_math::tensor::Tensor::declare(source.axes().to_vec())?;
                    declaration.with_initializer(source.clone())?;
                    Ok(declaration)
                })()
                .unwrap()
                .with_representation::<$kind>()
                .unwrap()
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
                assert_eq!(restored.storage(), Storage::Sparse);
                assert_eq!(
                    restored
                        .observe()
                        .unwrap()
                        .native_values::<$kind>()
                        .unwrap(),
                    &[$zero, $one, $zero]
                );
                #[cfg(feature = "serde")]
                {
                    let json = serde_json::to_string(&encoded).unwrap();
                    let decoded: input::EncodedObject = serde_json::from_str(&json).unwrap();
                    assert!(decoded.is_sparse());
                    assert_eq!(decoded.encoded_bytes(), encoded.encoded_bytes());
                }
            }
            let dense = second.try_clone_with_storage(Storage::Dense).unwrap();
            assert_eq!(dense.storage(), Storage::Dense);
            assert_eq!(
                dense.observe().unwrap().native_values::<$kind>().unwrap(),
                &[$zero, $one, $zero]
            );
            drop((first, second, dense));
            assert_eq!(context.resident_bytes(), 0);
        }};
    }
    check!(i8, 0_i8, 7_i8);
    check!(i16, 0_i16, 7_i16);
    check!(i32, 0_i32, 7_i32);
    check!(i64, 0_i64, 7_i64);
    check!(i128, 0_i128, i128::MAX);
    check!(isize, 0_isize, 7_isize);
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
        ComplexValue::new(7_f32, 2.)
    );
    check!(
        ComplexValue<f64>,
        ComplexValue::new(0_f64, 0.),
        ComplexValue::new(7_f64, 2.)
    );
}

#[test]
fn sparse_zero_initialization_charges_entries_instead_of_logical_cardinality() {
    let context = ExecutionContext::cpu().unwrap();
    let mut definition = Tensor::declare([Axis::with_length(1_000_000)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap();
    definition
        .with_initializer(initialization::zeros())
        .unwrap();
    let definition = definition.with_storage(Storage::Sparse).unwrap();
    let mut ready = definition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(context.resident_bytes(), 0);
    ready
        .write_native_element([("site", Index::Integer(999_999))], 4_f32)
        .unwrap();
    assert!(context.resident_bytes() < 128);
    assert_eq!(
        ready
            .observe_element([("site", Index::Integer(999_999))])
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        4.
    );
    assert_eq!(
        ready
            .observe_element([("site", Index::Integer(1))])
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        0.
    );
    drop(ready);
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn aliases_share_storage_requirements_but_numerical_operands_do_not() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([Axis::with_length(3)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap()
    .with_representation::<i16>()
    .unwrap();
    source.with_initializer(vec![0_i16, 2, 0]).unwrap();
    let sparse = source
        .view(Selection::new())
        .unwrap()
        .with_storage(Storage::Sparse)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&source)
        .include(&sparse)
        .prepare(&context)
        .unwrap();
    assert!(
        prepared
            .binding_report()
            .objects
            .iter()
            .all(|binding| binding.storage == "sparse")
    );
    let conflicting = source.clone().with_storage(Storage::Dense).unwrap();
    assert_eq!(
        ObjectCollection::new()
            .include(&conflicting)
            .include(&sparse)
            .prepare(&context)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Representation
    );
    let mut right = Tensor::declare(source.axes().to_vec())
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    right.with_initializer(vec![1_i16, 0, 3]).unwrap();
    let right = right.with_storage(Storage::Dense).unwrap();
    let result = (&sparse)
        .tensor_addition(&right)
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(result.storage(), Storage::Sparse);
    assert_eq!(
        result.observe().unwrap().native_values::<i16>().unwrap(),
        &[1, 2, 3]
    );
    let copy = (&source)
        .storage_conversion(Storage::Sparse)
        .write_result_to(NewObject)
        .unwrap();
    let collection = ObjectCollection::new()
        .include(&conflicting)
        .include(&copy)
        .prepare(&context)
        .unwrap();
    assert_eq!(
        collection.binding_report().objects[collection.binding_report().outputs[0]].storage,
        "dense"
    );
    assert_eq!(
        collection.binding_report().objects[collection.binding_report().outputs[1]].storage,
        "sparse"
    );
}

#[test]
fn sparse_signed_zeros_and_complex_conjugation_preserve_native_bits() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([Axis::with_length(3)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    source.with_initializer(vec![0_f64, -0., 2.]).unwrap();
    let source = source
        .with_storage(Storage::Sparse)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        source
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        [0_f64.to_bits(), (-0_f64).to_bits(), 2_f64.to_bits()]
    );
    let inverse = (&source).negation().write_result_to(NewObject).unwrap();
    assert_eq!(
        inverse
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        [(-0_f64).to_bits(), 0_f64.to_bits(), (-2_f64).to_bits()]
    );
    let mut complex = Tensor::declare([Axis::with_length(1)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap()
    .with_representation::<staged_math::scalar::ComplexValue<f32>>()
    .unwrap();
    complex
        .with_initializer(vec![ComplexValue::new(0_f32, 0.)])
        .unwrap();
    let complex = complex
        .with_storage(Storage::Sparse)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let conjugate = (&complex).conjugation().write_result_to(NewObject).unwrap();
    assert_eq!(
        conjugate
            .observe()
            .unwrap()
            .native_values::<ComplexValue<f32>>()
            .unwrap()[0]
            .im
            .to_bits(),
        (-0_f32).to_bits()
    );
}

#[test]
fn sparse_permuted_reversed_views_and_retained_updates_keep_one_owner() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([
        Axis::with_integer_indices(-1..=1)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    ])
    .unwrap()
    .with_representation::<i16>()
    .unwrap();
    source
        .with_initializer(vec![1_i16, 0, 2, 0, 3, 0, 4, 0, 5])
        .unwrap();
    let mut source = source.with_storage(Storage::Sparse).unwrap();
    let view = source
        .view(
            Selection::new()
                .select_progression("row", 1, -1, 3)
                .unwrap()
                .select_progression("column", 3, -2, 2)
                .unwrap(),
        )
        .unwrap()
        .permuted_view(["column", "row"])
        .unwrap();
    let mut increment = Tensor::declare(source.axes().to_vec())
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    increment
        .with_initializer(vec![0_i16, 1, 0, 1, 0, 1, 0, 1, 0])
        .unwrap();
    let update = (&mut source)
        .tensor_addition(&increment)
        .write_result_to(ThisObject)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&source)
        .include(&view)
        .with_transition(UpdatePlan::ordered((update,)))
        .prepare(&context)
        .unwrap();
    let mut state = prepared.instantiate().unwrap();
    assert_eq!(
        state
            .observe(&view)
            .unwrap()
            .native_values::<i16>()
            .unwrap(),
        &[5, 0, 2, 4, 0, 1]
    );
    state.execute().unwrap();
    assert_eq!(
        state
            .observe(&view)
            .unwrap()
            .native_values::<i16>()
            .unwrap(),
        &[5, 1, 2, 4, 1, 1]
    );
    assert_eq!(
        state
            .observe(&source)
            .unwrap()
            .native_values::<i16>()
            .unwrap(),
        &[1, 1, 2, 1, 3, 1, 4, 1, 5]
    );
    drop(state);
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn sparse_selected_writes_validate_first_and_preserve_unselected_entries() {
    let context = ExecutionContext::cpu().unwrap();
    let mut ready = Tensor::declare([
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    ])
    .unwrap()
    .with_representation::<i16>()
    .unwrap();
    ready.with_initializer(vec![0_i16, 2, 0, 3, 0, 4]).unwrap();
    let mut ready = ready
        .with_storage(Storage::Sparse)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let selection = Selection::new()
        .select_progression("column", 3, -2, 2)
        .unwrap();
    ready
        .view_mut(selection.clone())
        .unwrap()
        .write_native_values(&[5_i16, 6, 7, 8])
        .unwrap();
    assert_eq!(
        ready.observe().unwrap().native_values::<i16>().unwrap(),
        &[6, 2, 5, 8, 0, 7]
    );
    assert_eq!(
        ready
            .view_mut(selection)
            .unwrap()
            .write_native_values(&[1_i32, 2, 3, 4])
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Representation
    );
    assert_eq!(
        ready.observe().unwrap().native_values::<i16>().unwrap(),
        &[6, 2, 5, 8, 0, 7]
    );
}

#[test]
fn implicit_denominator_zero_and_integer_overflow_report_errors() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    source.with_initializer(vec![1_f32, 0.]).unwrap();
    let source = source
        .with_storage(Storage::Sparse)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&source)
            .entrywise_division(&source)
            .write_result_to(NewObject)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Domain
    );
    let mut minimum = Tensor::declare([Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap()
    .with_representation::<i8>()
    .unwrap();
    minimum.with_initializer(vec![0_i8, i8::MIN]).unwrap();
    let minimum = minimum
        .with_storage(Storage::Sparse)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&minimum)
            .negation()
            .write_result_to(NewObject)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Overflow
    );
}

#[test]
fn sparse_matrix_product_and_host_callbacks_match_small_independent_values() {
    let context = ExecutionContext::cpu().unwrap();
    let mut left = Matrix::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("contract"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    left.with_initializer(vec![1_f32, 0., 2., 0., 3., 0.])
        .unwrap();
    let left = left.with_storage(Storage::Sparse).unwrap();
    let mut right = Matrix::declare(
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("contract"))
            .unwrap(),
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    right
        .with_initializer(vec![0_f32, 4., 5., 0., 0., 6.])
        .unwrap();
    let right = right.with_storage(Storage::Sparse).unwrap();
    let result = (&left)
        .matrix_multiplication(&right)
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(result.storage(), Storage::Sparse);
    assert_eq!(
        result.observe().unwrap().native_values::<f32>().unwrap(),
        &[0., 16., 15., 0.]
    );
    let mapped = (&result)
        .entrywise_mapping::<f32, _>(|value| Ok(value + 1.))
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(mapped.storage(), Storage::Sparse);
    assert_eq!(
        mapped.observe().unwrap().native_values::<f32>().unwrap(),
        &[1., 17., 16., 1.]
    );
}

#[test]
fn indexed_input_validates_mathematical_coordinates_and_defers_numerical_checks() {
    let context = ExecutionContext::cpu().unwrap();
    let axes = [
        Axis::with_integer_indices(-1..=1)
            .and_then(|declared_axis| declared_axis.with_name("site"))
            .unwrap(),
        Axis::with_labels(["x", "y"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    ];
    let mut definition = Tensor::declare(axes.clone())
        .unwrap()
        .with_representation::<u128>()
        .unwrap();
    definition
        .with_initializer(vec![
            (vec![1.into(), "y".into()], u128::MAX),
            (vec![(-1).into(), "x".into()], 3_u128),
        ])
        .unwrap();
    assert_eq!(context.resident_bytes(), 0);
    let ready = definition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(ready.storage(), Storage::Sparse);
    assert_eq!(
        ready.observe().unwrap().native_values::<u128>().unwrap(),
        &[3, 0, 0, 0, 0, u128::MAX]
    );
    assert_eq!(
        Tensor::declare(axes.clone())
            .and_then(|mut declaration| {
                declaration.with_initializer(vec![
                    (vec![0.into(), "x".into()], 1_i16),
                    (vec![0.into(), "x".into()], 2_i16),
                ])?;
                Ok(declaration)
            })
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Indices
    );
    assert_eq!(
        Tensor::declare(axes.clone())
            .and_then(|mut declaration| {
                declaration.with_initializer(vec![(vec![2.into(), "x".into()], 1_i16)])?;
                Ok(declaration)
            })
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Indices
    );
    let mut nonfinite = Tensor::declare(axes)
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    nonfinite
        .with_initializer(vec![(vec![0.into(), "x".into()], f32::NAN)])
        .unwrap();
    nonfinite.prepare(&context).unwrap();
    assert_eq!(
        nonfinite
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::NonFinite
    );
}

#[test]
fn compressed_views_restore_without_dense_observation_and_preserve_negative_zero() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    ])
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    source
        .with_initializer(vec![
            (vec![1.into(), 2.into()], -0_f64),
            (vec![2.into(), 3.into()], 7_f64),
        ])
        .unwrap();
    let selected = source
        .permuted_view(["column", "row"])
        .unwrap()
        .view(
            Selection::new()
                .select_progression("column", 3, -1, 3)
                .unwrap(),
        )
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let observation = selected.observe().unwrap();
    let sparse_bytes = observation.byte_len();
    assert_eq!(sparse_bytes, 2 * std::mem::size_of::<(usize, f64)>());
    let encoded = observation.encoded_object().unwrap();
    assert_eq!(observation.byte_len(), sparse_bytes);
    assert_eq!(encoded.encoded_bytes().len(), 32);
    let restored = (|| -> staged_math::Result<staged_math::tensor::Tensor> {
        let source = &encoded;
        let mut declaration = staged_math::tensor::Tensor::declare(source.axes().to_vec())?;
        declaration.with_initializer(source.clone())?;
        Ok(declaration)
    })()
    .unwrap()
    .with_representation::<f64>()
    .unwrap()
    .prepare(&context)
    .and_then(|prepared| prepared.instantiate())
    .unwrap();
    let observed = restored.observe().unwrap();
    assert_eq!(
        observed
            .native_values::<f64>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        [
            0_f64.to_bits(),
            7_f64.to_bits(),
            (-0_f64).to_bits(),
            0_f64.to_bits(),
            0_f64.to_bits(),
            0_f64.to_bits()
        ]
    );
    assert_eq!(observed.byte_len(), sparse_bytes + 6 * 8);
}

#[test]
fn compressed_header_rejects_duplicates_and_defers_value_validation_until_launch() {
    use input::{EncodedObject, SourceRepresentation};
    let context = ExecutionContext::cpu().unwrap();
    let axes = [Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()];
    let record = |ordinal: u64, value: f32| {
        let mut bytes = ordinal.to_le_bytes().to_vec();
        bytes.extend(value.to_le_bytes());
        bytes
    };
    assert!(
        EncodedObject::from_sparse_parts(
            SourceRepresentation::F32,
            axes.clone(),
            None,
            [record(0, 1.), record(0, 2.)].concat()
        )
        .is_err()
    );
    assert!(
        EncodedObject::from_sparse_parts(
            SourceRepresentation::F32,
            axes.clone(),
            None,
            record(2, 1.)
        )
        .is_err()
    );
    for (value, kind) in [
        (f32::INFINITY, ErrorKind::NonFinite),
        (0_f32, ErrorKind::Domain),
    ] {
        let source = EncodedObject::from_sparse_parts(
            SourceRepresentation::F32,
            axes.clone(),
            None,
            record(1, value),
        )
        .unwrap();
        let mut definition = Tensor::declare(axes.clone()).unwrap();
        definition.with_initializer(source).unwrap();
        let prepared = definition.prepare(&context).unwrap();
        assert_eq!(context.resident_bytes(), 0);
        assert_eq!(prepared.instantiate().err().unwrap().kind(), kind);
        assert_eq!(context.resident_bytes(), 0);
    }
}

#[test]
fn sparse_memory_admission_failure_preserves_existing_entries_and_releases_temporaries() {
    let context = ExecutionContext::builder()
        .cpu_resources(
            staged_math::execution::CpuResources::process()
                .unwrap()
                .with_memory_limit(64),
        )
        .build()
        .unwrap();
    let mut state = Tensor::declare([Axis::with_length(8)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap();
    state.with_initializer(initialization::zeros()).unwrap();
    let mut state = state
        .with_storage(Storage::Sparse)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    state
        .write_native_element([("entry", 1.into())], 7_f32)
        .unwrap();
    let before = context.resident_bytes();
    assert!(state.write_native_values(&[1_f32; 8]).is_err());
    assert_eq!(context.resident_bytes(), before);
    assert_eq!(
        state.observe().unwrap().native_values::<f32>().unwrap(),
        &[7., 0., 0., 0., 0., 0., 0., 0.]
    );
    drop(state);
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn sparse_norms_normalization_and_empty_cases_obey_the_dense_mathematical_contract() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("vector"))
            .unwrap(),
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    ])
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    source
        .with_initializer(vec![3_f64, 0., 4., 0., -12., 0.])
        .unwrap();
    let source = source
        .with_storage(Storage::Sparse)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let norm = (&source)
        .euclidean_norm()
        .write_result_to(NewObject.codomain::<Real>())
        .unwrap();
    assert_eq!(norm.observe().unwrap().native_value::<f64>().unwrap(), 13.);
    let norms = (&source)
        .axis_euclidean_norms("component")
        .write_result_to(NewObject.codomain::<Real>())
        .unwrap();
    assert_eq!(norms.storage(), Storage::Sparse);
    assert_eq!(
        norms.observe().unwrap().native_values::<f64>().unwrap(),
        &[5., 12.]
    );
    let normalized = (&source)
        .axis_euclidean_normalization("component")
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(normalized.storage(), Storage::Sparse);
    assert_eq!(
        normalized
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[0.6, 0., 0.8, 0., -1., 0.]
    );
    let mut empty = Tensor::declare([Axis::with_length(0)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap();
    empty.with_initializer(initialization::zeros()).unwrap();
    let empty = empty.with_storage(Storage::Sparse).unwrap();
    let sum = (&empty).summation().write_result_to(NewObject).unwrap();
    assert_eq!(
        sum.prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        0.
    );
    let ready = empty
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert!(
        ready
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap()
            .is_empty()
    );
    let encoded = ready.encoded_object().unwrap();
    assert!(encoded.is_sparse());
    assert!(encoded.encoded_bytes().is_empty());
}

#[test]
fn implicit_sparse_zeros_cannot_evade_integer_lifetime_requirements() {
    let context = ExecutionContext::cpu().unwrap();
    let mut definition = Tensor::declare([Axis::with_length(3)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap()
    .with_representation::<i16>()
    .unwrap();
    definition
        .with_initializer(vec![(vec![2.into()], 1_i16)])
        .unwrap();
    let definition = definition
        .with_integer_bounds(staged_math::scalar::IntegerBounds::inclusive(1..=2).unwrap())
        .unwrap();
    assert_eq!(
        definition
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Domain
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[cfg(feature = "algorithms")]
#[test]
fn factor_workspace_is_explicit_and_sparse_triangular_solves_read_directly() {
    let context = ExecutionContext::cpu().unwrap();
    let mut matrix = Matrix::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    )
    .unwrap();
    matrix
        .with_initializer(initialization::identity_matrix())
        .unwrap();
    let matrix = matrix.with_storage(Storage::Sparse).unwrap();
    let factor = (&matrix)
        .lu_factorization()
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        factor.prepare(&context).err().unwrap().kind(),
        ErrorKind::Workspace
    );
    assert_eq!(context.resident_bytes(), 0);
    let ready = matrix
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut right = staged_math::tensor::Vector::declare(
        Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("equation"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    right.with_initializer(vec![1_f32, 2.]).unwrap();
    let right = right
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let direct = (&ready)
        .lower_triangular_solve(&right)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        direct.observe().unwrap().native_values::<f32>().unwrap(),
        &[1., 2.]
    );
    assert_eq!(ready.storage(), Storage::Sparse);
    let solution = (&ready)
        .linear_solve(&right)
        .with_dense_workspace()
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        solution.observe().unwrap().native_values::<f32>().unwrap(),
        &[1., 2.]
    );
}
