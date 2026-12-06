#![cfg(feature = "cpu")]
use staged_math::{
    Error, ErrorKind,
    execution::ExecutionContext,
    initialization,
    scalar::ComplexValue,
    tensor::{Axis, Index, Matrix, Selection, Tensor, Vector},
};

#[test]
fn all_native_representations_use_mathematical_coordinates_and_include_dense_zeros() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($native:ty,$zero:expr,$value:expr) => {{
            let mut source = Matrix::declare(
                Axis::with_integer_indices(-1..=0)
                    .and_then(|declared_axis| declared_axis.with_name("row"))
                    .unwrap(),
                Axis::with_labels(["x", "y"])
                    .and_then(|declared_axis| declared_axis.with_name("component"))
                    .unwrap(),
            )
            .unwrap()
            .with_representation::<$native>()
            .unwrap();
            source
                .with_initializer(vec![$zero, $value, $value, $zero])
                .unwrap();
            let source = source
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let observed = source.observe().unwrap();
            let bytes = observed.byte_len();
            assert_eq!(observed.stored_entry_count(), 4);
            let entries = observed.stored_entries::<$native>().unwrap();
            let expected = [
                (-1, "x", $zero),
                (-1, "y", $value),
                (0, "x", $value),
                (0, "y", $zero),
            ];
            for (entry, (row, component, value)) in entries.iter().zip(expected) {
                assert_eq!(entry.indices(), &[Index::from(row), Index::from(component)]);
                assert_eq!(entry.native_value(), value);
            }
            assert_eq!(observed.byte_len(), bytes);
            #[cfg(feature = "sparse")]
            {
                let sparse = source
                    .try_clone_with_storage(staged_math::tensor::Storage::Sparse)
                    .unwrap();
                let observed = sparse.observe().unwrap();
                let bytes = observed.byte_len();
                assert_eq!(observed.stored_entry_count(), 2);
                let entries = observed.stored_entries::<$native>().unwrap();
                assert_eq!(entries[0].indices(), &[Index::from(-1), Index::from("y")]);
                assert_eq!(entries[1].indices(), &[Index::from(0), Index::from("x")]);
                assert!(entries.iter().all(|entry| entry.native_value() == $value));
                assert_eq!(observed.byte_len(), bytes);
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
        ComplexValue::new(2_f32, 3.)
    );
    check!(
        ComplexValue<f64>,
        ComplexValue::new(0_f64, 0.),
        ComplexValue::new(2_f64, 3.)
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn wrong_representation_precedes_callbacks_and_callback_failure_stops_at_exact_prefix() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Vector::declare(
        Axis::with_length(4)
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<u8>()
    .unwrap();
    source.with_initializer(vec![1_u8, 2, 3, 4]).unwrap();
    let source = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let observed = source.observe().unwrap();
    let mut visits = 0;
    assert_eq!(
        observed
            .for_each_stored_entry::<u16>(|_, _| {
                visits += 1;
                Ok(())
            })
            .unwrap_err()
            .kind(),
        ErrorKind::Representation
    );
    assert_eq!(visits, 0);
    let error = observed
        .for_each_stored_entry::<u8>(|indices, value| {
            visits += 1;
            assert_eq!(indices, &[Index::Integer(i128::from(value))]);
            if value == 3 {
                Err(Error::new(ErrorKind::Domain, "application visitor stopped"))
            } else {
                Ok(())
            }
        })
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Domain);
    assert_eq!(visits, 3);
    assert_eq!(observed.native_values::<u8>().unwrap(), &[1, 2, 3, 4]);
}

#[test]
fn empty_and_order_zero_observations_have_exact_traversal_cardinality() {
    let context = ExecutionContext::cpu().unwrap();
    let mut empty = Tensor::declare([Axis::with_length(0)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap();
    empty.with_initializer(initialization::zeros()).unwrap();
    let empty = empty
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap()
        .observe()
        .unwrap();
    assert_eq!(empty.stored_entry_count(), 0);
    assert!(empty.stored_entries::<f32>().unwrap().is_empty());
    // A type mismatch still fails when there are no entries to visit.
    assert_eq!(
        empty.stored_entries::<f64>().unwrap_err().kind(),
        ErrorKind::Representation
    );
    let mut scalar = Tensor::declare([])
        .unwrap()
        .with_representation::<i32>()
        .unwrap();
    scalar.with_initializer(vec![9_i32]).unwrap();
    let scalar = scalar
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap()
        .observe()
        .unwrap();
    let entries = scalar.stored_entries::<i32>().unwrap();
    assert_eq!(entries.len(), 1);
    assert!(entries[0].indices().is_empty());
    assert_eq!(entries[0].native_value(), 9);
}

#[cfg(feature = "sparse")]
#[test]
fn huge_sparse_observation_avoids_dense_cache_for_count_point_and_visits() {
    use staged_math::tensor::Storage;
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([Axis::with_length(1_000_000_000)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap()
    .with_representation::<u128>()
    .unwrap();
    source
        .with_initializer(vec![(vec![Index::Integer(999_999_999)], u128::MAX)])
        .unwrap();
    let source = source
        .with_storage(Storage::Sparse)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let observed = source.observe().unwrap();
    let bytes = observed.byte_len();
    assert!(bytes < 128);
    assert_eq!(observed.stored_entry_count(), 1);
    assert_eq!(
        observed
            .native_value_at::<u128>([("site", Index::Integer(1))])
            .unwrap(),
        0
    );
    assert_eq!(
        observed
            .native_value_at::<u128>([("site", Index::Integer(999_999_999))])
            .unwrap(),
        u128::MAX
    );
    assert_eq!(
        observed
            .native_value_at::<u64>([("site", Index::Integer(1))])
            .unwrap_err()
            .kind(),
        ErrorKind::Representation
    );
    let entries = observed.stored_entries::<u128>().unwrap();
    assert_eq!(entries[0].indices(), &[Index::Integer(999_999_999)]);
    assert_eq!(entries[0].native_value(), u128::MAX);
    assert_eq!(observed.byte_len(), bytes);
    assert!(context.resident_bytes() < 256);
}

#[cfg(feature = "sparse")]
#[test]
fn dense_sparse_and_strided_permuted_observations_follow_their_local_labels() {
    use staged_math::tensor::Storage;
    let context = ExecutionContext::cpu().unwrap();
    for storage in [Storage::Dense, Storage::Sparse] {
        let mut source = Tensor::declare([
            Axis::with_integer_indices(-1..=1)
                .and_then(|declared_axis| declared_axis.with_name("row"))
                .unwrap(),
            Axis::with_length(4)
                .and_then(|declared_axis| declared_axis.with_name("column"))
                .unwrap(),
        ])
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
        source
            .with_initializer(vec![0_i16, 1, 0, 2, 3, 0, 4, 0, 0, 5, 0, 6])
            .unwrap();
        let source = source.with_storage(storage).unwrap();
        let selected = source
            .view(
                Selection::new()
                    .select_progression("row", 1, -2, 2)
                    .unwrap()
                    .select_progression("column", 4, -2, 2)
                    .unwrap(),
            )
            .unwrap()
            .permuted_view(["column", "row"])
            .unwrap()
            .renamed_view([("row", "site")])
            .unwrap();
        let ready = selected
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let observed = ready.observe().unwrap();
        let entries = observed.stored_entries::<i16>().unwrap();
        assert_eq!(entries.len(), 4);
        let expected = [(4, 1, 6), (4, -1, 2), (2, 1, 5), (2, -1, 1)];
        for (entry, (column, row, value)) in entries.iter().zip(expected) {
            assert_eq!(entry.indices(), &[Index::from(column), Index::from(row)]);
            assert_eq!(entry.native_value(), value);
        }
        let selected = ready
            .view(Selection::new().fix_index("site", -1).unwrap())
            .unwrap()
            .observe()
            .unwrap();
        let entries = selected.stored_entries::<i16>().unwrap();
        assert_eq!(entries[0].indices(), &[Index::Integer(4)]);
        assert_eq!(entries[0].native_value(), 2);
        assert_eq!(entries[1].indices(), &[Index::Integer(2)]);
        assert_eq!(entries[1].native_value(), 1);
    }
}

#[cfg(feature = "sparse")]
#[test]
fn sparse_stored_count_includes_signed_zero_and_is_independent_of_dense_cache() {
    use staged_math::tensor::Storage;
    let context = ExecutionContext::cpu().unwrap();
    for storage in [Storage::Dense, Storage::Sparse] {
        let mut source = Tensor::declare([Axis::with_length(4)
            .and_then(|declared_axis| declared_axis.with_name("entry"))
            .unwrap()])
        .unwrap()
        .with_representation::<staged_math::scalar::ComplexValue<f64>>()
        .unwrap();
        source
            .with_initializer(vec![
                ComplexValue::new(0_f64, 0.),
                ComplexValue::new(-0_f64, 0.),
                ComplexValue::new(0_f64, -0.),
                ComplexValue::new(2_f64, 0.),
            ])
            .unwrap();
        let source = source
            .with_storage(storage)
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        let observed = source.observe().unwrap();
        let count = if storage == Storage::Dense { 4 } else { 3 };
        assert_eq!(observed.stored_entry_count(), count);
        let bytes = observed.byte_len();
        let entries = observed.stored_entries::<ComplexValue<f64>>().unwrap();
        let negative_real = &entries[usize::from(storage == Storage::Dense)];
        assert_eq!(negative_real.indices(), &[Index::Integer(2)]);
        assert_eq!(
            negative_real.native_value().re.to_bits(),
            (-0_f64).to_bits()
        );
        assert_eq!(observed.byte_len(), bytes);

        assert_eq!(
            observed.native_values::<ComplexValue<f64>>().unwrap().len(),
            4
        );
        assert_eq!(observed.stored_entry_count(), count);
        assert_eq!(
            observed
                .stored_entries::<ComplexValue<f64>>()
                .unwrap()
                .len(),
            count
        );
        if storage == Storage::Sparse {
            assert!(observed.byte_len() > bytes);
        }
    }
}
