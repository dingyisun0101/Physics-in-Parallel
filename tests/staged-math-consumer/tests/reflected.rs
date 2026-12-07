#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject, ThisObject,
    execution::{ExecutionContext, ObjectCollection, UpdatePlan},
    initialization,
    scalar::{ComplexValue, IntegerBounds},
    tensor::{Axis, Index, Selection, Storage, Tensor},
};

fn axes() -> [Axis; 2] {
    [
        Axis::with_integer_indices(-1..=1)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_integer_indices(-1..=1)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    ]
}

#[test]
fn symmetric_storage_covers_all_representations_and_persists_without_conjugation() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {
        ($native:ty,$first:expr,$second:expr) => {{
            let entries = vec![$first, $second, $first, $first, $second, $first];
            let expected = vec![
                $first, $second, $first, $second, $first, $second, $first, $second, $first,
            ];
            let mut definition = Tensor::declare(axes())
                .unwrap()
                .with_representation::<$native>()
                .unwrap();
            definition
                .with_initializer(initialization::canonical_entries(
                    Storage::Symmetric,
                    entries,
                ))
                .unwrap();
            let mut values = definition
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            assert_eq!(values.storage(), Storage::Symmetric);
            assert_eq!(context.resident_bytes(), 6 * std::mem::size_of::<$native>());
            assert_eq!(
                values
                    .observe()
                    .unwrap()
                    .native_values::<$native>()
                    .unwrap(),
                expected
            );
            let transposed = definition
                .permuted_view(["column", "row"])
                .unwrap()
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            assert_eq!(
                transposed
                    .observe()
                    .unwrap()
                    .native_values::<$native>()
                    .unwrap(),
                expected
            );
            let saved = values.encoded_object().unwrap();
            assert_eq!(
                saved.encoded_bytes().len(),
                6 * std::mem::size_of::<$native>()
            );
            let restored = (|| -> staged_math::Result<staged_math::tensor::Tensor> {
                let source = &saved;
                let mut declaration = staged_math::tensor::Tensor::declare(source.axes().to_vec())?
                    .with_representation::<$native>()?;
                declaration.with_initializer(source.clone())?;
                Ok(declaration)
            })()
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
            assert_eq!(
                restored
                    .observe()
                    .unwrap()
                    .native_values::<$native>()
                    .unwrap(),
                expected
            );
            let mut invalid = expected.clone();
            invalid[3] = $first;
            assert!(values.write_native_values(&invalid).is_err());
            assert_eq!(
                values
                    .observe()
                    .unwrap()
                    .native_values::<$native>()
                    .unwrap(),
                expected
            );
            drop((values, transposed, restored));
            assert_eq!(context.resident_bytes(), 0);
        }};
    }
    macro_rules! primitive {($($native:ty),*)=>{$(check!($native,1 as $native,2 as $native);)*};}
    primitive!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
    );
    check!(bool, false, true);
    check!(
        ComplexValue<f32>,
        ComplexValue::new(1_f32, 2.),
        ComplexValue::new(-3_f32, 4.)
    );
    check!(
        ComplexValue<f64>,
        ComplexValue::new(1_f64, 2.),
        ComplexValue::new(-3_f64, 4.)
    );
}

#[test]
fn antisymmetry_checks_inverse_widths_and_preserves_signed_component_zeros() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {($($native:ty),*)=>{$(
        let mut values = Tensor::declare(axes()).unwrap().with_representation::<$native>().unwrap();
        values.with_initializer(initialization::canonical_entries(Storage::Antisymmetric,vec![1 as $native,2 as $native,3 as $native])).unwrap();
        let values = values.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
        assert_eq!(context.resident_bytes(),3*std::mem::size_of::<$native>());
        assert_eq!(values.observe().unwrap().native_values::<$native>().unwrap(), &[0 as $native,1 as $native,2 as $native,-1 as $native,0 as $native,3 as $native,-2 as $native,-3 as $native,0 as $native]);
        let cloned=values.try_clone().unwrap();
        let encoded = values.encoded_object().unwrap();
        let mut restored = Tensor::declare(encoded.axes().to_vec()).unwrap().with_representation::<$native>().unwrap();
        restored.with_initializer(encoded).unwrap();
        let restored = restored.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
        assert_eq!(cloned.observe().unwrap().native_values::<$native>().unwrap(),restored.observe().unwrap().native_values::<$native>().unwrap());
        drop((values,cloned,restored));
    )*};}
    check!(i8, i16, i32, i64, i128, isize, f32, f64);
    {
        let mut definition = Tensor::declare(axes())
            .unwrap()
            .with_representation::<i8>()
            .unwrap();
        definition
            .with_initializer(initialization::canonical_entries(
                Storage::Antisymmetric,
                vec![i8::MIN, 0, 0],
            ))
            .unwrap();
        assert_eq!(
            definition
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .err()
                .unwrap()
                .kind(),
            ErrorKind::Overflow
        );
    }
    let mut unsigned = Tensor::declare(axes())
        .unwrap()
        .with_representation::<u128>()
        .unwrap();
    unsigned
        .with_initializer(initialization::canonical_entries(
            Storage::Antisymmetric,
            vec![1_u128, 0, 0],
        ))
        .unwrap();
    assert_eq!(
        unsigned
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Overflow
    );
    let mut boolean = Tensor::declare(axes())
        .unwrap()
        .with_representation::<bool>()
        .unwrap();
    boolean
        .with_initializer(initialization::canonical_entries(
            Storage::Antisymmetric,
            vec![true, false, false],
        ))
        .unwrap();
    assert_eq!(
        boolean
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Domain
    );
    let mut zero = Tensor::declare(axes())
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    zero.with_initializer(initialization::canonical_entries(
        Storage::Antisymmetric,
        vec![-0_f32, 2., 3.],
    ))
    .unwrap();
    let zero = zero
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let observation = zero.observe().unwrap();
    assert_eq!(
        observation.native_values::<f32>().unwrap()[1].to_bits(),
        (-0_f32).to_bits()
    );
    assert_eq!(
        observation.native_values::<f32>().unwrap()[3].to_bits(),
        0_f32.to_bits()
    );
    drop(zero);
    assert_eq!(context.resident_bytes(), 0);
    // Both the canonical and reflected values participate in permanent bounds.
    let mut bounded = Tensor::declare(axes())
        .unwrap()
        .with_representation::<i8>()
        .unwrap();
    bounded
        .with_initializer(initialization::canonical_entries(
            Storage::Antisymmetric,
            vec![1_i8, 2, 3],
        ))
        .unwrap();
    let bounded = bounded
        .with_integer_bounds(IntegerBounds::inclusive(0_i8..=7).unwrap())
        .unwrap();
    assert!(
        bounded
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .is_err()
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn reflected_aliases_cannot_mutate_unselected_entries_and_full_updates_remain_transactional() {
    let context = ExecutionContext::cpu().unwrap();
    let mut definition = Tensor::declare(axes())
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    definition
        .with_initializer(vec![1_i16, 2, 3, 2, 4, 5, 3, 5, 6])
        .unwrap();
    let mut definition = definition.with_storage(Storage::Symmetric).unwrap();
    let mut values = definition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let before = values.observe().unwrap();
    assert!(
        values
            .write_native_element(
                [("row", Index::Integer(-1)), ("column", Index::Integer(0))],
                9_i16
            )
            .is_err()
    );
    assert_eq!(
        values.observe().unwrap().native_values::<i16>().unwrap(),
        before.native_values::<i16>().unwrap()
    );
    values
        .write_native_element(
            [("row", Index::Integer(-1)), ("column", Index::Integer(-1))],
            9_i16,
        )
        .unwrap();
    let mut splits = values
        .split_views_mut([
            Selection::new().fix_index("row", -1).unwrap(),
            Selection::new().fix_index("row", 0).unwrap(),
        ])
        .unwrap();
    assert!(splits[0].write_native_values(&[7_i16, 8, 9]).is_err());
    splits[0].write_native_values(&[7_i16, 2, 3]).unwrap();
    splits[1].write_native_values(&[2_i16, 8, 5]).unwrap();
    drop(splits);
    assert_eq!(
        values.observe().unwrap().native_values::<i16>().unwrap(),
        &[7, 2, 3, 2, 8, 5, 3, 5, 6]
    );
    let update = (&mut definition)
        .tensor_addition(
            &Tensor::declare(axes())
                .and_then(|mut declaration| {
                    declaration.with_initializer(initialization::ones())?;
                    Ok(declaration)
                })
                .unwrap(),
        )
        .write_result_to(ThisObject)
        .unwrap();
    let mut run = ObjectCollection::new()
        .include(&definition)
        .with_transition(UpdatePlan::simultaneous((update,)))
        .prepare(&context)
        .unwrap()
        .instantiate()
        .unwrap();
    run.execute().unwrap();
    assert_eq!(
        run.observe(&definition)
            .unwrap()
            .native_values::<i16>()
            .unwrap(),
        &[2, 3, 4, 3, 5, 6, 4, 6, 7]
    );
    let dense = values.try_clone_with_storage(Storage::Dense).unwrap();
    let product = (&dense)
        .hadamard_product(&dense)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        product.observe().unwrap().native_values::<i16>().unwrap(),
        &[49, 4, 9, 4, 64, 25, 9, 25, 36]
    );
}

#[test]
fn reflected_negation_and_permuted_diagonals_preserve_implicit_zero_semantics() {
    let context = ExecutionContext::cpu().unwrap();
    let mut definition = Tensor::declare(axes())
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    definition
        .with_initializer(initialization::canonical_entries(
            Storage::Antisymmetric,
            vec![1_f32, 2., 3.],
        ))
        .unwrap();
    let source = definition
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let result = (&source).negation().write_result_to(NewObject).unwrap();
    let observed = result.observe().unwrap();
    assert_eq!(
        observed.native_values::<f32>().unwrap(),
        &[0., -1., -2., 1., 0., -3., 2., 3., 0.]
    );
    for index in [0, 4, 8] {
        assert_eq!(
            observed.native_values::<f32>().unwrap()[index].to_bits(),
            0_f32.to_bits()
        );
    }
    let mut diagonal = Tensor::declare(axes())
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    diagonal
        .with_initializer(initialization::canonical_entries(
            Storage::Diagonal,
            vec![1_f32, 2., 3.],
        ))
        .unwrap();
    let permuted = diagonal.permuted_view(["column", "row"]).unwrap();
    let result = (&permuted)
        .negation()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        result.observe().unwrap().native_values::<f32>().unwrap(),
        &[-1., 0., 0., 0., -2., 0., 0., 0., -3.]
    );
    let selected = diagonal
        .view(
            Selection::new()
                .select_range("row", -1..=0)
                .unwrap()
                .select_range("column", -1..=0)
                .unwrap(),
        )
        .unwrap();
    let result = (&selected)
        .negation()
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        result.observe().unwrap().native_values::<f32>().unwrap(),
        &[-1., 0., 0., -2.]
    );
}
