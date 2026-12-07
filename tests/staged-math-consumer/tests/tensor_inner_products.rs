#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject, ThisObject,
    execution::{CpuResources, ExecutionContext, ObjectCollection, UpdatePlan},
    initialization, real,
    scalar::{ComplexValue, Scalar},
    tensor::{Axis, Selection, Storage, Tensor, Vector},
};

#[test]
fn fused_pairings_cover_every_numeric_width_and_dense_sparse_operands() {
    let context = ExecutionContext::cpu().unwrap();
    let formats = [
        Storage::Dense,
        #[cfg(feature = "sparse")]
        Storage::Sparse,
    ];
    macro_rules! primitives {($($native:ty),*)=>{$(
        for left_format in formats {for right_format in formats {
            let mut left = Tensor::declare([Axis::with_length(2).and_then(|declared_axis| declared_axis.with_name("row")).unwrap(),Axis::with_length(3).and_then(|declared_axis| declared_axis.with_name("column")).unwrap()]).unwrap().with_representation::<$native>().unwrap();
            left.with_initializer(vec![1 as $native,2 as $native,3 as $native,4 as $native,5 as $native,6 as $native]).unwrap();
            let left = left.with_storage(left_format).unwrap();
            let mut right = Tensor::declare([Axis::with_length(2).and_then(|declared_axis| declared_axis.with_name("sample")).unwrap(),Axis::with_length(3).and_then(|declared_axis| declared_axis.with_name("component")).unwrap()]).unwrap().with_representation::<$native>().unwrap();
            right.with_initializer(vec![2 as $native,3 as $native,4 as $native,5 as $native,6 as $native,7 as $native]).unwrap();
            let right = right.with_storage(right_format).unwrap();
            let deferred=(&left).bilinear_inner_product(&right).write_result_to(NewObject).unwrap();
            assert_eq!(deferred.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap().observe().unwrap().native_value::<$native>().unwrap(),112 as $native);
            let left=left.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();let right=right.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
            let immediate=(&left).hermitian_inner_product(&right).write_result_to(NewObject).unwrap();
            assert_eq!(immediate.observe().unwrap().native_value::<$native>().unwrap(),112 as $native);
        }}
    )*};}
    primitives!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
    );
    macro_rules! complex {($($component:ty),*)=>{$(
        for storage in formats {
            let mut left = Tensor::declare([Axis::with_length(2).and_then(|declared_axis| declared_axis.with_name("entry")).unwrap()]).unwrap().with_representation::<ComplexValue<$component>>().unwrap();
            left.with_initializer(vec![ComplexValue::new(1 as $component,1 as $component),ComplexValue::new(2 as $component,-1 as $component)]).unwrap();
            let left = left.with_storage(storage).unwrap();
            let mut right = Tensor::declare(left.axes().to_vec()).unwrap().with_representation::<ComplexValue<$component>>().unwrap();
            right.with_initializer(vec![ComplexValue::new(3 as $component,2 as $component),ComplexValue::new(-1 as $component,4 as $component)]).unwrap();
            let bilinear=(&left).bilinear_inner_product(&right).write_result_to(NewObject).unwrap();
            assert_eq!(bilinear.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap().observe().unwrap().native_value::<ComplexValue<$component>>().unwrap(),ComplexValue::new(3 as $component,14 as $component));
            let left=left.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();let right=right.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
            let hermitian=(&left).hermitian_inner_product(&right).write_result_to(NewObject).unwrap();
            assert_eq!(hermitian.observe().unwrap().native_value::<ComplexValue<$component>>().unwrap(),ComplexValue::new(-1 as $component,6 as $component));
        }
    )*};}
    complex!(f32, f64);
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn strided_three_argument_pairing_preserves_fold_order_and_empty_identity() {
    let context = ExecutionContext::cpu().unwrap();
    let mut values = Tensor::declare([
        Axis::with_integer_indices(-1..=0)
            .and_then(|declared_axis| declared_axis.with_name("plane"))
            .unwrap(),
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
    values
        .with_initializer((1..=12).map(|v| v as f64).collect::<Vec<_>>())
        .unwrap();
    let reversed = values
        .view(
            Selection::new()
                .select_progression("column", 3, -1, 3)
                .unwrap(),
        )
        .unwrap();
    let prepared = (&reversed)
        .bilinear_inner_product(&reversed)
        .write_result_to(NewObject)
        .unwrap()
        .prepare(&context)
        .unwrap();
    assert_eq!(
        prepared
            .instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        650.
    );
    let values = values
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let selected = values
        .view(
            Selection::new()
                .select_progression("column", 3, -1, 3)
                .unwrap(),
        )
        .unwrap()
        .try_clone()
        .unwrap();
    assert_eq!(
        (&selected)
            .hermitian_inner_product(&selected)
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        650.
    );
    let mut empty = Tensor::declare([
        Axis::with_length(0)
            .and_then(|declared_axis| declared_axis.with_name("row"))
            .unwrap(),
        Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("column"))
            .unwrap(),
    ])
    .unwrap();
    empty.with_initializer(initialization::zeros()).unwrap();
    assert_eq!(
        (&empty)
            .bilinear_inner_product(&empty)
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap()
            .to_bits(),
        0_f32.to_bits()
    );
    let mut scalar_tensor = Tensor::declare([])
        .unwrap()
        .with_representation::<i16>()
        .unwrap();
    scalar_tensor.with_initializer(vec![3_i16]).unwrap();
    let scalar_tensor = scalar_tensor
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&scalar_tensor)
            .bilinear_inner_product(&scalar_tensor)
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<i16>()
            .unwrap(),
        9
    );
}

#[test]
fn ownership_destinations_validate_before_writing_and_recover_consumed_sources() {
    let context = ExecutionContext::cpu().unwrap();
    let mut left = Tensor::declare([Axis::with_integer_indices(-1..=1)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap()
    .with_representation::<i8>()
    .unwrap();
    left.with_initializer(vec![100_i8, 100, -100]).unwrap();
    let left = left
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut right = Tensor::declare(left.axes().to_vec())
        .unwrap()
        .with_representation::<i8>()
        .unwrap();
    right.with_initializer(vec![1_i8; 3]).unwrap();
    let right = right
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let mut destination = Scalar::declare()
        .unwrap()
        .with_representation::<i8>()
        .unwrap();
    destination.with_initializer(7_i8).unwrap();
    let mut destination = destination
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let error = (&left)
        .bilinear_inner_product(&right)
        .write_result_to(&mut destination)
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Overflow);
    assert!(error.to_string().contains("entry=0"), "{error}");
    assert_eq!(
        destination.observe().unwrap().native_value::<i8>().unwrap(),
        7
    );
    let failure = left
        .hermitian_inner_product(&right)
        .write_result_to(NewObject)
        .err()
        .unwrap();
    assert_eq!(failure.error().kind(), ErrorKind::Overflow);
    let recovered = failure.into_source();
    assert_eq!(
        recovered.observe().unwrap().native_values::<i8>().unwrap(),
        &[100, 100, -100]
    );
    let mut left = Tensor::declare([Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    left.with_initializer(vec![2_f64, 3.]).unwrap();
    let left = left
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let right = left.try_clone().unwrap();
    let mut wrong_width = staged_math::scalar::Scalar::declare().unwrap();
    wrong_width.with_initializer(real!(5)).unwrap();
    let mut wrong_width = wrong_width
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&left)
            .bilinear_inner_product(&right)
            .write_result_to(&mut wrong_width)
            .unwrap_err()
            .kind(),
        ErrorKind::Representation
    );
    assert_eq!(
        wrong_width
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        5.
    );
    let mut destination = Scalar::declare()
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    destination.with_initializer(0_f64).unwrap();
    let mut destination = destination
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    (&left)
        .hermitian_inner_product(&right)
        .write_result_to(&mut destination)
        .unwrap();
    assert_eq!(
        destination
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        13.
    );
    assert_eq!(
        left.bilinear_inner_product(&right)
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        13.
    );
}

#[test]
fn retained_scalar_destinations_read_live_tensor_values_in_the_declared_order() {
    let context = ExecutionContext::cpu().unwrap();
    for simultaneous in [false, true] {
        let mut left = Tensor::declare([Axis::with_length(2)
            .and_then(|declared_axis| declared_axis.with_name("entry"))
            .unwrap()])
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
        left.with_initializer(vec![1_f32, 2.]).unwrap();
        let mut right = Tensor::declare(left.axes().to_vec())
            .unwrap()
            .with_representation::<f32>()
            .unwrap();
        right.with_initializer(vec![3_f32, 4.]).unwrap();
        let mut result = staged_math::scalar::Scalar::declare().unwrap();
        result.with_initializer(real!(0)).unwrap();
        let update = (&mut left)
            .constant_assignment(&real!(2))
            .write_result_to(ThisObject)
            .unwrap();
        let pairing = (&left)
            .hermitian_inner_product(&right)
            .write_result_to(&mut result)
            .unwrap();
        let plan = if simultaneous {
            UpdatePlan::simultaneous(())
        } else {
            UpdatePlan::ordered(())
        }
        .include(update)
        .include(pairing);
        let mut state = ObjectCollection::new()
            .include(&left)
            .include(&right)
            .include(&result)
            .with_transition(plan)
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        state.execute().unwrap();
        assert_eq!(
            state
                .observe(&result)
                .unwrap()
                .native_value::<f32>()
                .unwrap(),
            if simultaneous { 11. } else { 14. }
        );
        state.execute().unwrap();
        assert_eq!(
            state
                .observe(&result)
                .unwrap()
                .native_value::<f32>()
                .unwrap(),
            14.
        );
    }
}

#[test]
fn fused_execution_fits_only_inputs_and_scalar_and_preserves_vector_behavior() {
    let entries = 4096;
    let resources = CpuResources::process()
        .unwrap()
        .with_memory_limit(2 * entries * size_of::<f64>() + size_of::<f64>());
    let context = ExecutionContext::builder()
        .cpu_resources(resources)
        .build()
        .unwrap();
    let mut left = Tensor::declare([Axis::with_length(entries)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    left.with_initializer(vec![2_f64; entries]).unwrap();
    let left = left
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    let right = left.try_clone().unwrap();
    let result = (&left)
        .bilinear_inner_product(&right)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        result.observe().unwrap().native_value::<f64>().unwrap(),
        (4 * entries) as f64
    );
    assert_eq!(
        context.resident_bytes(),
        2 * entries * size_of::<f64>() + size_of::<f64>()
    );
    drop((left, right, result));
    assert_eq!(context.resident_bytes(), 0);
    let mut vector = Vector::declare(
        Axis::with_labels(["x", "y"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    vector.with_initializer(vec![3_f64, 4.]).unwrap();
    let result = (&vector)
        .bilinear_inner_product(&vector)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        result
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        25.
    );
    let vector = vector
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&vector)
            .hermitian_inner_product(&vector)
            .write_result_to(NewObject)
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        25.
    );
}

#[test]
fn unequal_index_sets_and_fixed_representations_are_rejected() {
    let context = ExecutionContext::cpu().unwrap();
    let mut left = Tensor::declare([Axis::with_integer_indices(-1..=1)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    left.with_initializer(vec![1_f32; 3]).unwrap();
    let mut unequal = Tensor::declare([Axis::with_length(3)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    unequal.with_initializer(vec![1_f32; 3]).unwrap();
    assert_eq!(
        (&left)
            .bilinear_inner_product(&unequal)
            .write_result_to(NewObject)
            .unwrap_err()
            .kind(),
        ErrorKind::Indices
    );
    let mut wide = Tensor::declare(left.axes().to_vec())
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    wide.with_initializer(vec![1_f64; 3]).unwrap();
    assert_eq!(
        (&left)
            .bilinear_inner_product(&wide)
            .write_result_to(NewObject)
            .unwrap()
            .prepare(&context)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Representation
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn deferred_finite_validation_matches_checked_field_order_and_first_failure() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! fields {($($native:ty),*)=>{$(
        let tiny=<$native>::from_bits(1);
        let cases=vec![
            (vec![<$native>::MAX,<$native>::MAX,-<$native>::MAX],vec![1 as $native;3]),
            (vec![<$native>::MAX,-<$native>::MAX],vec![2 as $native;2]),
            (vec![<$native>::MAX/4 as $native,-<$native>::MAX/4 as $native,tiny,tiny],vec![2 as $native,2 as $native,1 as $native,1 as $native]),
            (vec![-0.0 as $native,tiny,-tiny,-0.0 as $native],vec![1 as $native;4]),
            (vec![2 as $native/<$native>::EPSILON,1 as $native,-2 as $native/<$native>::EPSILON,3 as $native],vec![1 as $native;4]),
        ];
        for (left_values,right_values) in cases {
            let mut reference=Ok(0 as $native);
            for (ordinal,(&left,&right)) in left_values.iter().zip(&right_values).enumerate() {
                let product=left*right;
                let sum=reference.unwrap()+product;
                if !product.is_finite()||!sum.is_finite() {reference=Err(ordinal+1);break;}
                reference=Ok(sum);
            }
            let mut left = Tensor::declare([Axis::with_length(left_values.len()).and_then(|declared_axis| declared_axis.with_name("entry")).unwrap()]).unwrap().with_representation::<$native>().unwrap();
            left.with_initializer(left_values).unwrap();
            let left = left.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
            let mut right = Tensor::declare(left.axes().to_vec()).unwrap().with_representation::<$native>().unwrap();
            right.with_initializer(right_values).unwrap();
            let right = right.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
            let actual=(&left).bilinear_inner_product(&right).write_result_to(NewObject);
            match reference {
                Ok(expected)=>assert_eq!(actual.unwrap().observe().unwrap().native_value::<$native>().unwrap().to_bits(),expected.to_bits()),
                Err(ordinal)=>{let error=actual.err().unwrap();assert_eq!(error.kind(),ErrorKind::Overflow);assert!(error.to_string().contains(&format!("entry={ordinal}")),"{error}");}
            }
        }
        let maximum=<$native>::MAX;
        let cases=vec![
            (vec![ComplexValue::new(maximum,maximum)],vec![ComplexValue::new(2 as $native,2 as $native)]),
            (vec![ComplexValue::new(maximum,0 as $native),ComplexValue::new(maximum,0 as $native),ComplexValue::new(-maximum,0 as $native)],vec![ComplexValue::new(1 as $native,0 as $native);3]),
            (vec![ComplexValue::new(-0.0 as $native,tiny),ComplexValue::new(tiny,-tiny),ComplexValue::new(-tiny,-0.0 as $native)],vec![ComplexValue::new(1 as $native,-0.0 as $native);3]),
        ];
        for (left_values,right_values) in cases {for conjugate in [false,true] {
            let mut reference=Ok(ComplexValue::new(0 as $native,0 as $native));
            for (ordinal,(&left,&right)) in left_values.iter().zip(&right_values).enumerate() {
                let left=if conjugate {left.conj()} else {left};
                let product=left*right;let sum=reference.unwrap()+product;
                if !product.re.is_finite()||!product.im.is_finite()||!sum.re.is_finite()||!sum.im.is_finite() {reference=Err(ordinal+1);break;}
                reference=Ok(sum);
            }
            let mut left = Tensor::declare([Axis::with_length(left_values.len()).and_then(|declared_axis| declared_axis.with_name("entry")).unwrap()]).unwrap().with_representation::<ComplexValue<$native>>().unwrap();
            left.with_initializer(left_values.clone()).unwrap();
            let left = left.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
            let mut right = Tensor::declare(left.axes().to_vec()).unwrap().with_representation::<ComplexValue<$native>>().unwrap();
            right.with_initializer(right_values.clone()).unwrap();
            let right = right.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
            let actual=if conjugate {(&left).hermitian_inner_product(&right).write_result_to(NewObject)} else {(&left).bilinear_inner_product(&right).write_result_to(NewObject)};
            match reference {
                Ok(expected)=>{let actual=actual.unwrap().observe().unwrap().native_value::<ComplexValue<$native>>().unwrap();assert_eq!(actual.re.to_bits(),expected.re.to_bits());assert_eq!(actual.im.to_bits(),expected.im.to_bits());}
                Err(ordinal)=>{let error=actual.err().unwrap();assert_eq!(error.kind(),ErrorKind::Overflow);assert!(error.to_string().contains(&format!("entry={ordinal}")),"{error}");}
            }
        }}
    )*};}
    fields!(f32, f64);
    assert_eq!(context.resident_bytes(), 0);
}
