#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject, ThisObject,
    execution::{CpuResources, ExecutionContext, ObjectCollection, UpdatePlan},
    initialization,
    tensor::{Axis, Index, Tensor},
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

/// Generated functions receive original mathematical labels and run only during launches.
#[test]
fn indexed_native_initialization_is_deferred_per_launch_and_preserves_labels() {
    let context = ExecutionContext::cpu().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&calls);
    let mut definition = Tensor::declare([
        Axis::with_integer_indices(-1..=1)
            .and_then(|declared_axis| declared_axis.with_name("site"))
            .unwrap(),
        Axis::with_labels(["x", "y"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    ])
    .unwrap()
    .with_representation::<i16>()
    .unwrap();
    definition
        .with_initializer(initialization::generated_native(move |indices| {
            count.fetch_add(1, Ordering::SeqCst);
            let Index::Integer(site) = indices[0] else {
                panic!("integer site label");
            };
            let Index::Label(ref component) = indices[1] else {
                panic!("named component");
            };
            Ok(i16::try_from(site).unwrap() + if component.as_ref() == "x" { 10 } else { 20 })
        }))
        .unwrap();
    let prepared = definition.prepare(&context).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    let mut first = prepared.instantiate().unwrap();
    let second = prepared.instantiate().unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 12);
    assert_eq!(
        first.observe().unwrap().native_values::<i16>().unwrap(),
        &[9, 19, 10, 20, 11, 21]
    );
    first.write_native_values(&[0_i16; 6]).unwrap();
    assert_eq!(
        second.observe().unwrap().native_values::<i16>().unwrap(),
        &[9, 19, 10, 20, 11, 21]
    );
    drop((first, second));
    assert_eq!(context.resident_bytes(), 0);
}

/// Native host callbacks are monomorphized across the complete registered representation family.
#[test]
fn generic_mapping_preserves_every_supported_width_without_casting() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! identity {
        ($kind:ty,$value:expr) => {{
            let mut definition = Tensor::declare([Axis::with_length(2)
                .and_then(|declared_axis| declared_axis.with_name("entry"))
                .unwrap()])
            .unwrap()
            .with_representation::<$kind>()
            .unwrap();
            definition
                .with_initializer(vec![$value as $kind; 2])
                .unwrap();
            let mapped = (&definition)
                .entrywise_mapping::<$kind, _>(Ok)
                .write_result_to(NewObject)
                .unwrap();
            let mut state = mapped
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            (&mut state)
                .entrywise_mapping::<$kind, _>(Ok)
                .write_result_to(ThisObject)
                .unwrap();
            assert_eq!(
                state.observe().unwrap().native_values::<$kind>().unwrap(),
                &[$value as $kind; 2]
            );
        }};
    }
    identity!(i8, 1);
    identity!(i16, 1);
    identity!(i32, 1);
    identity!(i64, 1);
    identity!(i128, 1);
    identity!(isize, 1);
    identity!(u8, 1);
    identity!(u16, 1);
    identity!(u32, 1);
    identity!(u64, 1);
    identity!(u128, 1);
    identity!(usize, 1);
    identity!(f32, 1.25);
    identity!(f64, 1.25);
    identity!(bool, true);
    macro_rules! complex {
        ($component:ty) => {{
            type Native = staged_math::scalar::ComplexValue<$component>;
            let original = Native::new(1., 2.);
            let mut definition = Tensor::declare([Axis::with_length(2)
                .and_then(|declared_axis| declared_axis.with_name("entry"))
                .unwrap()])
            .unwrap()
            .with_representation::<Native>()
            .unwrap();
            definition.with_initializer(vec![original; 2]).unwrap();
            let state = (&definition)
                .entrywise_mapping::<Native, _>(Ok)
                .write_result_to(NewObject)
                .unwrap()
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            assert_eq!(
                state.observe().unwrap().native_values::<Native>().unwrap(),
                &[original; 2]
            );
        }};
    }
    complex!(f32);
    complex!(f64);
}

/// Custom arithmetic joins retained transitions and validates before any supplied write.
#[test]
fn mapping_respects_binding_failure_preservation_and_retained_execution() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = Tensor::declare([Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    source.with_initializer(vec![2_f32, 3.]).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let update = (&mut source)
        .entrywise_mapping::<f32, _>(move |value| {
            counter.fetch_add(1, Ordering::SeqCst);
            staged_math::scalar::ScalarArithmetic::multiplication(value, value)
        })
        .write_result_to(ThisObject)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&source)
        .with_transition(UpdatePlan::ordered((update,)))
        .prepare(&context)
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    let mut state = prepared.instantiate().unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    state.execute().unwrap();
    assert_eq!(
        state
            .observe(&source)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[4., 9.]
    );
    state.execute().unwrap();
    assert_eq!(
        state
            .observe(&source)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[16., 81.]
    );
    let mut source = source
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        (&source)
            .entrywise_mapping::<f64, _>(Ok)
            .write_result_to(NewObject)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Representation
    );
    let failure = (&mut source)
        .entrywise_mapping::<f32, _>(|value| if value > 2. { Ok(f32::NAN) } else { Ok(7.) })
        .write_result_to(ThisObject)
        .unwrap_err();
    assert_eq!(failure.kind(), ErrorKind::NonFinite);
    assert!(failure.to_string().contains("entry=2"));
    assert_eq!(
        source.observe().unwrap().native_values::<f32>().unwrap(),
        &[2., 3.]
    );
    let result = (&source)
        .binary_entrywise_mapping::<f32, _, _>(&source, |left, right| {
            staged_math::scalar::ScalarArithmetic::addition(left, right)
        })
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        result.observe().unwrap().native_values::<f32>().unwrap(),
        &[4., 6.]
    );
}

/// Admission precedes callback execution, and empty index sets make no callback calls.
#[test]
fn generation_respects_admission_empty_shapes_and_numerical_failures() {
    let context = ExecutionContext::builder()
        .cpu_resources(CpuResources::process().unwrap().with_memory_limit(1))
        .build()
        .unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let mut source = Tensor::declare([Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    source
        .with_initializer(initialization::generated_native(move |_| {
            counter.fetch_add(1, Ordering::SeqCst);
            Ok(1_f32)
        }))
        .unwrap();
    assert!(
        source
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .is_err()
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(context.resident_bytes(), 0);
    let mut empty = Tensor::declare([Axis::with_length(0)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    empty
        .with_initializer(initialization::generated_native(
            |_| -> staged_math::Result<f32> {
                panic!("empty initialization must not invoke its generator")
            },
        ))
        .unwrap();
    assert!(
        empty
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap()
            .is_empty()
    );
}
