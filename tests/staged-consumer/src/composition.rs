//! External composition, representation and immutable-input integration cases.
use crate::{Increment, Precision, Series, Upload};
use staged_compute::{
    Bindings, Definition, Error, ExecutionContext, Host, Input, Operation, Phase, PrepareContext,
    PreparedOperation, Requirements, Result,
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

/// A diamond graph initializes its shared source once and observes both branches.
#[test]
fn phase2_shared_branches_execute_in_both_precisions() {
    let context = ExecutionContext::cpu().unwrap();
    for precision in [Precision::F32, Precision::F64] {
        for len in [0, 1, 7, 17] {
            let calls = Arc::new(AtomicUsize::new(0));
            let loads = Arc::clone(&calls);
            let source = Definition::input(Input::deferred((), move |_| {
                loads.fetch_add(1, Ordering::SeqCst);
                Ok(Host::new(
                    (0..len)
                        .map(|index| index as f64 + 0.25)
                        .collect::<Vec<_>>(),
                ))
            }));
            let shared = source.then(Upload::new(len));
            let left = shared.then(Increment);
            let right = shared.then(Increment).then(Increment);
            let graph = left.zip(&right);
            let prepared = graph
                .prepare_with(&context, Bindings::new().with(precision))
                .unwrap();
            assert_eq!(calls.load(Ordering::SeqCst), 0);
            let instance = prepared.initialize().unwrap();
            assert_eq!(calls.load(Ordering::SeqCst), 1);
            let (mut first, second) = instance.observe().unwrap();
            let expected_left = (0..len)
                .map(|index| index as f64 + 1.25)
                .collect::<Vec<_>>();
            let expected_right = (0..len)
                .map(|index| index as f64 + 2.25)
                .collect::<Vec<_>>();
            assert_eq!(first, expected_left);
            assert_eq!(second, expected_right);
            if let Some(value) = first.first_mut() {
                *value = -100.0;
            }
            assert_eq!(instance.observe().unwrap().0, expected_left);
        }
        assert_eq!(context.resident_bytes(), 0);
    }
}

/// A representation selected at preparation changes actual arithmetic, not labels.
#[test]
fn phase2_precision_is_selected_once_at_launch() {
    let context = ExecutionContext::cpu().unwrap();
    let definition = Definition::input(Input::owned(Host::new(vec![16_777_216.0_f64])))
        .then(Upload::new(1))
        .then(Increment);
    let single = definition.initialize(&context).unwrap();
    let double = definition
        .initialize_with(&context, Bindings::new().with(Precision::F64))
        .unwrap();
    assert_eq!(single.binding::<Precision>(), Some(&Precision::F32));
    assert_eq!(double.binding::<Precision>(), Some(&Precision::F64));
    assert_eq!(single.observe().unwrap(), vec![16_777_216.0]);
    assert_eq!(double.observe().unwrap(), vec![16_777_217.0]);
}

/// Separate effectful definitions remain separate, even when their outputs match.
#[test]
fn phase2_distinct_initializers_are_not_structurally_merged() {
    let context = ExecutionContext::cpu().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let make = || {
        let calls = Arc::clone(&calls);
        Definition::input(Input::deferred((), move |_| {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(Host::new(7_u64))
        }))
    };
    let definition = make().zip(&make());
    assert_eq!(
        definition.initialize(&context).unwrap().observe().unwrap(),
        (7, 7)
    );
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

/// Encoded bytes are retained immutably and decoded only inside initialization.
#[test]
fn phase2_deferred_decode_owns_its_input_and_rejects_malformed_data() {
    let context = ExecutionContext::cpu().unwrap();
    let bytes: Arc<[u8]> = Arc::from(1.5_f64.to_le_bytes());
    let captured = Arc::clone(&bytes);
    let calls = Arc::new(AtomicUsize::new(0));
    let decodes = Arc::clone(&calls);
    let source = Definition::input(Input::deferred((), move |_| {
        decodes.fetch_add(1, Ordering::SeqCst);
        let bytes: [u8; 8] = captured
            .as_ref()
            .try_into()
            .map_err(|_| Error::new(Phase::Initialization, "fixture expects one encoded f64"))?;
        Ok(Host::new(vec![f64::from_le_bytes(bytes)]))
    }));
    drop(bytes);
    let prepared = source
        .then(Upload::new(1))
        .then(Increment)
        .prepare(&context)
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(prepared.initialize().unwrap().observe().unwrap(), vec![2.5]);
    let bad = Definition::input(Input::deferred((), |_| -> Result<Host<Vec<f64>>> {
        Err(Error::new(Phase::Initialization, "truncated encoded input"))
    }))
    .then(Upload::new(1));
    assert!(
        bad.initialize(&context)
            .err()
            .unwrap()
            .to_string()
            .contains("truncated")
    );
}

/// A deliberately unavailable fixture operation with a hard precision requirement.
struct Unsupported;
impl Operation<Host<Vec<f64>>> for Unsupported {
    type Output = Series;
    fn name(&self) -> &str {
        "unsupported-fixture"
    }
    fn requirements(&self, requirements: &mut Requirements) -> Result<()> {
        requirements.require(Precision::F64)
    }
    fn prepare(
        &self,
        _: &PrepareContext<'_>,
        _: &(),
    ) -> Result<PreparedOperation<Host<Vec<f64>>, Series>> {
        Err(Error::new(
            Phase::Preparation,
            "no lowering for this fixture operation",
        ))
    }
}

/// Both requirement conflicts and unavailable lowering fail before source filling.
#[test]
fn phase2_capability_and_binding_failures_precede_materialization() {
    let context = ExecutionContext::cpu().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let loads = Arc::clone(&calls);
    let definition = Definition::input(Input::deferred((), move |_| {
        loads.fetch_add(1, Ordering::SeqCst);
        Ok(Host::new(vec![1.0_f64]))
    }))
    .then(Unsupported);
    let conflict = definition
        .prepare_with(&context, Bindings::new().with(Precision::F32))
        .err()
        .unwrap();
    assert_eq!(conflict.phase(), Phase::Preparation);
    assert!(conflict.to_string().contains("conflicting policy"));
    let unavailable = definition.prepare(&context).err().unwrap();
    assert_eq!(unavailable.operation(), Some("unsupported-fixture"));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(context.resident_bytes(), 0);
}
