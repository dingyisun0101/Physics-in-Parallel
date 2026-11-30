//! Retained execution, instance isolation and partial-failure integration cases.
use crate::{AddOne, Precision, Series, SeriesSpec, Upload};
use staged_compute::{
    Bindings, Definition, Error, ExecutionContext, Host, Input, Phase, PrepareContext,
    PreparedTransition, Requirements, Result, Transition,
};

/// Repeated transitions reuse storage and do not alter another launch or snapshot.
#[test]
fn phase3_independent_instances_retain_storage_and_snapshots() {
    let context = ExecutionContext::cpu().unwrap();
    for precision in [Precision::F32, Precision::F64] {
        let definition = Definition::input(Input::owned(Host::new(vec![0.0_f64, 2.0, -3.0])))
            .then(Upload::new(3))
            .with_transition(AddOne);
        let prepared = definition
            .prepare_with(&context, Bindings::new().with(precision))
            .unwrap();
        let mut first = prepared.initialize().unwrap();
        let second = prepared.initialize().unwrap();
        let snapshot = first.observe().unwrap();
        let resident = context.resident_bytes();
        for _ in 0..4 {
            first.execute().unwrap();
        }
        assert_eq!(first.completed_steps(), 4);
        assert!(!first.is_failed());
        assert_eq!(first.observe().unwrap(), vec![4.0, 6.0, 1.0]);
        assert_eq!(snapshot, vec![0.0, 2.0, -3.0]);
        assert_eq!(second.observe().unwrap(), snapshot);
        assert_eq!(second.completed_steps(), 0);
        assert_eq!(context.resident_bytes(), resident);
    }
    assert_eq!(context.resident_bytes(), 0);
}

/// Transition requiring f64; its constraint also determines initialization.
struct RequireDouble;
impl Transition<Series> for RequireDouble {
    fn name(&self) -> &str {
        "requires-double"
    }
    fn requirements(&self, requirements: &mut Requirements) -> Result<()> {
        requirements.require(Precision::F64)
    }
    fn prepare(
        &self,
        context: &PrepareContext<'_>,
        metadata: &SeriesSpec,
    ) -> Result<PreparedTransition<Series>> {
        AddOne.prepare(context, metadata)
    }
}

/// Initialization and retained execution share one resolution, not two selections.
#[test]
fn phase3_transition_requirements_bind_initialization_once() {
    let context = ExecutionContext::cpu().unwrap();
    let definition = Definition::input(Input::owned(Host::new(vec![16_777_216.0_f64])))
        .then(Upload::new(1))
        .with_transition(RequireDouble);
    let mut instance = definition.initialize(&context).unwrap();
    assert_eq!(instance.binding::<Precision>(), Some(&Precision::F64));
    instance.execute().unwrap();
    assert_eq!(instance.observe().unwrap(), vec![16_777_217.0]);
    assert!(
        definition
            .prepare_with(&context, Bindings::new().with(Precision::F32))
            .is_err()
    );
}

/// Failure after a real queued device write; this is deliberately not rollback.
struct FailAfterWrite;
impl Transition<Series> for FailAfterWrite {
    fn name(&self) -> &str {
        "fail-after-write"
    }
    fn prepare(
        &self,
        context: &PrepareContext<'_>,
        metadata: &SeriesSpec,
    ) -> Result<PreparedTransition<Series>> {
        let step = AddOne.prepare(context, metadata)?;
        Ok(PreparedTransition::new(move |context, value| {
            step.execute(context, value)?;
            Err(Error::new(
                Phase::Execution,
                "injected failure after queued write",
            ))
        }))
    }
}

/// Failed state cannot be observed as a coherent result or implicitly retried.
#[test]
fn phase3_partial_failure_is_drained_and_poisoned() {
    let context = ExecutionContext::cpu().unwrap();
    let definition = Definition::input(Input::owned(Host::new(vec![1.0_f64])))
        .then(Upload::new(1))
        .with_transition(FailAfterWrite);
    let prepared = definition.prepare(&context).unwrap();
    let mut failed = prepared.initialize().unwrap();
    let independent = prepared.initialize().unwrap();
    let error = failed.execute().unwrap_err();
    assert_eq!(error.operation(), Some("fail-after-write"));
    assert!(failed.is_failed());
    assert_eq!(failed.completed_steps(), 0);
    assert!(failed.observe().is_err());
    assert!(failed.execute().is_err());
    assert_eq!(independent.observe().unwrap(), vec![1.0]);
    drop((failed, independent, prepared));
    assert_eq!(context.resident_bytes(), 0);
}

/// A faulty primitive attempts to change a representation after initialization.
struct Rebind;
impl Transition<Series> for Rebind {
    fn name(&self) -> &str {
        "illegal-rebind"
    }
    fn prepare(
        &self,
        _: &PrepareContext<'_>,
        _: &SeriesSpec,
    ) -> Result<PreparedTransition<Series>> {
        Ok(PreparedTransition::new(|_, value: &mut Series| {
            value.spec.precision = Precision::F64;
            Ok(())
        }))
    }
}

/// The core detects a primitive violating the immutable-binding contract.
#[test]
fn phase3_in_place_rebinding_is_rejected() {
    let context = ExecutionContext::cpu().unwrap();
    let mut instance = Definition::input(Input::owned(Host::new(vec![1.0_f64])))
        .then(Upload::new(1))
        .with_transition(Rebind)
        .initialize(&context)
        .unwrap();
    assert!(
        instance
            .execute()
            .unwrap_err()
            .to_string()
            .contains("fixed binding")
    );
    assert!(instance.is_failed());
    assert_eq!(instance.completed_steps(), 0);
}

/// Nested initialization is rejected explicitly instead of deadlocking the arena.
#[test]
fn phase3_nested_execution_returns_an_error() {
    let context = ExecutionContext::cpu().unwrap();
    let captured = context.clone();
    let nested = Definition::input(Input::deferred((), move |_| {
        Definition::input(Input::owned(Host::new(1_u64))).initialize(&captured)?;
        Ok(Host::new(2_u64))
    }));
    let error = nested.initialize(&context).err().unwrap();
    assert!(error.to_string().contains("nested execution scope"));
    assert_eq!(context.resident_bytes(), 0);
}

/// An unwinding initializer still drains and releases its partially allocated storage.
#[test]
fn phase3_initializer_panic_releases_partial_storage() {
    let context = ExecutionContext::cpu().unwrap();
    let definition = Definition::input(Input::deferred((), |context| -> Result<Host<u64>> {
        let _partial = context.allocate(8)?;
        panic!("fixture initializer panic");
    }));
    let failure = definition.initialize(&context).err().unwrap();
    assert_eq!(failure.phase(), Phase::Initialization);
    assert!(failure.to_string().contains("fixture initializer panic"));
    assert_eq!(context.resident_bytes(), 0);
    // The reentrancy guard and arena remain usable after unwinding.
    let valid = Definition::input(Input::owned(Host::new(5_u64)));
    assert_eq!(valid.initialize(&context).unwrap().observe().unwrap(), 5);
}
