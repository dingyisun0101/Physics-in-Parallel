//! Resource lifetime, budget enforcement and foreign-context rejection.

use staged_compute::{Context, CpuResources, Definition, Host, Input, Phase, ResourceLease};
use std::sync::{Arc, Mutex};

struct Admission;
impl ResourceLease for Admission {}

#[test]
fn phase4_buffer_alias_retains_admission_after_context_drop() {
    let admission = Arc::new(Admission);
    let weak = Arc::downgrade(&admission);
    let context =
        Context::cpu_with_resources(CpuResources::process().unwrap(), Some(admission)).unwrap();
    let exported = Arc::new(Mutex::new(None));
    let output = exported.clone();
    let definition = Definition::input(Input::deferred((), move |scope| {
        *output.lock().unwrap() = Some(scope.allocate(4)?);
        Ok(Host::new(()))
    }));
    let instance = definition.initialize(&context).unwrap();
    drop((instance, context, definition));
    assert!(weak.upgrade().is_some());
    let buffer = exported.lock().unwrap().take().unwrap();
    let other = Context::cpu().unwrap();
    let foreign = Definition::input(Input::deferred((), move |scope| {
        scope.read(&buffer)?;
        Ok(Host::new(()))
    }));
    let error = foreign.initialize(&other).err().unwrap();
    assert_eq!(error.phase(), Phase::Execution);
    drop(foreign);
    assert!(weak.upgrade().is_none());
}

#[test]
fn phase4_buffer_budget_rejects_exhaustion_and_recovers_without_rebinding() {
    let context =
        Context::cpu_with_resources(CpuResources::process().unwrap().with_memory_limit(4), None)
            .unwrap();
    let too_large =
        Definition::input(Input::owned(Host::new(vec![1.0_f64, 2.0]))).then(crate::Upload::new(2));
    let failure = too_large.initialize(&context).err().unwrap();
    assert_eq!(failure.phase(), Phase::Resource);
    assert_eq!(context.resident_bytes(), 0);
    let fits =
        Definition::input(Input::owned(Host::new(vec![3.0_f64]))).then(crate::Upload::new(1));
    let instance = fits.initialize(&context).unwrap();
    assert_eq!(context.resident_bytes(), 4);
    assert_eq!(instance.observe().unwrap(), vec![3.0]);
    drop(instance);
    assert_eq!(context.resident_bytes(), 0);
    let capacity = CpuResources::process().unwrap().capacity();
    assert!(CpuResources::exclusive(capacity + 1).is_err());
}
