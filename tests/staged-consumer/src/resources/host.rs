//! Native CPU allocation admission and independent execution.
use super::Admission;
use staged_compute::{CpuResources, Definition, ExecutionContext, Host, Input, Phase};
use std::sync::{Arc, Mutex};

/// Failed native initialization returns its reservation on both error paths.
#[test]
fn native_initializer_errors_and_panics_release_budget() {
    let context = ExecutionContext::cpu_with_resources(
        CpuResources::process().unwrap().with_memory_limit(8),
        None,
    )
    .unwrap();
    for panic in [false, true] {
        let definition = Definition::input(Input::deferred((), move |scope| {
            let _value = scope.allocate_host(8, || -> staged_compute::Result<Vec<f64>> {
                if panic {
                    panic!("deliberate native initializer failure");
                }
                Err(staged_compute::Error::new(
                    Phase::Initialization,
                    "deliberate failure",
                ))
            })?;
            Ok(Host::new(()))
        }));
        assert!(definition.initialize(&context).is_err());
        assert_eq!(context.resident_bytes(), 0);
    }
}

/// Independent CPU-owned values do not contend for an unused CubeCL arena.
#[test]
fn independent_host_scopes_can_overlap_without_backend_submission() {
    use std::sync::{Condvar, mpsc};
    let context = ExecutionContext::cpu().unwrap();
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let (tx, rx) = mpsc::channel();
    std::thread::scope(|threads| {
        let mut handles = Vec::new();
        for _ in 0..2 {
            let context = &context;
            let release = Arc::clone(&release);
            let tx = tx.clone();
            handles.push(threads.spawn(move || {
                let definition = Definition::input(Input::deferred((), move |scope| {
                    let value = scope.allocate_host(8, || Ok(1.0_f64))?;
                    tx.send(()).unwrap();
                    let (lock, ready) = &*release;
                    let mut released = lock.lock().unwrap();
                    while !*released {
                        released = ready.wait(released).unwrap();
                    }
                    assert_eq!(*scope.host(&value)?, 1.0);
                    Ok(Host::new(()))
                }));
                definition.initialize(context).unwrap();
            }));
        }
        let overlapped = rx.recv_timeout(std::time::Duration::from_secs(2)).is_ok()
            && rx.recv_timeout(std::time::Duration::from_secs(2)).is_ok();
        let (lock, ready) = &*release;
        *lock.lock().unwrap() = true;
        ready.notify_all();
        for handle in handles {
            handle.join().unwrap();
        }
        assert!(
            overlapped,
            "independent host work was serialized by the backend arena"
        );
    });
    assert_eq!(context.resident_bytes(), 0);
}

/// CPU allocations retain admission, reject foreign access and charge before filling.
#[test]
fn native_allocation_admission_budget_and_foreign_context_are_checked() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let admission = Arc::new(Admission);
    let weak = Arc::downgrade(&admission);
    let context = ExecutionContext::cpu_with_resources(
        CpuResources::process().unwrap().with_memory_limit(8),
        Some(admission),
    )
    .unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let captured = Arc::clone(&calls);
    let rejected = Definition::input(Input::deferred((), move |scope| {
        let _allocation = scope.allocate_host(16, || {
            captured.fetch_add(1, Ordering::SeqCst);
            Ok(vec![0.0_f64; 2])
        })?;
        Ok(Host::new(()))
    }));
    assert_eq!(
        rejected.initialize(&context).err().unwrap().phase(),
        Phase::Resource
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(context.resident_bytes(), 0);
    let exported = Arc::new(Mutex::new(None));
    let output = Arc::clone(&exported);
    let fits = Definition::input(Input::deferred((), move |scope| {
        let mut value = scope.allocate_host(8, || Ok(vec![1.5_f64]))?;
        scope.host_mut(&mut value)?[0] += 0.5;
        assert_eq!(scope.host(&value)?, &[2.0]);
        *output.lock().unwrap() = Some(value);
        Ok(Host::new(()))
    }));
    let instance = fits.initialize(&context).unwrap();
    assert_eq!(context.resident_bytes(), 8);
    drop((instance, context, fits, rejected));
    assert!(weak.upgrade().is_some());
    let value = exported.lock().unwrap().take().unwrap();
    let foreign = Definition::input(Input::deferred((), move |scope| {
        scope.host(&value)?;
        Ok(Host::new(()))
    }));
    let other = ExecutionContext::cpu().unwrap();
    assert_eq!(
        foreign.initialize(&other).err().unwrap().phase(),
        Phase::Execution
    );
    drop(foreign);
    assert!(weak.upgrade().is_none());
}
