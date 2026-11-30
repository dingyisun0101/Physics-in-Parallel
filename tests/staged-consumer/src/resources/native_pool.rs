//! Scoped borrowing, unwinding, recursive execution and existing JIT coexistence.
use cubecl::prelude::*;
use staged_compute::{Definition, ExecutionContext, Host, Input, Phase};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

/// Borrowed mutable chunks are complete before the owning value is exposed.
#[test]
fn native_pool_finishes_borrowed_jobs_and_nested_scopes_inline() {
    let context = ExecutionContext::cpu().unwrap();
    let definition = Definition::input(Input::deferred((), |scope| {
        let mut data = vec![0_usize; 97];
        scope.cpu_scope(|jobs| {
            for (index, chunk) in data.chunks_mut(3).enumerate() {
                jobs.spawn(move || {
                    let thread = std::thread::current().id();
                    cubecl::cpu::native::scope(|nested| {
                        assert_eq!(nested.capacity(), 1);
                        nested.spawn(move || {
                            assert_eq!(std::thread::current().id(), thread);
                            chunk.fill(index + 1);
                        });
                    });
                });
            }
        })?;
        Ok(Host::new(data))
    }));
    let actual = definition.initialize(&context).unwrap().observe().unwrap();
    assert_eq!(
        actual,
        (0..97).map(|index| index / 3 + 1).collect::<Vec<_>>()
    );
}

/// Body/worker panics drain all siblings, release reservations and leave the pool usable.
#[test]
fn native_pool_drains_panics_before_releasing_payload_and_admission() {
    for body_panic in [false, true] {
        let context = ExecutionContext::cpu().unwrap();
        let completed = Arc::new(AtomicUsize::new(0));
        let output = Arc::clone(&completed);
        let definition = Definition::input(Input::deferred((), move |scope| {
            let mut data = scope.allocate_host(8, || Ok(vec![0_u64]))?;
            let data = scope.host_mut(&mut data)?;
            scope.cpu_scope(|jobs| {
                jobs.spawn(|| {
                    data[0] = 17;
                    output.fetch_add(1, Ordering::SeqCst);
                });
                if body_panic {
                    panic!("deliberate native scope body panic");
                }
                jobs.spawn(|| panic!("deliberate native worker panic"));
                for _ in 0..5 {
                    jobs.spawn(|| {
                        output.fetch_add(1, Ordering::SeqCst);
                    });
                }
            })?;
            Ok(Host::new(()))
        }));
        assert!(definition.initialize(&context).is_err());
        assert_eq!(
            completed.load(Ordering::SeqCst),
            if body_panic { 1 } else { 6 }
        );
        assert_eq!(context.resident_bytes(), 0);
        let subsequent = Definition::input(Input::deferred((), |scope| {
            let done = AtomicUsize::new(0);
            scope.cpu_scope(|jobs| {
                jobs.spawn(|| {
                    done.store(1, Ordering::SeqCst);
                })
            })?;
            Ok(Host::new(done.into_inner()))
        }));
        assert_eq!(
            subsequent.initialize(&context).unwrap().observe().unwrap(),
            1
        );
    }
}

/// A worker cannot wait recursively on its parent's compute arena.
#[test]
fn native_pool_workers_reject_recursive_compute_execution() {
    let context = ExecutionContext::cpu().unwrap();
    let captured = context.clone();
    let definition = Definition::input(Input::deferred((), move |scope| {
        scope.cpu_scope(|jobs| {
            for _ in 0..jobs.capacity() + 1 {
                jobs.spawn(|| {
                    let child = Definition::input(Input::owned(Host::new(1_u8)));
                    let error = child.initialize(&captured).err().unwrap();
                    assert_eq!(error.phase(), Phase::Execution);
                });
            }
        })?;
        Ok(Host::new(()))
    }));
    definition.initialize(&context).unwrap();
}

/// A drained worker panic poisons retained state and cannot count as a completed step.
#[test]
fn native_pool_worker_panic_poison_is_reported_by_retained_instance() {
    use staged_compute::{PrepareContext, PreparedTransition, Result, Transition};
    struct Fail;
    impl Transition<Host<u8>> for Fail {
        fn name(&self) -> &str {
            "native-worker-failure"
        }
        fn prepare(&self, _: &PrepareContext<'_>, _: &()) -> Result<PreparedTransition<Host<u8>>> {
            Ok(PreparedTransition::new(|context, _| {
                context.cpu_scope(|scope| {
                    scope.spawn(|| panic!("deliberate retained worker panic"))
                })?;
                Ok(())
            }))
        }
    }
    let context = ExecutionContext::cpu().unwrap();
    let mut instance = Definition::input(Input::owned(Host::new(0_u8)))
        .with_transition(Fail)
        .initialize(&context)
        .unwrap();
    let failure = instance.execute().unwrap_err();
    assert_eq!(failure.phase(), Phase::Execution);
    assert_eq!(failure.operation(), Some("native-worker-failure"));
    assert!(instance.is_failed());
    assert_eq!(instance.completed_steps(), 0);
    assert!(instance.observe().is_err());
    assert!(instance.execute().is_err());
}

/// Native task bodies coexist with original barrier kernels in the same workers.
#[test]
fn native_pool_reuses_dispatcher_after_jit_barrier_work() {
    let context = ExecutionContext::cpu().unwrap();
    for _ in 0..2 {
        let native = Definition::input(Input::deferred((), |scope| {
            let mut data = [0_usize; 32];
            scope.cpu_scope(|jobs| {
                for value in &mut data {
                    jobs.spawn(|| *value = 1);
                }
            })?;
            assert_eq!(data, [1; 32]);
            Ok(Host::new(()))
        }));
        native.initialize(&context).unwrap();
        let client = cubecl::Device::cpu().unwrap().client();
        let output = client.empty(4 * size_of::<u32>());
        // SAFETY: four units share four u32 slots and write distinct output slots.
        unsafe {
            barrier_output::launch(
                &client,
                CubeCount::new_single(),
                CubeDim::new_1d(4),
                BufferArg::from_raw_parts(output.clone(), 4),
            );
        }
        let bytes = client.read_one(output).unwrap();
        assert_eq!(u32::from_bytes(&bytes), &[10; 4]);
    }
}

/// Original CubeCL barrier semantics exercised beside native submissions.
#[cube(launch)]
fn barrier_output(output: &mut [u32]) {
    let mut shared = Shared::new_slice(4usize);
    shared[UNIT_POS as usize] = UNIT_POS + 1;
    sync_cube();
    output[UNIT_POS as usize] = shared[0] + shared[1] + shared[2] + shared[3];
}
