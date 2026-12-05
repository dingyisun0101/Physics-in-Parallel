//! Hardware qualification is explicit; ordinary CPU builds do not require a GPU.
use crate::*;

/// A primitive that violates immutable metadata permanently invalidates its owner.
#[cfg(feature = "cpu")]
#[test]
fn immediate_edits_keep_bindings_and_reject_metadata_corruption() {
    #[derive(Clone)]
    struct Bound {
        descriptor: u8,
        value: u8,
    }
    impl Value for Bound {
        type Metadata = u8;
        type Snapshot = u8;
        fn metadata(&self) -> u8 {
            self.descriptor
        }
        fn buffers(&self) -> Vec<Buffer> {
            Vec::new()
        }
        fn observe(&self, _: &KernelContext<'_>) -> Result<u8> {
            Ok(self.value)
        }
    }
    struct Change(bool);
    impl Edit<Bound> for Change {
        type Output = ();
        fn edit(self, _: &KernelContext<'_>, value: &mut Bound) -> Result<()> {
            value.value = 9;
            if self.0 {
                value.descriptor += 1;
            }
            Ok(())
        }
    }
    let environment = ExecutionContext::cpu().unwrap();
    let initial = Input::deferred(1, |_| {
        Ok(Bound {
            descriptor: 1,
            value: 2,
        })
    });
    let mut state = Definition::input(initial)
        .prepare(&environment)
        .unwrap()
        .initialize()
        .unwrap();
    let derived = state.derive(1, |_, value| Ok(value.clone())).unwrap();
    let combined = state
        .derive_with(&derived, 1, |_, left, right| {
            Ok(Bound {
                descriptor: 1,
                value: left.value + right.value,
            })
        })
        .unwrap();
    for report in [derived.placement_report(), combined.placement_report()] {
        assert_eq!(report.target, ExecutionTarget::Cpu);
        assert_eq!(
            report.reason,
            environment.placement_for(ExecutionProfile::Cpu).reason
        );
    }
    assert_eq!(combined.observe().unwrap(), 4);
    state.edit_with(Change(false)).unwrap();
    assert_eq!(state.observe().unwrap(), 9);
    assert!(state.edit_with(Change(true)).is_err());
    assert!(state.observe().is_err());
    assert!(state.edit_with(Change(false)).is_err());
    assert_eq!(derived.observe().unwrap(), 2);
}

/// Completed scopes release dead allocations and reject unavailable targets.
#[cfg(feature = "cpu")]
#[test]
fn cpu_completion_releases_scope_retention_and_target_errors_restore_state() {
    let context = ExecutionContext::cpu().unwrap();
    context
        .scope_on(
            ExecutionTarget::Cpu,
            Phase::Execution,
            Vec::new(),
            |scope| {
                let live = scope.upload(&[0; 4])?;
                let dead = scope.upload(&[0; 4])?;
                scope.complete_pending()?;
                drop(dead);
                assert_eq!(context.resident_bytes(), 4);
                assert!(scope.on_target(ExecutionTarget::Gpu, |_| Ok(())).is_err());
                assert_eq!(scope.target(), ExecutionTarget::Cpu);
                drop(live);
                assert_eq!(context.resident_bytes(), 0);
                Ok(())
            },
        )
        .unwrap();
}

#[test]
fn disabled_cuda_is_reported_without_losing_cpu_inventory() {
    let environment = ComputeEnvironment::inspect();
    assert!(environment.cpu.capacity.unwrap() > 0);
    #[cfg(not(feature = "cuda"))]
    assert_eq!(
        environment.cuda,
        BackendStatus::Unavailable(BackendDiagnostic::NotBuilt)
    );
}

#[cfg(feature = "cpu")]
#[test]
fn cpu_context_rejects_ignored_gpu_options() {
    assert!(ExecutionContext::builder().require_gpu().build().is_err());
    assert!(
        ExecutionContext::builder()
            .mode(ExecutionMode::Mixed)
            .gpu_device(DeviceId::Cpu)
            .build()
            .is_err()
    );
    assert!(
        ExecutionContext::builder()
            .mode(ExecutionMode::Mixed)
            .gpu_memory_limit_bytes(0)
            .build()
            .is_err()
    );
    let context = ExecutionContext::cpu().unwrap();
    assert_eq!(context.report().mode, ExecutionMode::Cpu);
    assert_eq!(context.report().gpu, None);
}

#[cfg(all(feature = "cpu", not(feature = "cuda")))]
#[test]
fn missing_optional_gpu_falls_back_but_required_gpu_fails() {
    let context = ExecutionContext::mixed().unwrap();
    assert_eq!(
        context.report().gpu_diagnostic,
        Some(BackendDiagnostic::NotBuilt)
    );
    assert!(
        ExecutionContext::builder()
            .mode(ExecutionMode::Mixed)
            .require_gpu()
            .build()
            .is_err()
    );
}

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;
    use crate::ExecutionMode;
    use cubecl::prelude::*;
    #[cube(launch)]
    fn invert(values: &mut [u32]) {
        if ABSOLUTE_POS < values.len() {
            values[ABSOLUTE_POS] = !values[ABSOLUTE_POS];
        }
    }
    #[cube(launch)]
    fn replace(values: &mut [u32]) {
        if ABSOLUTE_POS < values.len() {
            values[ABSOLUTE_POS] = 7;
        }
    }
    #[cube(launch)]
    fn inverse_copy(source: &[u32], destination: &mut [u32]) {
        if ABSOLUTE_POS < destination.len() {
            destination[ABSOLUTE_POS] = !source[ABSOLUTE_POS];
        }
    }
    fn context() -> ExecutionContext {
        ExecutionContext::builder()
            .mode(ExecutionMode::Mixed)
            .require_gpu()
            .build()
            .unwrap()
    }

    #[test]
    #[ignore = "requires admitted real CUDA hardware"]
    fn hardware_replicas_partial_edits_cache_aliases_and_snapshot_independence() {
        let context = context();
        let buffer = context
            .scope_on(
                ExecutionTarget::Gpu,
                Phase::Initialization,
                Vec::new(),
                |scope| scope.upload(&[1, 2, 3, 4, 5, 6, 7, 8]),
            )
            .unwrap();
        let alias = buffer.clone();
        assert_eq!(context.report().transfers.upload_bytes, 8);
        context
            .scope(Phase::Observation, vec![alias.clone()], |scope| {
                let mut snapshot = scope.read_range(&alias, 2..6)?;
                assert_eq!(snapshot, [3, 4, 5, 6]);
                snapshot[0] = 99;
                assert_eq!(scope.read_range(&buffer, 2..6)?, [3, 4, 5, 6]);
                Ok(())
            })
            .unwrap();
        assert_eq!(context.report().transfers.download_bytes, 4);
        assert_eq!(context.report().transfers.cache_hits, 1);
        context
            .scope(Phase::Execution, vec![buffer.clone()], |scope| {
                scope.write_range(&buffer, 3, &[40, 50])
            })
            .unwrap();
        let before_upload = context.report().transfers.upload_bytes;
        context
            .scope_on(
                ExecutionTarget::Gpu,
                Phase::Execution,
                vec![buffer.clone()],
                |scope| {
                    // SAFETY: one in-place u32 operation per guarded lane, eight bytes.
                    unsafe {
                        scope.launch(&[], &[&buffer], |client, _, outputs| {
                            invert::launch(
                                client,
                                CubeCount::new_single(),
                                CubeDim::new_1d(2),
                                BufferArg::from_raw_parts(outputs[0].clone(), 2),
                            );
                            Ok(())
                        })?;
                    }
                    assert_eq!(
                        scope.read(&alias)?,
                        [1_u8, 2, 3, 40, 50, 6, 7, 8].map(|byte| !byte)
                    );
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(context.report().transfers.upload_bytes - before_upload, 2);
        drop((buffer, alias));
        assert_eq!(context.resident_bytes(), 0);
    }

    #[test]
    #[ignore = "requires admitted real CUDA hardware"]
    fn hardware_overwrite_avoids_download_and_bounds_fail_before_mutation() {
        let context = context();
        let buffer = context
            .scope_on(
                ExecutionTarget::Gpu,
                Phase::Initialization,
                Vec::new(),
                |scope| scope.upload(&[1, 2, 3, 4]),
            )
            .unwrap();
        context
            .scope(Phase::Execution, vec![buffer.clone()], |scope| {
                assert!(scope.write_range(&buffer, usize::MAX, &[9]).is_err());
                assert!(scope.read_range(&buffer, 3..5).is_err());
                scope.write_range(&buffer, 0, &[9, 8, 7, 6])?;
                assert_eq!(scope.read(&buffer)?, [9, 8, 7, 6]);
                Ok(())
            })
            .unwrap();
        assert_eq!(context.report().transfers.downloads, 0);
        drop(buffer);
        assert_eq!(context.resident_bytes(), 0);
    }

    #[test]
    #[ignore = "requires admitted real CUDA hardware"]
    fn hardware_memory_limits_failed_edits_and_foreign_contexts() {
        let context = ExecutionContext::builder()
            .mode(ExecutionMode::Mixed)
            .require_gpu()
            .gpu_memory_limit_bytes(4)
            .build()
            .unwrap();
        assert!(
            context
                .scope_on(
                    ExecutionTarget::Gpu,
                    Phase::Initialization,
                    Vec::new(),
                    |scope| scope.upload(&[0; 5])
                )
                .is_err()
        );
        assert_eq!(context.resident_bytes(), 0);
        let buffer = context
            .scope_on(
                ExecutionTarget::Gpu,
                Phase::Initialization,
                Vec::new(),
                |scope| scope.upload(&[1, 2, 3, 4]),
            )
            .unwrap();
        context
            .scope(Phase::Execution, vec![buffer.clone()], |scope| {
                let failed: Result<()> = scope.edit_range(&buffer, 0..4, |bytes| {
                    bytes[0] = 99;
                    Err(Error::new(Phase::Execution, "rejected edit"))
                });
                assert!(failed.is_err());
                assert_eq!(scope.read(&buffer)?, [1, 2, 3, 4]);
                Ok(())
            })
            .unwrap();
        let other = ExecutionContext::cpu().unwrap();
        assert!(
            other
                .scope(Phase::Observation, vec![buffer.clone()], |_| Ok(()))
                .is_err()
        );
        drop(buffer);
        assert_eq!(context.resident_bytes(), 0);
    }

    #[test]
    #[ignore = "requires admitted real CUDA hardware"]
    fn hardware_verification_releases_all_scratch_storage() {
        let context = context();
        let verification = context.verify().unwrap();
        assert_eq!(verification.devices.len(), 2);
        assert_eq!(context.resident_bytes(), 0);
    }

    #[test]
    #[ignore = "requires admitted real CUDA hardware"]
    fn hardware_upload_snapshot_survives_subsequent_cpu_source_overwrite() {
        let context = context();
        context
            .scope_on(
                ExecutionTarget::Gpu,
                Phase::Execution,
                Vec::new(),
                |scope| {
                    let source = scope.on_cpu(|scope| scope.upload(&1_u32.to_ne_bytes()))?;
                    let destination = scope.allocate(4)?;
                    // SAFETY: disjoint, initialized u32 input and fully written output.
                    unsafe {
                        scope.launch_access(
                            &[
                                BufferAccess::read(&source, 0..4),
                                BufferAccess::overwrite(&destination, 0..4),
                            ],
                            |client, handles| {
                                inverse_copy::launch(
                                    client,
                                    CubeCount::new_single(),
                                    CubeDim::new_1d(1),
                                    BufferArg::from_raw_parts(handles[0].clone(), 1),
                                    BufferArg::from_raw_parts(handles[1].clone(), 1),
                                );
                                Ok(())
                            },
                        )?;
                    }
                    scope.on_cpu(|scope| scope.write_range(&source, 0, &99_u32.to_ne_bytes()))?;
                    assert_eq!(scope.read(&destination)?, (!1_u32).to_ne_bytes());
                    assert_eq!(scope.read(&source)?, 99_u32.to_ne_bytes());
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(context.resident_bytes(), 0);
    }

    #[test]
    #[ignore = "requires admitted real CUDA hardware"]
    fn hardware_failed_controller_poisoning_and_exported_allocation_lifetime() {
        struct Admission;
        impl ResourceLease for Admission {}
        let admission = std::sync::Arc::new(Admission);
        let weak_admission = std::sync::Arc::downgrade(&admission);
        let context = ExecutionContext::builder()
            .mode(ExecutionMode::Mixed)
            .require_gpu()
            .resource_lease(admission)
            .build()
            .unwrap();
        let weak_identity = std::sync::Arc::downgrade(&context.inner.memory);
        let buffer = context
            .scope_on(
                ExecutionTarget::Gpu,
                Phase::Initialization,
                Vec::new(),
                |scope| scope.upload(&[1, 2, 3, 4]),
            )
            .unwrap();
        let failed: Result<()> = context.scope(Phase::Execution, vec![buffer.clone()], |scope| {
            scope.write_range(&buffer, 0, &[9, 8, 7, 6])?;
            Err(Error::new(
                Phase::Execution,
                "controller failed after a successful write",
            ))
        });
        assert!(failed.is_err());
        assert!(
            context
                .scope(Phase::Observation, vec![buffer.clone()], |scope| scope
                    .read(&buffer))
                .is_err()
        );
        drop(context);
        assert!(weak_admission.upgrade().is_some());
        assert!(weak_identity.upgrade().is_some());
        drop(buffer);
        assert!(weak_admission.upgrade().is_none());
        assert!(weak_identity.upgrade().is_none());
    }

    #[test]
    #[ignore = "requires admitted real CUDA hardware"]
    fn hardware_gpu_overwrite_skips_stale_destination_and_preserves_other_cached_regions() {
        let context = context();
        let buffer = context
            .scope_on(
                ExecutionTarget::Gpu,
                Phase::Initialization,
                Vec::new(),
                |scope| scope.upload(&[0; 8]),
            )
            .unwrap();
        context
            .scope(Phase::Observation, vec![buffer.clone()], |scope| {
                assert_eq!(scope.read_range(&buffer, 4..8)?, [0; 4]);
                scope.write_range(&buffer, 0, &[99; 4])
            })
            .unwrap();
        let before = context.report().transfers;
        context
            .scope_on(
                ExecutionTarget::Gpu,
                Phase::Execution,
                vec![buffer.clone()],
                |scope| {
                    // SAFETY: a complete four-byte aligned u32 overwrite; no old values read.
                    unsafe {
                        scope.launch_access(
                            &[BufferAccess::overwrite(&buffer, 0..4)],
                            |client, handles| {
                                replace::launch(
                                    client,
                                    CubeCount::new_single(),
                                    CubeDim::new_1d(1),
                                    BufferArg::from_raw_parts(handles[0].clone(), 1),
                                );
                                Ok(())
                            },
                        )?;
                    }
                    assert_eq!(scope.read_range(&buffer, 4..8)?, [0; 4]);
                    assert_eq!(scope.read_range(&buffer, 0..4)?, 7_u32.to_ne_bytes());
                    Ok(())
                },
            )
            .unwrap();
        let after = context.report().transfers;
        assert_eq!(after.upload_bytes - before.upload_bytes, 0);
        assert_eq!(after.download_bytes - before.download_bytes, 4);
        assert_eq!(after.cache_hits - before.cache_hits, 1);
    }
}
/// Checkpoints release dead buffers while later errors still invalidate live aliases.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real admitted CUDA device"]
fn gpu_completion_reclaims_dead_buffers_and_retains_failure_tracking() {
    use crate::{ExecutionMode, ExecutionTarget, Phase};
    let context = super::ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    let mut escaped = None;
    let result: crate::Result<()> = context.scope_on(
        ExecutionTarget::Gpu,
        Phase::Execution,
        Vec::new(),
        |scope| {
            let live = scope.upload(&[0; 4])?;
            let dead = scope.upload(&[0; 4])?;
            // A real declared write establishes the alias failure obligation.
            scope.write_range(&live, 0, &[1; 4])?;
            scope.complete_pending()?;
            drop(dead);
            // live has GPU storage and a CPU replica after the host write.
            assert_eq!(context.resident_bytes(), 8);
            escaped = Some(live);
            Err(crate::Error::new(
                Phase::Execution,
                "deliberate later failure",
            ))
        },
    );
    assert!(result.is_err());
    let live = escaped.unwrap();
    let read = context.scope_on(
        ExecutionTarget::Cpu,
        Phase::Observation,
        vec![live.clone()],
        |scope| scope.read(&live),
    );
    assert!(read.is_err());
    drop(live);
    assert_eq!(context.resident_bytes(), 0);
}
