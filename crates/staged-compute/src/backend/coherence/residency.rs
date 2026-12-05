//! Validity of physical replicas; called once per access, never per element.
use super::super::buffer::Reservation;
use super::ranges::Ranges;
use crate::{Buffer, Error, ExecutionTarget, KernelContext, Phase, Result};
use std::ops::Range;

/// A physical replica and the regions containing the latest logical contents.
struct Replica {
    handle: cubecl::server::Handle,
    valid: Ranges,
    _reservation: Option<Reservation>,
}

/// An optional bounded read cache; snapshots returned to callers never alias it.
struct CachedRead {
    range: Range<usize>,
    bytes: Vec<u8>,
    _reservation: Reservation,
}

/// Logical allocation's coherent replicas, protected by its context execution gate.
pub(crate) struct Residency {
    cpu: Option<Replica>,
    gpu: Option<Replica>,
    reads: Vec<CachedRead>,
    failed: bool,
}

impl Residency {
    /// Tests full validity without acquiring, copying, or changing residency.
    pub(crate) fn current(&self, target: ExecutionTarget, bytes: usize) -> bool {
        !self.failed
            && self
                .replica(target)
                .as_ref()
                .is_some_and(|replica| replica.valid.covers(0..bytes))
    }

    /// Registers an initial physical allocation, including uninitialized outputs.
    pub(crate) fn new(
        target: ExecutionTarget,
        handle: cubecl::server::Handle,
        bytes: usize,
        initialized: bool,
    ) -> Self {
        let replica = Replica {
            handle,
            valid: if initialized {
                Ranges::full(bytes)
            } else {
                Ranges::default()
            },
            _reservation: None,
        };
        let mut state = Self {
            cpu: None,
            gpu: None,
            reads: Vec::new(),
            failed: false,
        };
        *state.replica_mut(target) = Some(replica);
        state
    }
    fn replica(&self, target: ExecutionTarget) -> &Option<Replica> {
        match target {
            ExecutionTarget::Cpu => &self.cpu,
            ExecutionTarget::Gpu => &self.gpu,
        }
    }
    fn replica_mut(&mut self, target: ExecutionTarget) -> &mut Option<Replica> {
        match target {
            ExecutionTarget::Cpu => &mut self.cpu,
            ExecutionTarget::Gpu => &mut self.gpu,
        }
    }
    fn other(target: ExecutionTarget) -> ExecutionTarget {
        match target {
            ExecutionTarget::Cpu => ExecutionTarget::Gpu,
            ExecutionTarget::Gpu => ExecutionTarget::Cpu,
        }
    }
    fn ready(&self) -> Result<()> {
        if self.failed {
            Err(Error::new(
                Phase::Execution,
                "logical allocation failed; initialize independent state",
            ))
        } else {
            Ok(())
        }
    }
    /// Acquires the latest requested region, copying only missing intervals.
    pub(crate) fn acquire(
        &mut self,
        scope: &KernelContext<'_>,
        buffer: &Buffer,
        target: ExecutionTarget,
        range: Range<usize>,
        preserve: bool,
    ) -> Result<cubecl::server::Handle> {
        self.ready()?;
        if self.replica(target).is_none() {
            let reservation = scope
                .memory_for(target)?
                .reserve(buffer.byte_len().max(1))?;
            let handle = scope.client_for(target)?.empty(buffer.byte_len().max(1));
            *self.replica_mut(target) = Some(Replica {
                handle,
                valid: Ranges::default(),
                _reservation: Some(reservation),
            });
        }
        if preserve {
            let missing = self
                .replica(target)
                .as_ref()
                .unwrap()
                .valid
                .missing(range.clone());
            let other = Self::other(target);
            for needed in missing {
                let source = self
                    .replica(other)
                    .as_ref()
                    .filter(|replica| replica.valid.covers(needed.clone()))
                    .ok_or_else(|| {
                        Error::new(Phase::Execution, "read of uninitialized numerical storage")
                    })?;
                let source_handle = slice(&source.handle, buffer.byte_len(), needed.clone());
                let bytes = scope
                    .client_for(other)?
                    .read_one(source_handle)
                    .map_err(|error| Error::caused_by(Phase::Backend, error))?;
                // CPU reads may alias their live allocation. An owned snapshot keeps
                // a later source edit from racing an asynchronous destination write.
                let bytes = cubecl::bytes::Bytes::from_bytes_vec(bytes.to_vec());
                let destination = slice(
                    &self.replica(target).as_ref().unwrap().handle,
                    buffer.byte_len(),
                    needed.clone(),
                );
                scope.client_for(target)?.write(&destination, bytes);
                scope.record_transfer(other, needed.len());
                self.replica_mut(target).as_mut().unwrap().valid.add(needed);
            }
        }
        Ok(slice(
            &self.replica(target).as_ref().unwrap().handle,
            buffer.byte_len(),
            range,
        ))
    }
    /// Publishes one declared write and invalidates every intersecting replica/cache.
    pub(crate) fn written(&mut self, target: ExecutionTarget, range: Range<usize>) {
        self.replica_mut(target)
            .as_mut()
            .unwrap()
            .valid
            .add(range.clone());
        if let Some(other) = self.replica_mut(Self::other(target)) {
            other.valid.remove(range.clone());
        }
        self.reads
            .retain(|cached| cached.range.end <= range.start || cached.range.start >= range.end);
    }
    /// Reads a host snapshot, reusing exact or covering cached observations.
    pub(crate) fn read(
        &mut self,
        scope: &KernelContext<'_>,
        buffer: &Buffer,
        range: Range<usize>,
    ) -> Result<Vec<u8>> {
        self.ready()?;
        if let Some(cached) = self
            .reads
            .iter()
            .find(|cached| cached.range.start <= range.start && cached.range.end >= range.end)
        {
            scope.record_cache_hit();
            return Ok(cached.bytes
                [range.start - cached.range.start..range.end - cached.range.start]
                .to_vec());
        }
        let mut result = vec![0; range.len()];
        // A logical region can be split between CPU edits and GPU computation.
        let mut missing = Ranges::default();
        for target in [ExecutionTarget::Cpu, ExecutionTarget::Gpu] {
            let Some(replica) = self.replica(target) else {
                continue;
            };
            for valid in replica.valid.intersection(range.clone()) {
                for needed in missing.missing(valid) {
                    let bytes = scope
                        .client_for(target)?
                        .read_one(slice(&replica.handle, buffer.byte_len(), needed.clone()))
                        .map_err(|error| Error::caused_by(Phase::Observation, error))?;
                    result[needed.start - range.start..needed.end - range.start]
                        .copy_from_slice(&bytes);
                    if target == ExecutionTarget::Gpu {
                        scope.record_transfer(target, needed.len());
                    }
                    missing.add(needed);
                }
            }
        }
        if !missing.covers(range.clone()) {
            return Err(Error::new(
                Phase::Observation,
                "read of uninitialized numerical storage",
            ));
        }
        // Caching is optional: a full cache must not prevent an otherwise valid snapshot.
        if let Ok(reservation) = scope
            .memory_for(ExecutionTarget::Cpu)?
            .reserve(result.len())
        {
            self.reads.retain(|cached| {
                cached.range.end <= range.start || cached.range.start >= range.end
            });
            self.reads.push(CachedRead {
                range,
                bytes: result.clone(),
                _reservation: reservation,
            });
        }
        Ok(result)
    }
    /// Lists all physical allocations that may carry pending work.
    pub(crate) fn handles(&self) -> Vec<(ExecutionTarget, cubecl::server::Handle)> {
        [ExecutionTarget::Cpu, ExecutionTarget::Gpu]
            .into_iter()
            .filter_map(|target| {
                self.replica(target)
                    .as_ref()
                    .map(|replica| (target, replica.handle.clone()))
            })
            .collect()
    }
    /// Prevents partial device writes from being reused through exported aliases.
    pub(crate) fn fail(&mut self) {
        self.failed = true;
        self.reads.clear();
    }
    /// Whether any contents exist; legacy output hooks conservatively preserve them.
    pub(crate) fn initialized(&self) -> bool {
        self.cpu
            .as_ref()
            .is_some_and(|replica| !replica.valid.is_empty())
            || self
                .gpu
                .as_ref()
                .is_some_and(|replica| !replica.valid.is_empty())
    }
}

/// CubeCL handle subview; byte offsets refer to this logical allocation.
pub(crate) fn slice(
    handle: &cubecl::server::Handle,
    size: usize,
    range: Range<usize>,
) -> cubecl::server::Handle {
    handle
        .clone()
        .offset_start(range.start as u64)
        .offset_end((size - range.end) as u64)
}
