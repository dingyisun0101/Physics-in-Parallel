use super::runtime::ResidentStorage;
#[cfg(feature = "tensor")]
mod indexed;
#[cfg(feature = "tensor")]
mod traversal;
use crate::{Error, ErrorKind, Result, domain::Axis, scalar::Representation};
#[cfg(feature = "tensor")]
use indexed::IndexedSnapshot;
use staged_compute::{Buffer, KernelContext, Value};
use std::sync::Arc;

/// Immutable first-binding descriptor; numerical source types remain identifiable.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ObjectMetadata {
    /// Declared mathematical axis order and index sets.
    pub(crate) axes: Arc<[Axis]>,
    /// Fixed numerical representation name, not a requested future conversion.
    pub(crate) representation: &'static str,
    /// Resident format is immutable for this owner, independent of CPU/GPU residency.
    pub(crate) storage: crate::object::Storage,
    /// Immutable lifetime requirement retained for future writes and conversions.
    pub(crate) integer_bounds: Option<crate::scalar::IntegerBounds>,
}

/// Resident storage supplied by the mathematical owner to compute's lifecycle.
pub(crate) struct ResidentValue {
    /// Immutable logical binding, validated independently of its physical buffer.
    pub(crate) metadata: ObjectMetadata,
    /// Typed payload retains compute's memory accounting and admission lease.
    pub(crate) storage: ResidentStorage,
}

/// Typed independent host values; this is not a resident storage alias.
pub(crate) struct NativeSnapshot {
    /// One owned Vec<R>; erasure never changes a value's representation.
    values: Box<dyn std::any::Any + Send + Sync>,
    /// Stored entries, independently of logical cardinality and any dense cache.
    #[cfg(feature = "tensor")]
    pub(super) stored_entries: usize,
    /// Exact native payload size, independently of metadata and erased owner.
    pub(super) bytes: usize,
    #[cfg(feature = "tensor")]
    indexed: bool,
    /// Host slice caches belong to the observation, never to the resident budget.
    #[cfg(feature = "tensor")]
    expanded_bytes: std::sync::atomic::AtomicUsize,
}

impl NativeSnapshot {
    /// Moves a typed observation into its consumer without cloning numerical data.
    pub(crate) fn into_values<R: Representation>(self) -> Result<Vec<R>> {
        #[cfg(feature = "tensor")]
        if self.indexed {
            return self
                .values
                .downcast::<IndexedSnapshot<R>>()
                .map_err(|_| {
                    Error::new(
                        ErrorKind::Representation,
                        "indexed snapshot representation mismatch",
                    )
                })?
                .into_values();
        }
        self.values
            .downcast::<Vec<R>>()
            .map(|values| *values)
            .map_err(|_| {
                Error::new(
                    ErrorKind::Representation,
                    "native snapshot representation mismatch",
                )
            })
    }
    /// Captures independent native values without numerical conversion.
    pub(crate) fn new<R: crate::scalar::Representation>(values: Vec<R>) -> Self {
        Self {
            #[cfg(feature = "tensor")]
            stored_entries: values.len(),
            #[cfg(feature = "tensor")]
            indexed: false,
            #[cfg(feature = "tensor")]
            expanded_bytes: std::sync::atomic::AtomicUsize::new(0),
            bytes: std::mem::size_of_val(values.as_slice()),
            values: Box::new(values),
        }
    }
}

impl std::fmt::Debug for NativeSnapshot {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("NativeSnapshot")
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

/// Independent typed host payload before a public object's observation wrapper.
#[derive(Debug)]
pub(crate) struct NativeObservation {
    /// Logical identity and immutable numerical binding.
    pub(crate) metadata: ObjectMetadata,
    /// Owned native payload, never a mutable resident alias.
    pub(crate) values: NativeSnapshot,
}

impl NativeSnapshot {
    /// Exact host payload size, distinct from resident allocations and metadata.
    pub(crate) fn byte_len(&self) -> usize {
        #[cfg(feature = "tensor")]
        {
            self.bytes
                + self
                    .expanded_bytes
                    .load(std::sync::atomic::Ordering::Relaxed)
        }
        #[cfg(not(feature = "tensor"))]
        self.bytes
    }
    /// Checks the container type once, without numerical conversion.
    pub(crate) fn native_values<R: Representation>(&self) -> Result<&[R]> {
        #[cfg(feature = "tensor")]
        if self.indexed {
            let values=self.values.downcast_ref::<IndexedSnapshot<R>>().ok_or_else(||Error::new(ErrorKind::Representation,"observation has a different bound representation; native access never casts"))?.values()?;
            self.expanded_bytes.store(
                std::mem::size_of_val(values),
                std::sync::atomic::Ordering::Relaxed,
            );
            return Ok(values);
        }
        self.values
            .downcast_ref::<Vec<R>>()
            .map(Vec::as_slice)
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::Representation,
                    "observation has a different bound representation; native access never casts",
                )
            })
    }
}

impl Value for ResidentValue {
    type Metadata = ObjectMetadata;
    type Snapshot = NativeObservation;
    fn metadata(&self) -> ObjectMetadata {
        self.metadata.clone()
    }
    fn buffers(&self) -> Vec<Buffer> {
        self.storage.buffers()
    }
    fn observe(&self, context: &KernelContext<'_>) -> staged_compute::Result<NativeObservation> {
        Ok(NativeObservation {
            metadata: self.metadata.clone(),
            values: self.storage.snapshot(context)?,
        })
    }
}

#[cfg(feature = "tensor")]
impl NativeSnapshot {
    /// Retains independent indexed observations without logical dense materialization.
    #[cfg(feature = "cpu")]
    pub(super) fn new_indexed<R: Representation>(entries: Vec<(usize, R)>, length: usize) -> Self {
        Self {
            stored_entries: entries.len(),
            bytes: std::mem::size_of_val(entries.as_slice()),
            values: Box::new(IndexedSnapshot::new(entries, length)),
            indexed: true,
            expanded_bytes: std::sync::atomic::AtomicUsize::new(0),
        }
    }
    /// Borrows exact native entries for compressed encoding, never forcing a dense cache.
    pub(crate) fn indexed_entries<R: Representation>(
        &self,
    ) -> Result<Option<IndexedEntries<'_, R>>> {
        if !self.indexed {
            return Ok(None);
        }
        let data = self
            .values
            .downcast_ref::<IndexedSnapshot<R>>()
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::Representation,
                    "indexed observation representation mismatch",
                )
            })?;
        Ok(Some((&data.entries, data.length)))
    }
}

/// Borrowed indexed payload and its full logical cardinality; no dense expansion.
#[cfg(feature = "tensor")]
pub(crate) type IndexedEntries<'a, R> = (&'a [(usize, R)], usize);
