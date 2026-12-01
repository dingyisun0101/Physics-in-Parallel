use super::prepare::runtime::DenseStorage;
use super::{Axis, Selection, selection::ResolvedSelection};
use crate::{Error, ErrorKind, Result, domain::Domain};
use staged_compute::{Buffer, Instance, KernelContext, Value};
use std::{marker::PhantomData, sync::Arc};

/// Immutable first-binding descriptor; numerical source types remain identifiable.
#[derive(Clone, Debug, PartialEq)]
pub(in crate::tensor) struct TensorMetadata {
    /// Declared mathematical axis order and index sets.
    pub(in crate::tensor) axes: Arc<[Axis]>,
    /// Fixed numerical representation name, not a requested future conversion.
    pub(in crate::tensor) representation: &'static str,
    /// Immutable lifetime requirement retained for future writes and conversions.
    pub(in crate::tensor) integer_bounds: Option<crate::scalar::IntegerBounds>,
}

/// Resident storage supplied by the mathematical owner to compute's lifecycle.
pub(in crate::tensor) struct ResidentTensor {
    /// Immutable logical binding, validated independently of its physical buffer.
    pub(in crate::tensor) metadata: TensorMetadata,
    /// Typed payload retains compute's memory accounting and admission lease.
    pub(in crate::tensor) storage: DenseStorage,
}

/// Typed independent host values; this is not a resident storage alias.
pub(in crate::tensor) struct NativeSnapshot {
    /// One owned Vec<R>; erasure never changes a value's representation.
    values: Box<dyn std::any::Any + Send + Sync>,
    /// Exact native payload size, independently of metadata and erased owner.
    bytes: usize,
}

impl NativeSnapshot {
    /// Captures independent native values without numerical conversion.
    pub(in crate::tensor) fn new<R: crate::scalar::Representation>(values: Vec<R>) -> Self {
        Self {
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

/// Independent host observation retaining logical indices and representation.
#[derive(Debug)]
pub struct TensorObservation {
    /// Mathematical identity of the observed entries, not physical strides.
    pub(in crate::tensor) metadata: TensorMetadata,
    /// Owned typed observation; not an alias of resident mutable storage.
    pub(in crate::tensor) values: NativeSnapshot,
}

impl TensorObservation {
    /// Borrows the observed logical axes in declared order.
    pub fn axes(&self) -> &[Axis] {
        &self.metadata.axes
    }
    /// Borrows the immutable integer lifetime requirement when one was declared or derived.
    pub fn integer_bounds(&self) -> Option<&crate::scalar::IntegerBounds> {
        self.metadata.integer_bounds.as_ref()
    }
    /// Reports the actual numerical representation without converting values.
    pub fn representation_name(&self) -> &'static str {
        self.metadata.representation
    }
    /// Reports owned host payload, separately from backend resident allocation.
    pub fn byte_len(&self) -> usize {
        self.values.bytes
    }
    /// Borrows already observed native values only when their representation matches.
    /// This checks the type once and never casts or copies elements.
    pub fn native_values<R: crate::scalar::Representation>(&self) -> Result<&[R]> {
        self.values
            .values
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

impl Value for ResidentTensor {
    type Metadata = TensorMetadata;
    type Snapshot = TensorObservation;
    fn metadata(&self) -> TensorMetadata {
        self.metadata.clone()
    }
    fn buffers(&self) -> Vec<Buffer> {
        Vec::new()
    }
    fn observe(&self, context: &KernelContext<'_>) -> staged_compute::Result<TensorObservation> {
        Ok(TensorObservation {
            metadata: self.metadata.clone(),
            values: self.storage.snapshot(context)?,
        })
    }
}

/// Independent initialized owner; it has no Clone implementation or dtype setter.
///
/// Memory accounting and admission follow compute's initialization lifecycle.
pub struct TensorState<D: Domain> {
    /// Compute owns resources, numerical buffers and initialization lifetime.
    pub(in crate::tensor) instance: Instance<ResidentTensor>,
    /// Metadata is available without observing or transferring numerical values.
    pub(in crate::tensor) metadata: TensorMetadata,
    /// Mathematical domain is independent of the bound physical representation.
    pub(in crate::tensor) domain: PhantomData<D>,
}

/// Shared access to selected ready values; cannot outlive the initialized owner.
pub struct ReadyTensorView<'a, D: Domain> {
    /// Actual owner borrow; no cloned mutable state handle escapes.
    owner: &'a TensorState<D>,
    /// Prevalidated logical mapping into the owner.
    selection: ResolvedSelection,
}

/// Exclusive access capability for an injective ready region.
pub struct ReadyTensorViewMut<'a, D: Domain> {
    /// Shared reference is internal; mutation requires this non-cloneable capability.
    owner: &'a TensorState<D>,
    /// Disjoint region established at construction before exposing capabilities.
    selection: ResolvedSelection,
    /// Retains the exclusive owner borrow across all split views' lifetimes.
    exclusive: PhantomData<&'a mut TensorState<D>>,
}

impl<D: Domain> TensorState<D> {
    /// Reports the representation fixed before initialization, without observation.
    pub fn representation_name(&self) -> &'static str {
        self.metadata.representation
    }
    /// Borrows the immutable integer lifetime requirement when declared or derived.
    pub fn integer_bounds(&self) -> Option<&crate::scalar::IntegerBounds> {
        self.metadata.integer_bounds.as_ref()
    }
    /// Borrows logical axes without host observation or dtype rebinding.
    pub fn axes(&self) -> &[Axis] {
        &self.metadata.axes
    }
    /// Makes an independent observation through compute-managed readback.
    pub fn observe(&self) -> Result<TensorObservation> {
        self.instance
            .observe()
            .map_err(|error| Error::new(ErrorKind::Execution, error.to_string()))
    }
    /// Borrows a read-only ready region; no elements are copied or transferred.
    pub fn view(&self, selection: Selection) -> Result<ReadyTensorView<'_, D>> {
        Ok(ReadyTensorView {
            selection: selection.resolve(self.axes())?,
            owner: self,
        })
    }
    /// Borrows a mutable ready region with exclusive source ownership.
    pub fn view_mut(&mut self, selection: Selection) -> Result<ReadyTensorViewMut<'_, D>> {
        Ok(ReadyTensorViewMut {
            selection: selection.resolve(self.axes())?,
            owner: self,
            exclusive: PhantomData,
        })
    }
    /// Proves every region disjoint before exposing multiple mutable capabilities.
    pub fn split_views_mut(
        &mut self,
        selections: impl IntoIterator<Item = Selection>,
    ) -> Result<Vec<ReadyTensorViewMut<'_, D>>> {
        let selections: Vec<_> = selections
            .into_iter()
            .map(|selection| selection.resolve(self.axes()))
            .collect::<Result<_>>()?;
        for (index, selection) in selections.iter().enumerate() {
            if selections[..index]
                .iter()
                .any(|earlier| !selection.disjoint(earlier))
            {
                return Err(Error::new(
                    ErrorKind::Aliasing,
                    "mutable view regions overlap or cannot be proven disjoint",
                ));
            }
        }
        Ok(selections
            .into_iter()
            .map(|selection| ReadyTensorViewMut {
                owner: &*self,
                selection,
                exclusive: PhantomData,
            })
            .collect())
    }
}
impl<D: Domain> ReadyTensorView<'_, D> {
    /// Copies only this region into an independent host observation.
    pub fn observe(&self) -> Result<TensorObservation> {
        self.owner.observe_selection(&self.selection)
    }
    /// Borrows selected mathematical axes, preserving original labels.
    pub fn axes(&self) -> &[Axis] {
        &self.selection.axes
    }
    /// Reports the fixed representation inherited from the source owner.
    pub fn representation_name(&self) -> &'static str {
        self.owner.metadata.representation
    }
}
impl<D: Domain> ReadyTensorViewMut<'_, D> {
    /// Observes the selected region while retaining its exclusive access capability.
    pub fn observe(&self) -> Result<TensorObservation> {
        self.owner.observe_selection(&self.selection)
    }
    /// Borrows selected mathematical axes without changing exclusive access.
    pub fn axes(&self) -> &[Axis] {
        &self.selection.axes
    }
    /// Reports the fixed source representation; views cannot rebind it.
    pub fn representation_name(&self) -> &'static str {
        self.owner.metadata.representation
    }
}

/// Read-only measurement, distinct from mutation of authoritative resident state.
struct SelectedObservation<'a>(&'a ResolvedSelection);

impl staged_compute::Observation<ResidentTensor> for SelectedObservation<'_> {
    type Output = TensorObservation;
    fn observe(
        &self,
        context: &KernelContext<'_>,
        value: &ResidentTensor,
    ) -> staged_compute::Result<Self::Output> {
        let mut metadata = value.metadata.clone();
        metadata.axes = Arc::clone(&self.0.axes);
        Ok(TensorObservation {
            metadata,
            values: value
                .storage
                .snapshot_selection(context, &value.metadata.axes, self.0)?,
        })
    }
}

impl<D: Domain> TensorState<D> {
    /// Reuses compute's observation scope, returning an independent selected copy.
    fn observe_selection(&self, selection: &ResolvedSelection) -> Result<TensorObservation> {
        self.instance
            .observe_with(SelectedObservation(selection))
            .map_err(|error| Error::new(ErrorKind::Execution, error.to_string()))
    }
}
