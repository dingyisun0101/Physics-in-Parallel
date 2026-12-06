//! Ready tensor ownership, observations and borrow-confined selected views.
use super::*;

/// Independent host observation retaining logical indices and representation.
#[derive(Debug)]
pub struct TensorObservation {
    /// Mathematical identity of the observed entries, not physical strides.
    pub(in crate::tensor) metadata: ObjectMetadata,
    /// Owned typed observation; not an alias of resident mutable storage.
    pub(in crate::tensor) values: NativeSnapshot,
}

impl TensorObservation {
    /// Moves the private snapshot without an additional allocation or numerical conversion.
    pub(crate) fn into_native(self) -> crate::preparation::value::NativeObservation {
        crate::preparation::value::NativeObservation {
            metadata: self.metadata,
            values: self.values,
        }
    }
    /// Encodes exact logical-order values and metadata without a numerical conversion.
    pub fn encoded_object(&self) -> Result<crate::input::EncodedObject> {
        crate::input::encode_object(&self.values, &self.metadata)
    }

    /// Borrows the observed logical axes in declared order.
    pub fn axes(&self) -> &[Axis] {
        &self.metadata.axes
    }
    /// Borrows the immutable integer lifetime requirement when one was declared or derived.
    pub fn integer_bounds(&self) -> Option<&crate::scalar::IntegerBounds> {
        self.metadata.integer_bounds.as_ref()
    }
    /// Reports the immutable resident format of the observed object.
    pub fn storage(&self) -> super::Storage {
        self.metadata.storage
    }
    /// Reports the actual numerical representation without converting values.
    pub fn representation_name(&self) -> &'static str {
        self.metadata.representation
    }
    /// Reports owned host payload, including any explicitly requested dense slice cache.
    pub fn byte_len(&self) -> usize {
        self.values.byte_len()
    }
    /// Borrows already observed native values only when their representation matches.
    /// Sparse and compact observations instantiate an independent dense host cache on first slice access.
    /// This checks the type once and never casts numerical values.
    pub fn native_values<R: crate::scalar::Representation>(&self) -> Result<&[R]> {
        self.values.native_values::<R>()
    }
}

/// Independent initialized owner; it has no Clone implementation or dtype setter.
///
/// Memory accounting and admission follow compute's initialization lifecycle.
pub struct TensorState {
    /// Compute owns resources, numerical buffers and initialization lifetime.
    pub(in crate::tensor) instance: RwLock<Instance<ResidentValue>>,
    /// Metadata is available without observing or transferring numerical values.
    pub(in crate::tensor) metadata: ObjectMetadata,
}

/// Shared access to selected ready values; cannot outlive the initialized owner.
pub struct ReadyTensorView<'a> {
    /// Actual owner borrow; no cloned mutable state handle escapes.
    pub(super) owner: &'a TensorState,
    /// Prevalidated logical mapping into the owner.
    pub(super) selection: ResolvedSelection,
}

/// Exclusive access capability for an injective ready region.
pub struct ReadyTensorViewMut<'a> {
    /// Shared reference is internal; mutation requires this non-cloneable capability.
    pub(super) owner: &'a TensorState,
    /// Disjoint region established at construction before exposing capabilities.
    pub(super) selection: ResolvedSelection,
    /// Retains the exclusive owner borrow across all split views' lifetimes.
    pub(super) exclusive: PhantomData<&'a mut TensorState>,
}

impl TensorState {
    /// Borrows immutable kernel metadata without exposing mutable storage or frontend fields.
    #[cfg(any(feature = "algorithms", feature = "structures"))]
    pub(crate) fn bound_metadata(&self) -> &ObjectMetadata {
        &self.metadata
    }
    /// Reports the immutable resident format without reading numerical values.
    pub fn storage(&self) -> super::Storage {
        self.metadata.storage
    }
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
    /// Encodes coherent current values; any required transfer is handled by compute.
    pub fn encoded_object(&self) -> Result<crate::input::EncodedObject> {
        self.observe()?.encoded_object()
    }
    /// Makes an independent observation through compute-managed readback.
    pub fn observe(&self) -> Result<TensorObservation> {
        self.instance()?
            .observe()
            .map(|observed| TensorObservation {
                metadata: observed.metadata,
                values: observed.values,
            })
            .map_err(|error| Error::new(ErrorKind::Execution, error.to_string()))
    }
    /// Borrows a read-only ready region; no elements are copied or transferred.
    pub fn view(&self, selection: Selection) -> Result<ReadyTensorView<'_>> {
        Ok(ReadyTensorView {
            selection: selection.resolve(self.axes())?,
            owner: self,
        })
    }
    /// Borrows a mutable ready region with exclusive source ownership.
    pub fn view_mut(&mut self, selection: Selection) -> Result<ReadyTensorViewMut<'_>> {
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
    ) -> Result<Vec<ReadyTensorViewMut<'_>>> {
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

impl crate::execution::object::Sealed for crate::tensor::Tensor {
    #[cfg(feature = "serde")]
    fn initializer_with_axes(self, axes: &[Axis]) -> Result<Self> {
        if self.axes() == axes {
            Ok(self)
        } else {
            self.reindexed_view(axes.to_vec())
        }
    }
    fn observation_from(
        &self,
        observed: crate::preparation::value::NativeObservation,
    ) -> Result<TensorObservation> {
        Ok(<Self as crate::execution::object::NumericalObservation>::from_observation(observed))
    }
    fn capture(&self) -> crate::preparation::CapturedObject {
        crate::preparation::CapturedObject::new(self.definition.clone())
    }
    fn object_key(&self) -> usize {
        self.definition.key()
    }
    fn object_requirements(&self) -> crate::preparation::ObjectRequirements {
        crate::preparation::ObjectRequirements::of(&self.definition)
    }
}
impl crate::execution::object::NumericalObservation for crate::tensor::Tensor {
    fn from_observation(
        observed: crate::preparation::value::NativeObservation,
    ) -> <Self as crate::execution::MathematicalObject>::Observation {
        TensorObservation {
            metadata: observed.metadata,
            values: observed.values,
        }
    }
}
impl crate::execution::MathematicalObject for crate::tensor::Tensor {
    type Observation = TensorObservation;
}
impl ReadyTensorView<'_> {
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
impl ReadyTensorViewMut<'_> {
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

impl staged_compute::Observation<ResidentValue> for SelectedObservation<'_> {
    type Output = TensorObservation;
    fn observe(
        &self,
        context: &KernelContext<'_>,
        value: &ResidentValue,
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

impl TensorState {
    /// Shares immutable operands without imposing an acquisition order between owners.
    pub(crate) fn instance(&self) -> Result<RwLockReadGuard<'_, Instance<ResidentValue>>> {
        self.instance
            .read()
            .map_err(|_| Error::new(ErrorKind::Execution, "tensor access lock was poisoned"))
    }
    /// Serializes edits while exclusive public capabilities protect logical regions.
    pub(super) fn instance_mut(&self) -> Result<RwLockWriteGuard<'_, Instance<ResidentValue>>> {
        self.instance
            .write()
            .map_err(|_| Error::new(ErrorKind::Execution, "tensor access lock was poisoned"))
    }
    /// Overwrites all entries transactionally after dtype, shape and value checks.
    pub fn write_native_values<R: crate::scalar::Representation>(
        &mut self,
        values: &[R],
    ) -> Result<()> {
        self.instance_mut()?
            .edit_with(crate::preparation::WriteNative::full(values))
            .map_err(crate::preparation::execution_error)
    }
    /// Borrows the same admitted environment through a cheap shared context handle.
    pub fn execution_context(&self) -> Result<crate::execution::ExecutionContext> {
        Ok(self.instance()?.execution_context().clone())
    }
    /// Reuses compute's observation scope, returning an independent selected copy.
    fn observe_selection(&self, selection: &ResolvedSelection) -> Result<TensorObservation> {
        self.instance()?
            .observe_with(SelectedObservation(selection))
            .map_err(|error| Error::new(ErrorKind::Execution, error.to_string()))
    }
}

impl ReadyTensorViewMut<'_> {
    /// Writes only this injective region; any validation failure leaves it unchanged.
    pub fn write_native_values<R: crate::scalar::Representation>(
        &mut self,
        values: &[R],
    ) -> Result<()> {
        self.owner
            .instance_mut()?
            .edit_with(crate::preparation::WriteNative::selected(
                values,
                &self.selection,
            ))
            .map_err(crate::preparation::execution_error)
    }
}

impl<Destination> crate::WriteResultTo<Destination> for TensorState {
    type Writer = crate::ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        crate::ResultWriter {
            source: self,
            destination,
        }
    }
}
