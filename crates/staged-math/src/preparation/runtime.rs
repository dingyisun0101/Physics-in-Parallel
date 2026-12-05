use super::diagnostic::at_entry;
use super::native_data::NativeData;
use super::value::{NativeSnapshot, ObjectMetadata, ResidentValue};
use super::{
    compiled::{CompiledKind, Program},
    element::Element,
    instruction::Instruction,
    layout::Layout,
};
#[cfg(feature = "tensor")]
use crate::domain::{Axis, ResolvedSelection};
use crate::scalar::ComplexValue;
use staged_compute::{HostAllocation, KernelContext, Phase};
#[cfg(any(feature = "sparse", feature = "tensor"))]
use std::sync::RwLock;
use std::sync::{Arc, RwLockReadGuard};

/// One launch's owned native array and its regular logical view.
pub(super) struct NativeValue<R: Element> {
    /// Allocation/admission shared only by explicit views within this launch.
    pub(super) owner: Arc<HostAllocation<NativeData<R>>>,
    /// Root or view addressing selected before numerical loops.
    pub(super) layout: Arc<Layout>,
    /// Initialization-local range shared only with transient owner reuse;
    /// a view may conservatively inherit its owner's range.
    pub(super) bounds: Option<R::Bounds>,
}

/// Native CPU storage remains specialized by representation outside element loops.
pub(crate) struct ResidentStorage {
    /// A single dispatch at observation; typed numerical kernels have no vtable.
    pub(super) payload: Box<dyn Payload>,
}

impl ResidentStorage {
    /// Recognizes an unchanged compact support before a copy can visit implicit zeros.
    #[cfg(all(feature = "tensor", feature = "cpu"))]
    pub(super) fn copy_canonical<R: crate::scalar::Representation>(
        &self,
        context: &KernelContext<'_>,
        axes: &[crate::domain::Axis],
        storage: crate::object::Storage,
    ) -> Option<staged_compute::Result<Self>> {
        if !storage.is_packed() {
            return None;
        }
        let payload: &dyn std::any::Any = self.payload.as_ref();
        payload
            .downcast_ref::<super::packed::PackedValue<R>>()?
            .copy_canonical(context, axes, storage)
    }
    /// Internal shared handle, confined to a single exclusively owned retained state.
    pub(super) fn alias(&self) -> Self {
        Self {
            payload: self.payload.alias(),
        }
    }

    /// Erases a typed numerical owner after its own kernel has completed validation.
    pub(crate) fn native<R: Element>(
        context: &KernelContext<'_>,
        axes: &[crate::domain::Axis],
        fill: impl FnOnce(&mut Vec<R>) -> staged_compute::Result<()>,
    ) -> staged_compute::Result<Self> {
        Self::native_with_layout(context, Arc::new(Layout::dense(axes)), fill)
    }
    /// Reuses only a canonical source's immutable geometry. Numerical storage,
    /// admission, authority and lifetime remain independent for every result.
    pub(crate) fn native_with_matching_layout<R: Element>(
        context: &KernelContext<'_>,
        axes: &[crate::domain::Axis],
        source: &Self,
        fill: impl FnOnce(&mut Vec<R>) -> staged_compute::Result<()>,
    ) -> staged_compute::Result<Self> {
        let layout = Self::matching_dense_layout::<R>(axes, source);
        Self::native_with_layout(context, layout, fill)
    }
    /// Sharing addresses is independent of the producer's numerical algorithm;
    /// the complete canonical proof excludes prefixes and selected aliases.
    fn matching_dense_layout<R: Element>(
        axes: &[crate::domain::Axis],
        source: &Self,
    ) -> Arc<Layout> {
        let payload: &dyn std::any::Any = source.payload.as_ref();
        payload
            .downcast_ref::<NativeValue<R>>()
            .filter(|source| source.layout.is_canonical_dense(axes))
            .map(|source| Arc::clone(&source.layout))
            .unwrap_or_else(|| Arc::new(Layout::dense(axes)))
    }
    /// Publishes a fresh admitted owner with an already proved immutable mapping.
    fn native_with_layout<R: Element>(
        context: &KernelContext<'_>,
        layout: Arc<Layout>,
        fill: impl FnOnce(&mut Vec<R>) -> staged_compute::Result<()>,
    ) -> staged_compute::Result<Self> {
        let owner = allocate(context, layout.len(), fill)?;
        Ok(Self {
            payload: Box::new(NativeValue::<R> {
                owner,
                layout,
                bounds: None,
            }),
        })
    }
    /// Adopts one already validated backend-produced vector under prior admission.
    /// Unlike `native`, the producer owns allocation and initializes every entry.
    #[cfg(all(feature = "algorithms", feature = "cpu"))]
    pub(crate) fn native_owned<R: Element>(
        context: &KernelContext<'_>,
        axes: &[crate::domain::Axis],
        produce: impl FnOnce() -> staged_compute::Result<Vec<R>>,
    ) -> staged_compute::Result<Self> {
        let layout = Arc::new(Layout::dense(axes));
        Self::native_owned_with_layout(context, layout, produce)
    }
    /// Adopts independent validated values while sharing only matching immutable
    /// geometry. The producer is called after admission; no source values alias.
    #[cfg(all(feature = "algorithms", feature = "cpu"))]
    pub(crate) fn native_owned_with_matching_layout<R: Element>(
        context: &KernelContext<'_>,
        axes: &[crate::domain::Axis],
        source: &Self,
        produce: impl FnOnce() -> staged_compute::Result<Vec<R>>,
    ) -> staged_compute::Result<Self> {
        Self::native_owned_with_layout(
            context,
            Self::matching_dense_layout::<R>(axes, source),
            produce,
        )
    }
    /// Both owned-vector entry points preserve cardinality and prior admission.
    #[cfg(all(feature = "algorithms", feature = "cpu"))]
    fn native_owned_with_layout<R: Element>(
        context: &KernelContext<'_>,
        layout: Arc<Layout>,
        produce: impl FnOnce() -> staged_compute::Result<Vec<R>>,
    ) -> staged_compute::Result<Self> {
        let length = layout.len();
        let bytes = length
            .checked_mul(std::mem::size_of::<R>())
            .ok_or_else(|| {
                staged_compute::Error::new(Phase::Resource, "dense payload byte count overflow")
            })?;
        let owner = Arc::new(context.allocate_host(bytes, || {
            let values = produce()?;
            if values.len() != length {
                return Err(staged_compute::Error::new(
                    Phase::Execution,
                    "native producer returned the wrong logical cardinality",
                ));
            }
            Ok(NativeData::new(values))
        })?);
        Ok(Self {
            payload: Box::new(NativeValue::<R> {
                owner,
                layout,
                bounds: None,
            }),
        })
    }
    /// Adopts a custom typed fill through one closed-registry dispatch, without copying values.
    /// The caller publishes only values validated under the finite scalar contract.
    pub(crate) fn generated<R: crate::scalar::Representation>(
        context: &KernelContext<'_>,
        axes: &[crate::domain::Axis],
        fill: impl FnOnce(&mut Vec<R>) -> staged_compute::Result<()>,
    ) -> staged_compute::Result<Self> {
        let layout = Arc::new(Layout::dense(axes));
        let owner = allocate(context, layout.len(), fill)?;
        let erased: Box<dyn std::any::Any> = Box::new(owner);
        macro_rules! dispatch { ($($kind:ty),*) => {$(if std::any::TypeId::of::<R>() == std::any::TypeId::of::<$kind>() {
            let owner = *erased.downcast::<Arc<HostAllocation<NativeData<$kind>>>>().map_err(|_| staged_compute::Error::new(Phase::Execution,"native fill registry mismatch"))?;
            return Ok(Self { payload: Box::new(NativeValue::<$kind> { owner,layout,bounds: None }) });
        })*}; }
        dispatch!(
            i8,
            i16,
            i32,
            i64,
            i128,
            isize,
            u8,
            u16,
            u32,
            u64,
            u128,
            usize,
            f32,
            f64,
            ComplexValue<f32>,
            ComplexValue<f64>,
            bool
        );
        Err(staged_compute::Error::new(
            Phase::Execution,
            "unregistered native fill representation",
        ))
    }
    /// Obtains a typed CPU borrow or coherent temporary readback outside loops.
    pub(crate) fn read<R: crate::scalar::Representation>(
        &self,
        context: &KernelContext<'_>,
    ) -> staged_compute::Result<ReadValues<'_, R>> {
        if let Some((owner, layout)) = self.payload.native_read()
            && let Some(owner) = owner.downcast_ref::<Arc<HostAllocation<NativeData<R>>>>()
        {
            return Ok(ReadValues {
                data: ReadData::Borrowed(read_values(context, owner)?),
                layout: Some(layout),
                linear_base: layout.contiguous_range().map(|range| range.start),
                #[cfg(all(feature = "tensor", feature = "cpu"))]
                native_facts: Some(&context.host(owner)?.facts),
            });
        }
        #[cfg(feature = "sparse")]
        if let Some((owner, layout)) = self.payload.sparse_read()
            && let Some(owner) =
                owner.downcast_ref::<Arc<HostAllocation<RwLock<super::sparse::SparseData<R>>>>>()
        {
            return Ok(ReadValues {
                data: ReadData::Sparse(context.host(owner)?.read().map_err(|_| {
                    staged_compute::Error::new(Phase::Execution, "sparse storage lock was poisoned")
                })?),
                layout: Some(layout),
                linear_base: layout.contiguous_range().map(|range| range.start),
                #[cfg(all(feature = "tensor", feature = "cpu"))]
                native_facts: None,
            });
        }
        #[cfg(feature = "tensor")]
        if let Some((owner, layout)) = self.payload.packed_read()
            && let Some(owner) =
                owner.downcast_ref::<Arc<HostAllocation<RwLock<super::packed::PackedData<R>>>>>()
        {
            return Ok(ReadValues {
                data: ReadData::Packed(context.host(owner)?.read().map_err(|_| {
                    staged_compute::Error::new(
                        Phase::Execution,
                        "compact storage lock was poisoned",
                    )
                })?),
                layout: Some(layout),
                linear_base: layout.contiguous_range().map(|range| range.start),
                #[cfg(all(feature = "tensor", feature = "cpu"))]
                native_facts: None,
            });
        }
        #[cfg(feature = "cpu")]
        let reservation = context.allocate_host(
            self.payload
                .len()
                .checked_mul(std::mem::size_of::<R>())
                .ok_or_else(|| {
                    staged_compute::Error::new(
                        Phase::Resource,
                        "CPU readback workspace size overflow",
                    )
                })?,
            || Ok(()),
        )?;
        let values = self
            .snapshot(context)?
            .into_values::<R>()
            .map_err(numerical_error)?;
        Ok(ReadValues {
            data: ReadData::Owned {
                values,
                #[cfg(feature = "cpu")]
                _reservation: reservation,
            },
            layout: None,
            linear_base: Some(0),
            #[cfg(all(feature = "tensor", feature = "cpu"))]
            native_facts: None,
        })
    }
    /// Makes a metadata-only alias of an already validated selection.
    #[cfg(feature = "tensor")]
    pub(crate) fn selected(&self, axes: &[Axis], selection: &ResolvedSelection) -> Self {
        Self {
            payload: self.payload.selected(axes, selection),
        }
    }
    /// Makes a metadata-only axis permutation over the same coherent allocation.
    #[cfg(feature = "tensor")]
    pub(super) fn permuted(&self, order: &[usize]) -> Self {
        Self {
            payload: self.payload.permuted(order),
        }
    }
    /// Commits already validated values without changing the allocation's binding.
    #[cfg(feature = "cpu")]
    pub(crate) fn write(
        &self,
        context: &KernelContext<'_>,
        values: &NativeSnapshot,
    ) -> staged_compute::Result<()> {
        self.payload.write(context, values)
    }
    /// Commits a checked selected write through the same alias owner.
    #[cfg(all(feature = "tensor", feature = "cpu"))]
    pub(crate) fn write_selection(
        &self,
        context: &KernelContext<'_>,
        axes: &[Axis],
        selection: &ResolvedSelection,
        values: &NativeSnapshot,
    ) -> staged_compute::Result<()> {
        self.payload
            .write_selection(context, axes, selection, values)
    }
    /// Copies a completed independent result into an existing fixed binding.
    /// All lifetime checks precede the first write; CPU inputs remain borrowed.
    #[cfg(feature = "cpu")]
    pub(crate) fn copy_into(
        &self,
        context: &KernelContext<'_>,
        destination: &Self,
        metadata: &ObjectMetadata,
    ) -> staged_compute::Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(result) = super::cuda::copy_into(context, self, destination, metadata) {
            return result;
        }
        fn typed<R: Element>(
            source: &ResidentStorage,
            context: &KernelContext<'_>,
            destination: &ResidentStorage,
            metadata: &ObjectMetadata,
        ) -> staged_compute::Result<()> {
            let values = source.read::<R>(context)?;
            for value in values.iter() {
                value.validate().map_err(numerical_error)?;
                if let Some(bounds) = metadata.integer_bounds
                    && !value.satisfies(&bounds)
                {
                    return Err(numerical_error(crate::Error::new(
                        crate::ErrorKind::Domain,
                        "result violates destination lifetime bounds",
                    )));
                }
            }
            let any: &dyn std::any::Any = destination.payload.as_ref();
            if let Some(target) = any.downcast_ref::<NativeValue<R>>() {
                if target.layout.len() != values.len() {
                    return Err(numerical_error(crate::Error::new(
                        crate::ErrorKind::Indices,
                        "result cardinality differs from destination",
                    )));
                }
                let target_data = context.host(&target.owner)?;
                #[cfg(feature = "cuda")]
                target_data.synchronize(context)?;
                let mut output = target_data.values.write().map_err(|_| {
                    staged_compute::Error::new(
                        Phase::Execution,
                        "destination allocation lock was poisoned",
                    )
                })?;
                target_data.invalidate();
                if let (Some(range), Some(source)) =
                    (target.layout.contiguous_range(), values.contiguous())
                {
                    output[range].copy_from_slice(source);
                } else {
                    for (position, value) in target.layout.positions().zip(values.iter()) {
                        output[position] = value;
                    }
                }
                return Ok(());
            }
            #[cfg(feature = "sparse")]
            if let Some(target) = any.downcast_ref::<super::sparse::SparseValue<R>>() {
                return target.copy_values(context, &values);
            }
            #[cfg(feature = "tensor")]
            if let Some(target) = any.downcast_ref::<super::packed::PackedValue<R>>() {
                return target.copy_values(context, &values);
            }
            drop(values);
            let _workspace = context.allocate_host(
                source
                    .payload
                    .len()
                    .checked_mul(std::mem::size_of::<R>())
                    .ok_or_else(|| {
                        staged_compute::Error::new(
                            Phase::Resource,
                            "writeback workspace size overflow",
                        )
                    })?,
                || Ok(()),
            )?;
            let snapshot = source.snapshot(context)?;
            destination.write(context, &snapshot)
        }
        macro_rules! select{($($r:ty),*)=>{$(if metadata.representation==std::any::type_name::<$r>(){return typed::<$r>(self,context,destination,metadata);})*};}
        select!(
            i8,
            i16,
            i32,
            i64,
            i128,
            isize,
            u8,
            u16,
            u32,
            u64,
            u128,
            usize,
            f32,
            f64,
            ComplexValue<f32>,
            ComplexValue<f64>,
            bool
        );
        Err(numerical_error(crate::Error::new(
            crate::ErrorKind::Representation,
            "unregistered destination representation",
        )))
    }
    /// Erases one typed backend owner, retaining no per-entry dynamic dispatch.
    #[cfg(any(feature = "cuda", all(feature = "tensor", feature = "cpu")))]
    pub(super) fn from_payload(payload: impl Payload + 'static) -> Self {
        Self {
            payload: Box::new(payload),
        }
    }
    pub(crate) fn buffers(&self) -> Vec<staged_compute::Buffer> {
        self.payload.buffers()
    }
    /// Copies logical values at the explicit host observation boundary.
    pub(crate) fn snapshot(
        &self,
        context: &KernelContext<'_>,
    ) -> staged_compute::Result<NativeSnapshot> {
        self.payload.snapshot(context)
    }
    /// Observes a logical subregion without copying the rest of its owner.
    #[cfg(feature = "tensor")]
    pub(crate) fn snapshot_selection(
        &self,
        context: &KernelContext<'_>,
        axes: &[Axis],
        selection: &ResolvedSelection,
    ) -> staged_compute::Result<NativeSnapshot> {
        self.payload.snapshot_selection(context, axes, selection)
    }
}

/// Erases only the container owner, never an individual numerical value.
pub(super) trait Payload: std::any::Any + Send + Sync {
    /// Borrow a managed device allocation without observing or transferring values.
    #[cfg(feature = "cuda")]
    fn device_read(&self) -> Option<(&staged_compute::Buffer, &Layout)> {
        None
    }

    /// Optional typed native access at the object boundary; GPU data remains managed.
    fn native_read(&self) -> Option<(&dyn std::any::Any, &Layout)> {
        None
    }
    /// Optional typed sparse borrow; absence never triggers a dense readback.
    #[cfg(feature = "sparse")]
    fn sparse_read(&self) -> Option<(&dyn std::any::Any, &Layout)> {
        None
    }
    /// Optional typed compact borrow; kernels see implicit zeros without dense expansion.
    #[cfg(feature = "tensor")]
    fn packed_read(&self) -> Option<(&dyn std::any::Any, &Layout)> {
        None
    }
    /// Preserves allocation identity without exposing a second public mutable owner.
    fn alias(&self) -> Box<dyn Payload>;
    /// Logical cardinality for transient readback admission, independent of owner size.
    #[cfg(feature = "cpu")]
    fn len(&self) -> usize;
    /// Clones a selected alias while preserving its authoritative allocation.
    #[cfg(feature = "tensor")]
    fn selected(&self, axes: &[Axis], selection: &ResolvedSelection) -> Box<dyn Payload>;
    /// Clones a permuted alias while preserving numerical representation.
    #[cfg(feature = "tensor")]
    fn permuted(&self, order: &[usize]) -> Box<dyn Payload>;
    /// Writes a complete logical region after numerical validation.
    #[cfg(feature = "cpu")]
    fn write(
        &self,
        context: &KernelContext<'_>,
        values: &NativeSnapshot,
    ) -> staged_compute::Result<()>;
    /// Writes a regular selected region, preserving all unselected entries.
    #[cfg(all(feature = "tensor", feature = "cpu"))]
    fn write_selection(
        &self,
        context: &KernelContext<'_>,
        axes: &[Axis],
        selection: &ResolvedSelection,
        values: &NativeSnapshot,
    ) -> staged_compute::Result<()>;
    /// Resident backend allocations; native CPU storage has no opaque buffers.
    fn buffers(&self) -> Vec<staged_compute::Buffer> {
        Vec::new()
    }
    /// Copies selected native values at the explicit observation boundary.
    fn snapshot(&self, context: &KernelContext<'_>) -> staged_compute::Result<NativeSnapshot>;
    /// Applies an already checked metadata mapping before making an independent copy.
    #[cfg(feature = "tensor")]
    fn snapshot_selection(
        &self,
        context: &KernelContext<'_>,
        axes: &[Axis],
        selection: &ResolvedSelection,
    ) -> staged_compute::Result<NativeSnapshot>;
}

impl<R: Element> Payload for NativeValue<R>
where
    R::Bounds: Send + Sync,
{
    fn native_read(&self) -> Option<(&dyn std::any::Any, &Layout)> {
        Some((&self.owner, &self.layout))
    }
    fn alias(&self) -> Box<dyn Payload> {
        Box::new(Self {
            owner: Arc::clone(&self.owner),
            layout: Arc::clone(&self.layout),
            bounds: None,
        })
    }
    #[cfg(feature = "cpu")]
    fn len(&self) -> usize {
        self.layout.len()
    }
    #[cfg(feature = "tensor")]
    fn selected(&self, axes: &[Axis], selection: &ResolvedSelection) -> Box<dyn Payload> {
        Box::new(Self {
            owner: Arc::clone(&self.owner),
            layout: Arc::new(self.layout.selected(axes, selection)),
            bounds: None,
        })
    }
    #[cfg(feature = "tensor")]
    fn permuted(&self, order: &[usize]) -> Box<dyn Payload> {
        Box::new(Self {
            owner: Arc::clone(&self.owner),
            layout: Arc::new(self.layout.permuted(order)),
            bounds: None,
        })
    }
    #[cfg(feature = "cpu")]
    fn write(
        &self,
        context: &KernelContext<'_>,
        values: &NativeSnapshot,
    ) -> staged_compute::Result<()> {
        self.write_layout(context, &self.layout, values)
    }
    #[cfg(all(feature = "tensor", feature = "cpu"))]
    fn write_selection(
        &self,
        context: &KernelContext<'_>,
        axes: &[Axis],
        selection: &ResolvedSelection,
        values: &NativeSnapshot,
    ) -> staged_compute::Result<()> {
        self.write_layout(context, &self.layout.selected(axes, selection), values)
    }
    fn snapshot(&self, context: &KernelContext<'_>) -> staged_compute::Result<NativeSnapshot> {
        self.snapshot_layout(context, &self.layout)
    }
    #[cfg(feature = "tensor")]
    fn snapshot_selection(
        &self,
        context: &KernelContext<'_>,
        axes: &[Axis],
        selection: &ResolvedSelection,
    ) -> staged_compute::Result<NativeSnapshot> {
        self.snapshot_layout(context, &self.layout.selected(axes, selection))
    }
}

impl<R: Element> NativeValue<R> {
    /// Checks the complete destination before acquiring its exclusive data guard.
    #[cfg(feature = "cpu")]
    fn write_layout(
        &self,
        context: &KernelContext<'_>,
        layout: &Layout,
        values: &NativeSnapshot,
    ) -> staged_compute::Result<()> {
        let source = values.native_values::<R>().map_err(numerical_error)?;
        if source.len() != layout.len() {
            return Err(numerical_error(crate::Error::new(
                crate::ErrorKind::Indices,
                "write cardinality differs from destination",
            )));
        }
        let native = context.host(&self.owner)?;
        #[cfg(feature = "cuda")]
        native.synchronize(context)?;
        let mut destination = native.values.write().map_err(|_| {
            staged_compute::Error::new(
                Phase::Execution,
                "native storage lock was poisoned by a failed write",
            )
        })?;
        native.invalidate();
        if let Some(range) = layout.contiguous_range() {
            destination[range].copy_from_slice(source);
        } else {
            for (position, value) in layout.positions().zip(source) {
                destination[position] = *value;
            }
        }
        Ok(())
    }
    /// Copies the requested logical mapping; no alias escapes observation.
    fn snapshot_layout(
        &self,
        context: &KernelContext<'_>,
        layout: &Layout,
    ) -> staged_compute::Result<NativeSnapshot> {
        let values = read_values(context, &self.owner)?;
        let mut snapshot = empty_buffer(layout.len(), Phase::Observation)?;
        if let Some(range) = layout.contiguous_range() {
            snapshot.extend_from_slice(&values[range]);
        } else {
            snapshot.extend(layout.positions().map(|position| values[position]));
        }
        Ok(NativeSnapshot::new(snapshot))
    }
}

/// Binds a typed controller once, without initializing numerical state.
pub(super) fn input(
    instructions: &[Instruction],
    metadata: ObjectMetadata,
    context: &staged_compute::ExecutionContext,
) -> crate::Result<staged_compute::Input<ResidentValue>> {
    #[cfg(feature = "cuda")]
    if let Some(input) = super::cuda::input(instructions, metadata.clone(), context)? {
        return Ok(input);
    }
    #[cfg(not(feature = "cuda"))]
    let _ = context;
    // The sealed representation registry is resolved once during preparation.
    macro_rules! dispatch {
        ($($representation:ty),* $(,)?) => {
            $(if metadata.representation == std::any::type_name::<$representation>() {
                return prepared_input::<$representation>(instructions, metadata);
            })*
        };
    }
    dispatch!(
        i8,
        i16,
        i32,
        i64,
        i128,
        isize,
        u8,
        u16,
        u32,
        u64,
        u128,
        usize,
        f32,
        f64,
        ComplexValue<f32>,
        ComplexValue<f64>,
        bool
    );
    Err(crate::Error::new(
        crate::ErrorKind::Unsupported,
        "unsupported bound dense representation",
    ))
}

/// Keeps static R in the compiled controller shared by independent launches.
fn prepared_input<R: Element>(
    instructions: &[Instruction],
    metadata: ObjectMetadata,
) -> crate::Result<staged_compute::Input<ResidentValue>> {
    let program = Program::<R>::compile(instructions)?;
    Ok(staged_compute::Input::deferred(
        metadata.clone(),
        move |context| {
            Ok(ResidentValue {
                metadata: metadata.clone(),
                storage: evaluate(context, &program)?,
            })
        },
    ))
}

/// Reserves owned payload before filling, with no numerical allocation in prepare.
fn allocate<R>(
    context: &KernelContext<'_>,
    length: usize,
    fill: impl FnOnce(&mut Vec<R>) -> staged_compute::Result<()>,
) -> staged_compute::Result<Arc<HostAllocation<NativeData<R>>>> {
    let bytes = length
        .checked_mul(std::mem::size_of::<R>())
        .ok_or_else(|| {
            staged_compute::Error::new(Phase::Resource, "dense payload byte count overflow")
        })?;
    #[cfg(feature = "cpu")]
    {
        Ok(Arc::new(context.allocate_host(bytes, || {
            let mut values = empty_buffer(length, Phase::Resource)?;
            fill(&mut values)?;
            if values.len() != length {
                return Err(staged_compute::Error::new(
                    Phase::Execution,
                    "native kernel produced a payload with the wrong logical cardinality",
                ));
            }
            Ok(NativeData::new(values))
        })?))
    }
    #[cfg(not(feature = "cpu"))]
    {
        let _ = (context, bytes, fill);
        Err(staged_compute::Error::new(
            Phase::Backend,
            "native dense initialization requires the cpu feature",
        ))
    }
}

/// Uses the native zero allocator only for an exact canonical-zero constant;
/// all other constants retain their own represented bits and ordinary fallible fill.
fn allocate_constant<R: Element>(
    context: &KernelContext<'_>,
    length: usize,
    value: R,
) -> staged_compute::Result<Arc<HostAllocation<NativeData<R>>>> {
    #[cfg(all(feature = "cpu", feature = "tensor"))]
    if value.is_storage_default() {
        let bytes = length
            .checked_mul(std::mem::size_of::<R>())
            .ok_or_else(|| {
                staged_compute::Error::new(Phase::Resource, "constant payload size overflow")
            })?;
        return Ok(Arc::new(context.allocate_host(bytes, || {
            Ok(NativeData::new(super::zeroed::values::<R>(length)?))
        })?));
    }
    allocate(context, length, |values| {
        values.resize(length, value);
        Ok(())
    })
}

/// Evaluates compiled instructions; each arithmetic loop has one concrete R.
fn evaluate_values<R: Element>(
    context: &KernelContext<'_>,
    program: &Program<R>,
) -> staged_compute::Result<Vec<Option<NativeValue<R>>>>
where
    R::Bounds: Send + Sync,
{
    let mut values: Vec<Option<NativeValue<R>>> = Vec::with_capacity(program.instructions.len());
    for (index, instruction) in program.instructions.iter().enumerate() {
        let layout = Arc::clone(&instruction.layout);
        let length = layout.len();
        #[cfg(feature = "cpu")]
        let reused = super::reuse::addition(context, program, index, &mut values)?;
        #[cfg(not(feature = "cpu"))]
        let reused: Option<NativeValue<R>> = None;
        let value = if let Some(reused) = reused {
            reused
        } else {
            match &instruction.kind {
                CompiledKind::Constant { token, value } => {
                    let constant = value
                        .get_or_init(|| R::parse_literal(token))
                        .clone()
                        .map_err(|error| {
                            numerical_error(at_entry::<R>(
                                error,
                                instruction.object,
                                "constant initialization",
                                0,
                                &[],
                            ))
                        })?;
                    NativeValue {
                        owner: allocate_constant(context, length, constant)?,
                        layout,
                        bounds: Some(R::singleton(constant)),
                    }
                }
                CompiledKind::Native {
                    values: source,
                    facts,
                } => {
                    let mut bounds = None;
                    let owner = allocate(context, length, |output| {
                        let source = source.get().map_err(numerical_error)?;
                        // The source is immutable and R/policy are fixed for this plan.
                        // Cache facts, never a mutable resident allocation or resource lease.
                        bounds = facts
                            .get_or_init(|| {
                                let mut bounds: Option<R::Bounds> = None;
                                for (entry, value) in source.iter().enumerate() {
                                    value.validate().map_err(|error| {
                                        at_entry::<R>(
                                            error,
                                            instruction.object,
                                            "native initialization",
                                            entry,
                                            &instruction.axes,
                                        )
                                    })?;
                                    match &mut bounds {
                                        Some(bounds) => R::include(bounds, *value),
                                        None => bounds = Some(R::singleton(*value)),
                                    }
                                }
                                Ok(bounds)
                            })
                            .clone()
                            .map_err(numerical_error)?;
                        output.extend_from_slice(source);
                        Ok(())
                    })?;
                    NativeValue {
                        owner,
                        layout,
                        bounds,
                    }
                }
                CompiledKind::Addition(left, right) => {
                    let left = values[*left]
                        .as_ref()
                        .expect("compiled operand is still live");
                    let right = values[*right]
                        .as_ref()
                        .expect("compiled operand is still live");
                    let left_values = read_values(context, &left.owner)?;
                    let right_values = read_values(context, &right.owner)?;
                    let contiguous = left
                        .layout
                        .contiguous_range()
                        .zip(right.layout.contiguous_range());
                    let bounds = left
                        .bounds
                        .zip(right.bounds)
                        .and_then(|(left, right)| R::addition_bounds(left, right));
                    let owner = allocate(context, length, |output| {
                        if let Some((left, right)) = contiguous {
                            if bounds.is_some() {
                                output.extend(
                                    left_values[left]
                                        .iter()
                                        .zip(&right_values[right])
                                        .map(|(left, right)| left.native_addition(*right)),
                                );
                                return Ok(());
                            }
                            for (entry, (left, right)) in left_values[left]
                                .iter()
                                .zip(&right_values[right])
                                .enumerate()
                            {
                                output.push(left.checked_addition(*right).map_err(|error| {
                                    numerical_error(at_entry::<R>(
                                        error,
                                        instruction.object,
                                        "tensor/scalar addition",
                                        entry,
                                        &instruction.axes,
                                    ))
                                })?);
                            }
                            return Ok(());
                        }
                        for (entry, (left_position, right_position)) in left
                            .layout
                            .positions()
                            .zip(right.layout.positions())
                            .enumerate()
                        {
                            let left = left_values[left_position];
                            let right = right_values[right_position];
                            output.push(if bounds.is_some() {
                                left.native_addition(right)
                            } else {
                                left.checked_addition(right).map_err(|error| {
                                    numerical_error(at_entry::<R>(
                                        error,
                                        instruction.object,
                                        "tensor/scalar addition",
                                        entry,
                                        &instruction.axes,
                                    ))
                                })?
                            });
                        }
                        Ok(())
                    })?;
                    NativeValue {
                        owner,
                        layout,
                        bounds,
                    }
                }
                #[cfg(feature = "tensor")]
                CompiledKind::View(source) => {
                    let source_value = values[*source]
                        .as_ref()
                        .expect("compiled view source is still live");
                    NativeValue {
                        owner: Arc::clone(&source_value.owner),
                        layout,
                        bounds: source_value.bounds,
                    }
                }
                CompiledKind::Broadcast(source) => {
                    let source = values[*source]
                        .as_ref()
                        .expect("compiled scalar source is live");
                    let source_values = read_values(context, &source.owner)?;
                    let constant = source_values[source.layout.position(0)];
                    NativeValue {
                        owner: allocate(context, length, |output| {
                            output.resize(length, constant);
                            Ok(())
                        })?,
                        layout,
                        bounds: source.bounds,
                    }
                }
                #[cfg(feature = "tensor")]
                CompiledKind::Sum(source) => {
                    let source_axes = &program.instructions[*source].axes;
                    let source = values[*source]
                        .as_ref()
                        .expect("compiled reduction source is live");
                    let entries = read_values(context, &source.owner)?;
                    let zero = R::parse_literal("0").map_err(numerical_error)?;
                    let mut sum = zero;
                    let integer_proof = source.bounds.and_then(|bounds| {
                        R::integer_summation_bounds(bounds, source.layout.len(), zero)
                    });
                    let entry_error = |error, entry| {
                        numerical_error(at_entry::<R>(
                            error,
                            instruction.object,
                            "summation partial sum",
                            entry,
                            source_axes,
                        ))
                    };
                    if R::SUM_CHECK_AT_END || integer_proof.is_some() {
                        if let Some(range) = source.layout.contiguous_range() {
                            for value in &entries[range] {
                                sum = sum.native_addition(*value);
                            }
                        } else {
                            for position in source.layout.positions() {
                                sum = sum.native_addition(entries[position]);
                            }
                        }
                        if sum.validate().is_err() {
                            // Nonfinite addition-only partials cannot become finite again.
                            // Replay only a failed fold to locate its first unsafe entry.
                            let mut partial = zero;
                            for (entry, position) in source.layout.positions().enumerate() {
                                partial = partial
                                    .checked_addition(entries[position])
                                    .map_err(|error| entry_error(error, entry))?;
                            }
                            return Err(numerical_error(crate::Error::new(
                                crate::ErrorKind::Overflow,
                                "summation result is nonfinite",
                            )));
                        }
                    } else if let Some(range) = source.layout.contiguous_range() {
                        for (entry, value) in entries[range].iter().enumerate() {
                            sum = sum
                                .checked_addition(*value)
                                .map_err(|error| entry_error(error, entry))?;
                        }
                    } else {
                        for (entry, position) in source.layout.positions().enumerate() {
                            sum = sum
                                .checked_addition(entries[position])
                                .map_err(|error| entry_error(error, entry))?;
                        }
                    }
                    NativeValue {
                        owner: allocate(context, 1, |output| {
                            output.push(sum);
                            Ok(())
                        })?,
                        layout,
                        bounds: Some(R::singleton(sum)),
                    }
                }
            }
        };
        if let Some(requirement) = instruction.integer_bounds
            && !value
                .bounds
                .is_some_and(|facts| R::within_integer_bounds(facts, &requirement))
        {
            // Inconclusive enclosing intervals require checking actual entries.
            // Initialization facts never authorize unchecked future writes.
            let entries = read_values(context, &value.owner)?;
            if let Some(entry) = (0..value.layout.len())
                .find(|entry| !entries[value.layout.position(*entry)].satisfies(&requirement))
            {
                return Err(numerical_error(at_entry::<R>(
                    crate::Error::new(
                        crate::ErrorKind::Domain,
                        format!(
                            "value {:?} violates lifetime bounds {requirement:?}",
                            entries[value.layout.position(entry)]
                        ),
                    ),
                    instruction.object,
                    "integer requirement",
                    entry,
                    &instruction.axes,
                )));
            }
        }
        for source in &program.release_after[index] {
            values[*source] = None;
        }
        #[cfg(all(feature = "tensor", feature = "cpu"))]
        if matches!(
            instruction.kind,
            CompiledKind::Constant { .. } | CompiledKind::Native { .. }
        ) && value.bounds.is_some_and(R::normal_square_facts)
        {
            context.host(&value.owner)?.facts.seed_square_range();
        }
        #[cfg(all(feature = "tensor", feature = "cpu"))]
        if matches!(
            instruction.kind,
            CompiledKind::Constant { .. } | CompiledKind::Native { .. }
        ) && value.layout.is_canonical_dense(&instruction.axes)
            && value.bounds.is_some_and(R::finite_square_facts)
        {
            context.host(&value.owner)?.facts.seed_finite_square_range();
        }
        values.push(Some(value));
    }
    Ok(values)
}

/// The standalone owner keeps its existing allocation-free output selection.
pub(super) fn evaluate<R: Element>(
    context: &KernelContext<'_>,
    program: &Program<R>,
) -> staged_compute::Result<ResidentStorage> {
    let mut values = evaluate_values(context, program)?;
    let root = values.pop().flatten().ok_or_else(|| {
        staged_compute::Error::new(Phase::Preparation, "empty mathematical program")
    })?;
    Ok(ResidentStorage {
        payload: Box::new(root),
    })
}

/// Native source lowering preserves explicitly selected compact or sparse storage.
pub(super) fn evaluate_source<R: Element>(
    context: &KernelContext<'_>,
    program: &Program<R>,
    storage: crate::object::Storage,
) -> staged_compute::Result<ResidentStorage> {
    if storage != crate::object::Storage::Dense {
        let instruction = &program.instructions[0];
        #[cfg(all(feature = "cpu", feature = "tensor"))]
        if storage.is_packed()
            && let CompiledKind::Constant { token, value } = &instruction.kind
        {
            let constant = value
                .get_or_init(|| R::parse_literal(token))
                .clone()
                .map_err(numerical_error)?;
            if constant.is_storage_default() {
                return super::packed::produce_zeroed::<R>(context, storage, &instruction.axes);
            }
        }
        return produce_native!(R, context, storage, &instruction.axes, |output| {
            match &instruction.kind {
                CompiledKind::Constant { token, value } => {
                    let value = value
                        .get_or_init(|| R::parse_literal(token))
                        .clone()
                        .map_err(numerical_error)?;
                    output.resize_checked(instruction.layout.len(), value)?;
                }
                CompiledKind::Native { values, .. } => {
                    for (entry, value) in values
                        .get()
                        .map_err(numerical_error)?
                        .iter()
                        .copied()
                        .enumerate()
                    {
                        value.validate().map_err(|error| {
                            numerical_error(at_entry::<R>(
                                error,
                                instruction.object,
                                "native initialization",
                                entry,
                                &instruction.axes,
                            ))
                        })?;
                        output.push_checked(value)?;
                    }
                }
                _ => {
                    return Err(staged_compute::Error::new(
                        Phase::Preparation,
                        "compressed source kernel received an operation",
                    ));
                }
            }
            Ok(())
        });
    }
    let _ = storage;
    evaluate(context, program)
}

/// Preserves numerical cause text while compute reports the failed lifecycle phase.
pub(super) fn numerical_error(error: crate::Error) -> staged_compute::Error {
    staged_compute::Error::caused_by(Phase::Initialization, error)
}

/// Uses Rust's fallible allocation API so address/capacity and allocator failures
/// become errors before initialization or observation publishes a result.
fn empty_buffer<R>(length: usize, phase: Phase) -> staged_compute::Result<Vec<R>> {
    let mut values = Vec::new();
    values.try_reserve_exact(length).map_err(|error| {
        staged_compute::Error::caused_by(phase, error).in_operation(format!(
            "allocate {length} {} entries",
            std::any::type_name::<R>()
        ))
    })?;
    Ok(values)
}

/// Erases only one already compiled component controller, not numerical entries.
pub(super) type ComponentLoader =
    Box<dyn Fn(&KernelContext<'_>) -> staged_compute::Result<Vec<ResidentValue>> + Send + Sync>;

/// Resolves the representation once, reusing the same typed kernels as standalone owners.
pub(super) fn component(
    component: &super::graph::BoundComponent,
    context: &staged_compute::ExecutionContext,
) -> crate::Result<(ComponentLoader, staged_compute::PlacementReport)> {
    #[cfg(feature = "cuda")]
    if let Some(component) = super::cuda::component(component, context)? {
        return Ok(component);
    }
    let placement = context.placement_for(staged_compute::ExecutionProfile::Cpu);
    macro_rules! dispatch {
        ($($representation:ty),* $(,)?) => {$(if component.representation == std::any::type_name::<$representation>() {
            return Ok((compiled_component::<$representation>(component)?, placement));
        })*};
    }
    dispatch!(
        i8,
        i16,
        i32,
        i64,
        i128,
        isize,
        u8,
        u16,
        u32,
        u64,
        u128,
        usize,
        f32,
        f64,
        ComplexValue<f32>,
        ComplexValue<f64>,
        bool
    );
    Err(crate::Error::new(
        crate::ErrorKind::Unsupported,
        "unsupported bound component representation",
    ))
}
fn compiled_component<R: Element>(
    component: &super::graph::BoundComponent,
) -> crate::Result<ComponentLoader> {
    let program = Program::<R>::compile_roots(&component.instructions, &component.roots)?;
    let metadata = component.metadata.clone();
    Ok(Box::new(move |context| {
        let mut values = evaluate_values(context, &program)?;
        metadata
            .iter()
            .zip(&program.roots)
            .map(|(metadata, root)| {
                let root = values[*root].take().ok_or_else(|| {
                    staged_compute::Error::new(
                        Phase::Initialization,
                        "requested mathematical output was not retained",
                    )
                })?;
                Ok(ResidentValue {
                    metadata: metadata.clone(),
                    storage: ResidentStorage {
                        payload: Box::new(root),
                    },
                })
            })
            .collect()
    }))
}

/// Locks one admitted native allocation outside numerical loops.
pub(super) fn read_values<'a, R: 'static>(
    context: &KernelContext<'_>,
    owner: &'a HostAllocation<NativeData<R>>,
) -> staged_compute::Result<RwLockReadGuard<'a, Vec<R>>> {
    let native = context.host(owner)?;
    #[cfg(feature = "cuda")]
    native.synchronize(context)?;
    native.values.read().map_err(|_| {
        staged_compute::Error::new(
            Phase::Execution,
            "native storage lock was poisoned by a failed write",
        )
    })
}

/// A CPU kernel sees concrete slices and a prepared address mapping.
pub(crate) struct ReadValues<'a, R: crate::scalar::Representation> {
    data: ReadData<'a, R>,
    layout: Option<&'a Layout>,
    /// A once-proved direct logical mapping; aliases with gaps/reversal retain
    /// the prepared coordinate map. The numeric representation is unchanged.
    linear_base: Option<usize>,
    /// Facts share the native owner, and are inspected only while its read guard is held.
    #[cfg(all(feature = "tensor", feature = "cpu"))]
    native_facts: Option<&'a super::native_data::NumericalFacts>,
}
enum ReadData<'a, R> {
    #[cfg(feature = "tensor")]
    Packed(RwLockReadGuard<'a, super::packed::PackedData<R>>),
    #[cfg(feature = "sparse")]
    Sparse(RwLockReadGuard<'a, super::sparse::SparseData<R>>),
    Borrowed(RwLockReadGuard<'a, Vec<R>>),
    Owned {
        values: Vec<R>,
        #[cfg(feature = "cpu")]
        _reservation: HostAllocation<()>,
    },
}
impl<R: crate::scalar::Representation> ReadValues<'_, R> {
    /// Identifies an implicit original-owner zero through any regular alias mapping.
    #[cfg(all(feature = "tensor", feature = "cpu"))]
    pub(super) fn packed_background(&self, entry: usize) -> Option<bool> {
        let ReadData::Packed(data) = &self.data else {
            return None;
        };
        let position = self
            .layout
            .expect("compact reads retain owner mappings")
            .position(entry);
        Some(
            data.support().address(position).is_none()
                && data.support().reflected_position(position).is_none(),
        )
    }
    /// Selects alias-aware structural treatment once, outside ordinary dense loops.
    #[cfg(all(feature = "tensor", feature = "cpu"))]
    pub(super) fn is_packed(&self) -> bool {
        matches!(self.data, ReadData::Packed(_))
    }
    /// Exposes only a complete identity-order compact borrow to invariant validators.
    /// Selected/permuted subsets retain their ordinary logical traversal.
    #[cfg(all(feature = "tensor", feature = "cpu"))]
    pub(crate) fn canonical_full(&self) -> Option<(crate::object::PackedLayout, &[R])> {
        let ReadData::Packed(data) = &self.data else {
            return None;
        };
        if self.layout?.contiguous_range() != Some(0..data.support().logical_len()) {
            return None;
        }
        if data.support().storage().is_reflected() {
            return None;
        }
        Some((data.support(), data.canonical_values()))
    }
    /// Borrows sorted sparse entries only for a complete identity-order owner.
    /// Views continue using their checked logical traversal.
    #[cfg(feature = "sparse")]
    pub(crate) fn sparse_full(&self) -> Option<&[(usize, R)]> {
        let ReadData::Sparse(data) = &self.data else {
            return None;
        };
        if !self.layout?.is_complete_owner() {
            return None;
        }
        Some(&data.entries)
    }
    /// Sequential logical traversal retains the prepared address cursor.
    pub(crate) fn iter(&self) -> impl ExactSizeIterator<Item = R> + '_ {
        let positions = self
            .layout
            .map(Layout::positions)
            .unwrap_or_else(|| super::layout::PositionIterator::linear(0, self.len()));
        // Canonical sparse owners are already sorted. A monotone cursor makes
        // sequential logical traversal O(length + stored entries), rather than
        // performing a binary search for every implicit or explicit value.
        #[cfg(feature = "sparse")]
        let mut sparse = self.sparse_full().map(|entries| entries.iter().peekable());
        positions.map(move |position| {
            #[cfg(feature = "sparse")]
            if let Some(entries) = sparse.as_mut() {
                if entries.peek().is_some_and(|(index, _)| *index == position) {
                    return entries.next().expect("peeked sparse entry").1;
                }
                return R::storage_default();
            }
            self.physical(position)
        })
    }
    /// Logical cardinality is independent of stored sparse entries.
    pub(crate) fn len(&self) -> usize {
        if let Some(layout) = self.layout {
            return layout.len();
        }
        match &self.data {
            #[cfg(feature = "tensor")]
            ReadData::Packed(_) => unreachable!("compact reads always have a layout"),
            ReadData::Borrowed(values) => values.len(),
            ReadData::Owned { values, .. } => values.len(),
            #[cfg(feature = "sparse")]
            ReadData::Sparse(_) => unreachable!("sparse reads always have a layout"),
        }
    }
    #[inline]
    fn physical(&self, position: usize) -> R {
        match &self.data {
            #[cfg(feature = "tensor")]
            ReadData::Packed(data) => data.get(position),
            ReadData::Borrowed(values) => values[position],
            ReadData::Owned { values, .. } => values[position],
            #[cfg(feature = "sparse")]
            ReadData::Sparse(values) => values
                .entries
                .binary_search_by_key(&position, |(index, _)| *index)
                .map_or_else(|_| R::storage_default(), |entry| values.entries[entry].1),
        }
    }
    /// Reads one logical ordinal without a cast or an intermediate array.
    #[inline]
    pub(crate) fn get(&self, ordinal: usize) -> R {
        let position = self.linear_base.map_or_else(
            || {
                self.layout
                    .map_or(ordinal, |layout| layout.position(ordinal))
            },
            |base| base + ordinal,
        );
        self.physical(position)
    }
    /// Initialization proved every complete-owner square finite. A selected
    /// read is a subset, so it retains the proof while its data guard is held.
    #[cfg(all(feature = "tensor", feature = "cpu"))]
    pub(super) fn squares_are_known_finite(&self) -> bool {
        self.native_facts
            .is_some_and(|facts| facts.squares_are_known_finite())
    }
    /// Qualification belongs to the entire owner, so a qualified owner safely
    /// covers all its views. An unqualified owner keeps per-view repair available.
    #[cfg(all(feature = "tensor", feature = "cpu"))]
    pub(super) fn normal_squares_qualified(&self, qualify: impl Fn(R) -> bool) -> bool {
        let values = match &self.data {
            ReadData::Borrowed(values) => values.as_slice(),
            ReadData::Owned { values, .. } => values.as_slice(),
            _ => return false,
        };
        if let Some(facts) = self.native_facts {
            facts.normal_squares(values, qualify)
        } else {
            values
                .iter()
                .fold(true, |valid, value| valid & qualify(*value))
        }
    }
    /// Scalar diagnostic caching is valid only for complete identity-order owners.
    #[cfg(all(feature = "tensor", feature = "cpu", feature = "algorithms"))]
    fn full_owner_facts(&self) -> Option<&super::native_data::NumericalFacts> {
        match &self.data {
            ReadData::Borrowed(values) => self.native_facts.filter(|_| {
                self.layout
                    .is_none_or(|layout| layout.contiguous_range() == Some(0..values.len()))
            }),
            #[cfg(feature = "sparse")]
            ReadData::Sparse(data) => self
                .layout
                .filter(|layout| layout.is_complete_owner())
                .map(|_| data.numerical_facts()),
            ReadData::Packed(data) => self
                .layout
                .filter(|layout| layout.contiguous_range() == Some(0..data.support().logical_len()))
                .map(|_| data.numerical_facts()),
            _ => None,
        }
    }
    /// Structural facts are eligible only while the complete owner is read-locked.
    #[cfg(all(feature = "algorithms", feature = "cpu"))]
    pub(crate) fn matrix_structure_bits(&self) -> Option<u8> {
        #[cfg(feature = "cpu")]
        {
            self.full_owner_facts()?.structure()
        }
        #[cfg(not(feature = "cpu"))]
        {
            None
        }
    }
    /// Keeps classification with its unchanged complete owner; subset views cannot seed it.
    #[cfg(all(feature = "algorithms", feature = "cpu"))]
    pub(crate) fn remember_matrix_structure(&self, bits: u8, lower: usize, upper: usize) {
        #[cfg(feature = "cpu")]
        if let Some(facts) = self.full_owner_facts() {
            facts.remember_structure(bits, lower, upper);
        }
        #[cfg(not(feature = "cpu"))]
        let _ = bits;
    }
    /// Complete-owner index bounds, synchronized with the structural proof.
    #[cfg(all(feature = "algorithms", feature = "cpu"))]
    pub(crate) fn matrix_bandwidth(&self) -> Option<(usize, usize)> {
        self.full_owner_facts()?.bandwidth()
    }
    /// Qualification includes exact zero signs; false keeps ordinary native packing.
    #[cfg(feature = "algorithms")]
    pub(crate) fn exact_matrix_symmetry(&self) -> Option<bool> {
        #[cfg(feature = "cpu")]
        {
            self.full_owner_facts()?.exact_symmetry()
        }
        #[cfg(not(feature = "cpu"))]
        {
            None
        }
    }
    /// Stores exact symmetry only under the same complete-owner read guard.
    #[cfg(feature = "algorithms")]
    pub(crate) fn remember_exact_matrix_symmetry(&self, value: bool) {
        #[cfg(feature = "cpu")]
        if let Some(facts) = self.full_owner_facts() {
            facts.remember_exact_symmetry(value);
        }
        #[cfg(not(feature = "cpu"))]
        let _ = value;
    }
    /// Mathematical Hermiticity is separate from the exact native packing proof.
    #[cfg(feature = "algorithms")]
    pub(crate) fn matrix_hermiticity(&self) -> Option<bool> {
        #[cfg(feature = "cpu")]
        {
            self.full_owner_facts()?.hermitian()
        }
        #[cfg(not(feature = "cpu"))]
        {
            None
        }
    }
    /// A complete-owner read guard protects qualification and publication together.
    #[cfg(feature = "algorithms")]
    pub(crate) fn remember_matrix_hermiticity(&self, value: bool) {
        #[cfg(feature = "cpu")]
        if let Some(facts) = self.full_owner_facts() {
            facts.remember_hermitian(value);
        }
        #[cfg(not(feature = "cpu"))]
        let _ = value;
    }
    /// The real component type is selected by the caller, never inferred from bits.
    #[cfg(feature = "algorithms")]
    pub(crate) fn frobenius_norm_bits(&self) -> Option<u64> {
        #[cfg(feature = "cpu")]
        {
            self.full_owner_facts()?.norm_bits()
        }
        #[cfg(not(feature = "cpu"))]
        {
            None
        }
    }
    /// Called before releasing the source read guard, so no stale result can be cached.
    #[cfg(feature = "algorithms")]
    pub(crate) fn remember_frobenius_norm(&self, bits: u64) {
        #[cfg(feature = "cpu")]
        if let Some(facts) = self.full_owner_facts() {
            facts.remember_norm(bits);
        }
        #[cfg(not(feature = "cpu"))]
        let _ = bits;
    }
    /// Dense kernels obtain their original native slice outside the entry loop.
    pub(crate) fn contiguous(&self) -> Option<&[R]> {
        let values = match &self.data {
            #[cfg(feature = "tensor")]
            ReadData::Packed(_) => return None,
            ReadData::Borrowed(values) => values.as_slice(),
            ReadData::Owned { values, .. } => values.as_slice(),
            #[cfg(feature = "sparse")]
            ReadData::Sparse(_) => return None,
        };
        match self.layout {
            Some(layout) => layout.contiguous_range().map(|range| &values[range]),
            None => Some(values),
        }
    }
    /// Copies regular dense aliases in native slice blocks, preserving logical
    /// order and exact bits without per-entry storage dispatch or division.
    #[cfg(feature = "cpu")]
    pub(super) fn append_dense_blocks(&self, output: &mut Vec<R>) -> bool {
        let values = match &self.data {
            ReadData::Borrowed(values) => values.as_slice(),
            ReadData::Owned { values, .. } => values.as_slice(),
            #[cfg(feature = "sparse")]
            ReadData::Sparse(_) => return false,
            #[cfg(feature = "tensor")]
            ReadData::Packed(_) => return false,
        };
        if let Some(layout) = self.layout {
            layout.append_blocks(values, output);
        } else {
            output.extend_from_slice(values);
        }
        true
    }
}
