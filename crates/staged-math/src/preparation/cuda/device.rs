//! Closed native device payload registry and coherent mathematical views.
use crate::preparation::{
    element::Element, layout::Layout, runtime::Payload, value::NativeSnapshot,
};
use crate::scalar::ComplexValue;
use staged_compute::{Buffer, KernelContext, Phase};
use std::{marker::PhantomData, sync::Arc};

/// Native layouts admitted for byte-exact device storage. No numeric conversion occurs.
pub(crate) trait DeviceElement: Element {
    /// Writes the already bound native value into an exactly sized byte span.
    fn encode(self, bytes: &mut [u8]);
    /// Decodes a trusted kernel result, rejecting invalid Boolean encodings.
    fn decode(bytes: &[u8]) -> staged_compute::Result<Self>;
    /// Copies a complete initialized native span without scalar decoding. The
    /// closed registry has no padding and every bit pattern is valid except for
    /// Boolean bytes, which are checked before any destination is modified.
    fn decode_native(bytes: &[u8]) -> staged_compute::Result<Vec<Self>> {
        let width = size_of::<Self>();
        if !bytes.len().is_multiple_of(width) {
            return Err(staged_compute::Error::new(
                Phase::Backend,
                "device payload byte count differs from its native representation",
            ));
        }
        if std::any::TypeId::of::<Self>() == std::any::TypeId::of::<bool>()
            && bytes.iter().any(|&byte| byte > 1)
        {
            return Err(staged_compute::Error::new(
                Phase::Backend,
                "device Boolean payload contains an invalid encoding",
            ));
        }
        let count = bytes.len() / width;
        let mut values = Vec::<Self>::new();
        values
            .try_reserve_exact(count)
            .map_err(|error| staged_compute::Error::caused_by(Phase::Observation, error))?;
        // SAFETY: all registered layouts are nonzero, padding-free, native and
        // trivially copyable. Boolean validity was checked above. The allocation
        // has native alignment and capacity; every byte is initialized before len.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                values.as_mut_ptr().cast::<u8>(),
                bytes.len(),
            );
            values.set_len(count);
        }
        Ok(values)
    }
    /// Borrows initialized native bytes; registered types have no padding.
    fn native_bytes(values: &[Self]) -> &[u8] {
        // SAFETY: this private closed registry admits only initialized primitive
        // scalars and repr(C) pairs of equal-width float components. All bytes
        // are initialized; the immutable borrow cannot outlive or mutate values.
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
    }
}
macro_rules! primitive {($($r:ty),*) => {$ (
    impl DeviceElement for $r {
        fn encode(self, bytes: &mut [u8]) { bytes.copy_from_slice(&self.to_ne_bytes()); }
        fn decode(bytes: &[u8]) -> staged_compute::Result<Self> {
            Ok(Self::from_ne_bytes(bytes.try_into().map_err(|_| staged_compute::Error::new(Phase::Backend, "device scalar byte width differs from its bound representation"))?))
        }
    }
)*};}
primitive!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
);
impl DeviceElement for bool {
    fn encode(self, bytes: &mut [u8]) {
        bytes[0] = u8::from(self);
    }
    fn decode(bytes: &[u8]) -> staged_compute::Result<Self> {
        match bytes {
            [0] => Ok(false),
            [1] => Ok(true),
            _ => Err(staged_compute::Error::new(
                Phase::Backend,
                "device Boolean payload contains an invalid encoding",
            )),
        }
    }
}
macro_rules! complex {($($r:ty),*) => {$ (
    impl DeviceElement for ComplexValue<$r> {
        fn encode(self, bytes: &mut [u8]) {
            let width=std::mem::size_of::<$r>(); self.re.encode(&mut bytes[..width]); self.im.encode(&mut bytes[width..]);
        }
        fn decode(bytes: &[u8]) -> staged_compute::Result<Self> {
            let width=std::mem::size_of::<$r>();
            if bytes.len()!=2*width { return Err(staged_compute::Error::new(Phase::Backend,"device complex byte width differs from its bound representation")); }
            Ok(Self::new(<$r as DeviceElement>::decode(&bytes[..width])?,<$r as DeviceElement>::decode(&bytes[width..])?))
        }
    }
)*};}
complex!(f32, f64);

/// Buffer aliases keep one charged allocation and a prepared logical mapping.
pub(super) struct DeviceValue<R: DeviceElement> {
    /// Coherent storage and its admitted allocation lifetime.
    pub(super) owner: Buffer,
    /// Logical addressing over the shared allocation.
    pub(super) layout: Arc<Layout>,
    /// Statically selected precision, with no per-entry type tag.
    pub(super) representation: PhantomData<R>,
}
impl<R: DeviceElement> Payload for DeviceValue<R> {
    fn alias(&self) -> Box<dyn Payload> {
        Box::new(Self {
            owner: self.owner.clone(),
            layout: Arc::clone(&self.layout),
            representation: PhantomData,
        })
    }
    fn len(&self) -> usize {
        self.layout.len()
    }
    #[cfg(feature = "tensor")]
    fn selected(
        &self,
        axes: &[crate::domain::Axis],
        selection: &crate::domain::ResolvedSelection,
    ) -> Box<dyn Payload> {
        Box::new(Self {
            owner: self.owner.clone(),
            layout: Arc::new(self.layout.selected(axes, selection)),
            representation: PhantomData,
        })
    }
    #[cfg(feature = "tensor")]
    fn permuted(&self, order: &[usize]) -> Box<dyn Payload> {
        Box::new(Self {
            owner: self.owner.clone(),
            layout: Arc::new(self.layout.permuted(order)),
            representation: PhantomData,
        })
    }
    fn write(
        &self,
        context: &KernelContext<'_>,
        values: &NativeSnapshot,
    ) -> staged_compute::Result<()> {
        self.write_layout(context, &self.layout, values)
    }
    #[cfg(feature = "tensor")]
    fn write_selection(
        &self,
        context: &KernelContext<'_>,
        axes: &[crate::domain::Axis],
        selection: &crate::domain::ResolvedSelection,
        values: &NativeSnapshot,
    ) -> staged_compute::Result<()> {
        self.write_layout(context, &self.layout.selected(axes, selection), values)
    }
    fn device_read(&self) -> Option<(&Buffer, &Layout)> {
        Some((&self.owner, &self.layout))
    }
    fn buffers(&self) -> Vec<Buffer> {
        vec![self.owner.clone()]
    }
    fn snapshot(&self, context: &KernelContext<'_>) -> staged_compute::Result<NativeSnapshot> {
        self.snapshot_layout(context, &self.layout)
    }
    #[cfg(feature = "tensor")]
    fn snapshot_selection(
        &self,
        context: &KernelContext<'_>,
        axes: &[crate::domain::Axis],
        selection: &crate::domain::ResolvedSelection,
    ) -> staged_compute::Result<NativeSnapshot> {
        self.snapshot_layout(context, &self.layout.selected(axes, selection))
    }
}
impl<R: DeviceElement> DeviceValue<R> {
    /// Publishes one coherent overwrite only after the complete edit is valid.
    fn write_layout(
        &self,
        context: &KernelContext<'_>,
        layout: &Layout,
        values: &NativeSnapshot,
    ) -> staged_compute::Result<()> {
        let source = values
            .native_values::<R>()
            .map_err(|error| staged_compute::Error::caused_by(Phase::Execution, error))?;
        if source.len() != layout.len() {
            return Err(staged_compute::Error::new(
                Phase::Execution,
                "write cardinality differs from destination",
            ));
        }
        if layout.len() == 0 {
            return Ok(());
        }
        let width = size_of::<R>();
        let start = (0..layout.len()).map(|i| layout.position(i)).min().unwrap();
        let end = (0..layout.len()).map(|i| layout.position(i)).max().unwrap() + 1;
        context.edit_range(&self.owner, start * width..end * width, |bytes| {
            for (entry, value) in source.iter().enumerate() {
                let offset = (layout.position(entry) - start) * width;
                value.encode(&mut bytes[offset..offset + width]);
            }
            Ok(())
        })
    }
    /// Reads the selected enclosing byte span and gathers independent values.
    fn snapshot_layout(
        &self,
        context: &KernelContext<'_>,
        layout: &Layout,
    ) -> staged_compute::Result<NativeSnapshot> {
        if let Some(range) = layout.contiguous_range() {
            let width = size_of::<R>();
            let bytes = context.read_range(&self.owner, range.start * width..range.end * width)?;
            return Ok(NativeSnapshot::new(R::decode_native(&bytes)?));
        }
        let mut values = Vec::new();
        values
            .try_reserve_exact(layout.len())
            .map_err(|error| staged_compute::Error::caused_by(Phase::Observation, error))?;
        if layout.len() != 0 {
            let start = (0..layout.len())
                .map(|entry| layout.position(entry))
                .min()
                .unwrap();
            let end = (0..layout.len())
                .map(|entry| layout.position(entry))
                .max()
                .unwrap()
                + 1;
            let width = size_of::<R>();
            let bytes = context.read_range(&self.owner, start * width..end * width)?;
            for entry in 0..layout.len() {
                let offset = (layout.position(entry) - start) * width;
                values.push(R::decode(&bytes[offset..offset + width])?);
            }
        }
        Ok(NativeSnapshot::new(values))
    }
    /// Checked contiguous byte region for a compiled operand.
    pub(super) fn range(&self) -> std::ops::Range<usize> {
        let range = self
            .layout
            .contiguous_range()
            .expect("CUDA arithmetic layout was qualified");
        range.start * size_of::<R>()..range.end * size_of::<R>()
    }
}

/// Obtains one typed device operand. Native owners cache the whole physical
/// allocation under their value read guard; committed CPU writes invalidate it.
pub(super) fn operand<R: DeviceElement>(
    context: &KernelContext<'_>,
    value: &crate::preparation::value::ResidentValue,
) -> staged_compute::Result<(Buffer, Arc<Layout>)> {
    if value.metadata.representation != std::any::type_name::<R>() {
        return Err(staged_compute::Error::new(
            Phase::Backend,
            "device operand representation differs from its prepared kernel",
        ));
    }
    if let Some((owner, layout)) = value.storage.payload.device_read() {
        return Ok((owner.clone(), Arc::new(layout.clone())));
    }
    if let Some((owner, layout)) = value.storage.payload.native_read()
        && let Some(owner)=owner.downcast_ref::<Arc<staged_compute::HostAllocation<crate::preparation::native_data::NativeData<R>>>>() {
            let data=context.host(owner)?;
            let values=data.values.read().unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut cache=data.device.get_or_init(|| std::sync::Mutex::new(None)).lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(buffer)=cache.as_ref()
                && !context.buffer_is_resident(buffer,staged_compute::ExecutionTarget::Gpu)? && data.host_is_current() {*cache=None;}
            let buffer=match &*cache { Some(buffer)=>buffer.clone(),None=> { let buffer=context.upload(R::native_bytes(&values))?; *cache=Some(buffer.clone());buffer } };
            return Ok((buffer,Arc::new(layout.clone())));
        }
    Err(staged_compute::Error::new(
        Phase::Backend,
        "device primitive requires a supported dense native payload",
    ))
}
/// Constructs an independent dense device owner after checked launch completion.
pub(crate) fn output<R: DeviceElement>(
    owner: Buffer,
    axes: &[crate::domain::Axis],
) -> crate::preparation::runtime::ResidentStorage {
    crate::preparation::runtime::ResidentStorage::from_payload(DeviceValue::<R> {
        owner,
        layout: Arc::new(Layout::dense(axes)),
        representation: PhantomData,
    })
}

/// Ordinary elementwise addressing over a cached native or device owner.
pub(crate) fn input<R: DeviceElement>(
    context: &KernelContext<'_>,
    value: &crate::preparation::value::ResidentValue,
) -> staged_compute::Result<(Buffer, Vec<u32>)> {
    let (owner, layout) = operand::<R>(context, value)?;
    Ok((
        owner,
        layout.device_mapping().ok_or_else(|| {
            staged_compute::Error::new(
                Phase::Backend,
                "device view address exceeds the supported native index range",
            )
        })?,
    ))
}
/// Compact frame addressing for contractions, reductions and broadcasts.
pub(super) fn argument<R: DeviceElement>(
    context: &KernelContext<'_>,
    value: &crate::preparation::value::ResidentValue,
    arguments: &[usize],
    lengths: &[usize],
) -> staged_compute::Result<(Buffer, Vec<u32>)> {
    let (owner, layout) = operand::<R>(context, value)?;
    Ok((
        owner,
        layout.device_arguments(arguments, lengths).ok_or_else(|| {
            staged_compute::Error::new(
                Phase::Backend,
                "device argument mapping exceeds the supported native index range",
            )
        })?,
    ))
}

/// Closed field registry for kernels which preserve real component precision.
pub(crate) trait DeviceField: DeviceElement {
    type Component: DeviceElement
        + cubecl::prelude::Float
        + cubecl::prelude::CubeElement
        + cubecl::prelude::CubePrimitive<WithScalar<bool> = bool>;
    const COMPLEX: bool;
}
macro_rules! fields {($($r:ty),*)=>{$(
    impl DeviceField for $r {type Component=$r;const COMPLEX:bool=false;}
    impl DeviceField for ComplexValue<$r> {type Component=$r;const COMPLEX:bool=true;}
)*};}
fields!(f32, f64);

/// Restores one concrete native host mirror after a checked device write. The
/// closed registry dispatch occurs once; Boolean encodings are validated before
/// changing the mirror, and numerical values are never cast.
#[expect(
    clippy::ptr_arg,
    reason = "Any requires a sized concrete owner for once-per-object type dispatch."
)]
pub(in crate::preparation) fn synchronize_host<R: 'static>(
    context: &KernelContext<'_>,
    buffer: &Buffer,
    values: &mut Vec<R>,
) -> staged_compute::Result<()> {
    let bytes = context.read(buffer)?;
    let values = values as &mut dyn std::any::Any;
    macro_rules! native {($($r:ty),*)=>{$(if let Some(values)=values.downcast_mut::<Vec<$r>>() {
        if bytes.len()!=values.len()*size_of::<$r>() {return Err(staged_compute::Error::new(Phase::Backend,"native device mirror byte count changed"));}
        if std::any::TypeId::of::<$r>()==std::any::TypeId::of::<bool>() && bytes.iter().any(|&b|b>1) {return Err(staged_compute::Error::new(Phase::Backend,"device Boolean mirror contains an invalid encoding"));}
        // SAFETY: this closed registered native vector has no padding; its
        // exact byte length and Boolean validity were checked before mutation.
        unsafe {std::ptr::copy_nonoverlapping(bytes.as_ptr(),values.as_mut_ptr().cast::<u8>(),bytes.len());}
        return Ok(());
    })*};}
    native!(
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
        Phase::Backend,
        "unregistered native mirror representation",
    ))
}

/// Borrows the exact registered native buffer from a private complete device owner.
/// Numerical providers cannot reinterpret another representation through this API.
#[cfg(any(feature = "algorithms", feature = "structures"))]
pub(crate) fn native_buffer<R: DeviceElement>(
    storage: &crate::preparation::runtime::ResidentStorage,
) -> staged_compute::Result<Buffer> {
    let any: &dyn std::any::Any = storage.payload.as_ref();
    let value = any.downcast_ref::<DeviceValue<R>>().ok_or_else(|| {
        staged_compute::Error::new(
            Phase::Backend,
            "numerical provider requires its exact native device representation",
        )
    })?;
    if value.layout.contiguous_range() != Some(0..value.owner.byte_len() / size_of::<R>()) {
        return Err(staged_compute::Error::new(
            Phase::Backend,
            "numerical provider requires a complete compact device owner",
        ));
    }
    Ok(value.owner.clone())
}

/// Owner-aware traffic, upload and host restoration estimates. Native selections
/// upload their physical owner once; dirty host mirrors restore that same owner.
pub(super) fn transfer_cost(
    context: &KernelContext<'_>,
    value: &crate::preparation::value::ResidentValue,
    logical: usize,
) -> staged_compute::Result<(usize, usize, usize)> {
    if let Some((buffer, _)) = value.storage.payload.device_read() {
        return Ok((
            logical,
            if context.buffer_is_resident(buffer, staged_compute::ExecutionTarget::Gpu)? {
                0
            } else {
                buffer.byte_len()
            },
            if context.buffer_is_resident(buffer, staged_compute::ExecutionTarget::Cpu)? {
                0
            } else {
                buffer.byte_len()
            },
        ));
    }
    if let Some((owner, _)) = value.storage.payload.native_read() {
        fn cost<R: DeviceElement>(
            context: &KernelContext<'_>,
            owner: &dyn std::any::Any,
        ) -> staged_compute::Result<Option<(usize, usize)>> {
            let Some(owner) =
                owner.downcast_ref::<Arc<
                    staged_compute::HostAllocation<crate::preparation::native_data::NativeData<R>>,
                >>()
            else {
                return Ok(None);
            };
            let data = context.host(owner)?;
            if let Some(cache) = data.device.get()
                && let Some(buffer) = cache
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .as_ref()
                && context.buffer_is_resident(buffer, staged_compute::ExecutionTarget::Gpu)?
            {
                return Ok(Some((
                    0,
                    if data.host_is_current() {
                        0
                    } else {
                        buffer.byte_len()
                    },
                )));
            }
            let values = data.values.read().map_err(|_| {
                staged_compute::Error::new(Phase::Execution, "native device input lock is poisoned")
            })?;
            Ok(Some((values.len() * size_of::<R>(), 0)))
        }
        macro_rules! native {($($r:ty),*)=>{$(if value.metadata.representation==std::any::type_name::<$r>() {if let Some((upload,download))=cost::<$r>(context,owner)? {return Ok((logical,upload,download));}})*};}
        native!(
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
    }
    #[cfg(feature = "sparse")]
    if let Some(cost) = super::sparse::transfer_cost(context, value)? {
        return Ok(cost);
    }
    Ok((logical, logical, 0))
}

#[cfg(test)]
mod tests {
    use super::DeviceElement;
    #[test]
    fn bulk_native_decoding_preserves_bits_and_rejects_invalid_boolean_bytes() {
        let values = [-0.0f32, f32::from_bits(1), f32::MAX];
        let result = f32::decode_native(f32::native_bytes(&values)).unwrap();
        assert!(
            result
                .iter()
                .zip(values)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        let values = [u128::MAX, 1u128 << 127, 0];
        assert_eq!(
            u128::decode_native(u128::native_bytes(&values)).unwrap(),
            values
        );
        assert_eq!(bool::decode_native(&[0, 1]).unwrap(), [false, true]);
        assert!(bool::decode_native(&[0, 2, 1]).is_err());
        assert!(f64::decode_native(&[0; 7]).is_err());
    }
}
