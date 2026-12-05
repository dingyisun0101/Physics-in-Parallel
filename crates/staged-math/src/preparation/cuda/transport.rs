//! Bit-preserving layout copies for numerical providers, with no dtype conversion.
use super::{
    addressing::{argument, position},
    device::{self, DeviceElement},
};
use crate::preparation::value::ResidentValue;
use cubecl::prelude::*;
use staged_compute::{Buffer, BufferAccess, KernelContext, Phase};
/// Copies bytes from each addressed native element into a new contiguous owner.
#[cfg(feature = "tensor")]
#[cube(launch)]
fn gather(source: &[u8], mapping: &[u32], output: &mut [u8], #[comptime] width: usize) {
    if ABSOLUTE_POS < output.len() {
        let element = ABSOLUTE_POS / comptime!(width);
        let component = ABSOLUTE_POS % comptime!(width);
        output[ABSOLUTE_POS] = source[position(mapping, element) * comptime!(width) + component];
    }
}
/// Contiguous operands are borrowed at their byte offset; strided operands are
/// packed on the GPU once for a numerical provider. No host values are read.
#[cfg(feature = "tensor")]
pub(crate) fn contiguous<R: DeviceElement>(
    context: &KernelContext<'_>,
    value: &ResidentValue,
) -> staged_compute::Result<(Buffer, usize)> {
    let (owner, layout) = device::operand::<R>(context, value)?;
    if let Some(range) = layout.contiguous_range() {
        return Ok((owner, range.start * size_of::<R>()));
    }
    if owner.byte_len() > u32::MAX as usize {
        return Err(staged_compute::Error::new(
            Phase::Backend,
            "strided byte copy exceeds CUDA's supported address range",
        ));
    }
    let mapping = layout.device_mapping().ok_or_else(|| {
        staged_compute::Error::new(
            Phase::Backend,
            "strided copy descriptor exceeds CUDA's supported address range",
        )
    })?;
    let mapping = context.upload(u32::as_bytes(&mapping))?;
    let output = context.allocate(layout.len() * size_of::<R>())?;
    if output.byte_len() != 0 {
        // SAFETY: checked layout positions address the unchanged native owner;
        // each byte is copied exactly once, with no arithmetic on its value.
        unsafe {
            context.launch_access(
                &[
                    BufferAccess::read(&owner, 0..owner.byte_len()),
                    BufferAccess::read(&mapping, 0..mapping.byte_len()),
                    BufferAccess::overwrite(&output, 0..output.byte_len()),
                ],
                |client, handles| {
                    gather::launch(
                        client,
                        CubeCount::Static(output.byte_len().div_ceil(256) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        BufferArg::from_raw_parts(handles[0].clone(), owner.byte_len()),
                        BufferArg::from_raw_parts(handles[1].clone(), mapping.byte_len() / 4),
                        BufferArg::from_raw_parts(handles[2].clone(), output.byte_len()),
                        size_of::<R>(),
                    );
                    Ok(())
                },
            )?;
        }
    }
    Ok((output, 0))
}
/// An opaque layout copy is valid for every registered native representation.
pub(super) fn copy<R: DeviceElement>(
    context: &KernelContext<'_>,
    value: &ResidentValue,
    axes: &[crate::domain::Axis],
) -> staged_compute::Result<crate::preparation::runtime::ResidentStorage> {
    frame_copy::<R>(
        context,
        value,
        axes,
        &(0..axes.len()).collect::<Vec<_>>(),
        false,
    )
}
/// Bytewise frame copy includes explicit broadcast and transpose addressing.
#[allow(
    clippy::collapsible_if,
    reason = "Conjugation is a compile-time kernel choice."
)]
#[cube(launch)]
fn mapped(
    source: &[u8],
    mapping: &[u32],
    output: &mut [u8],
    #[comptime] width: usize,
    #[comptime] rank: usize,
    #[comptime] conjugate: bool,
) {
    if ABSOLUTE_POS < output.len() {
        let element = ABSOLUTE_POS / comptime!(width);
        let component = ABSOLUTE_POS % comptime!(width);
        let position = argument(mapping, element, 0, rank);
        let mut value = source[position * comptime!(width) + component];
        if comptime!(conjugate) {
            if component + 1 == comptime!(width) {
                value ^= 128_u8;
            }
        }
        output[ABSOLUTE_POS] = value;
    }
}
/// Copies exact native bits; conjugation flips only a complex imaginary sign bit.
pub(crate) fn frame_copy<R: DeviceElement>(
    context: &KernelContext<'_>,
    value: &ResidentValue,
    axes: &[crate::domain::Axis],
    arguments: &[usize],
    conjugate: bool,
) -> staged_compute::Result<crate::preparation::runtime::ResidentStorage> {
    let lengths: Vec<_> = axes.iter().map(|a| a.len()).collect();
    let (owner, mapping) = device::argument::<R>(context, value, arguments, &lengths)?;
    let bytes = lengths
        .iter()
        .product::<usize>()
        .checked_mul(size_of::<R>())
        .ok_or_else(|| {
            staged_compute::Error::new(Phase::Resource, "native layout copy size overflows")
        })?;
    if bytes > u32::MAX as usize || owner.byte_len() > u32::MAX as usize {
        return Err(staged_compute::Error::new(
            Phase::Backend,
            "native layout copy exceeds CUDA's supported byte address range",
        ));
    }
    let output = context.allocate(bytes)?;
    if bytes != 0 {
        let mapping = context.upload(u32::as_bytes(&mapping))?;
        // SAFETY: arguments match validated mathematical axes. Each lane copies
        // one initialized native byte, and all buffer regions are declared.
        unsafe {
            context.launch_access(
                &[
                    BufferAccess::read(&owner, 0..owner.byte_len()),
                    BufferAccess::read(&mapping, 0..mapping.byte_len()),
                    BufferAccess::overwrite(&output, 0..bytes),
                ],
                |client, handles| {
                    mapped::launch(
                        client,
                        CubeCount::Static(bytes.div_ceil(256) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        BufferArg::from_raw_parts(handles[0].clone(), owner.byte_len()),
                        BufferArg::from_raw_parts(handles[1].clone(), mapping.byte_len() / 4),
                        BufferArg::from_raw_parts(handles[2].clone(), bytes),
                        size_of::<R>(),
                        axes.len(),
                        conjugate,
                    );
                    Ok(())
                },
            )?;
        }
    }
    Ok(device::output::<R>(output, axes))
}

/// Registers layout copies without requiring arithmetic support for a dtype.
pub(in crate::preparation) fn lower_copy(
    output: &crate::preparation::value::ObjectMetadata,
    inputs: &[crate::preparation::value::ObjectMetadata],
    arguments: Option<&[usize]>,
    conjugate: bool,
) -> crate::Result<Option<super::PreparedCudaPrimitive>> {
    if output.storage != crate::object::Storage::Dense
        || inputs.iter().any(|m| {
            m.storage != crate::object::Storage::Dense || m.representation != output.representation
        })
    {
        return Ok(None);
    }
    let axes = output.axes.clone();
    let arguments = arguments.map(<[usize]>::to_vec);
    let complex = output.representation
        == std::any::type_name::<crate::scalar::ComplexValue<f32>>()
        || output.representation == std::any::type_name::<crate::scalar::ComplexValue<f64>>();
    macro_rules! select {($($r:ty),*)=>{$(if output.representation==std::any::type_name::<$r>() {
        let execute:crate::object::PreparedPrimitive=Box::new(move|context,inputs| if let Some(arguments)=&arguments {frame_copy::<$r>(context,inputs[0],&axes,arguments,conjugate && complex)} else {copy::<$r>(context,inputs[0],&axes)});
        return Ok(Some(execute.into()));
    })*};}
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
        crate::scalar::ComplexValue<f32>,
        crate::scalar::ComplexValue<f64>,
        bool
    );
    Ok(None)
}
/// Commits a private compact byte copy into an injective destination layout.
#[cube(launch)]
fn scatter(source: &[u8], mapping: &[u32], destination: &mut [u8], #[comptime] width: usize) {
    if ABSOLUTE_POS < source.len() {
        let entry = ABSOLUTE_POS / comptime!(width);
        let byte = ABSOLUTE_POS % comptime!(width);
        destination[position(mapping, entry) * comptime!(width) + byte] = source[ABSOLUTE_POS];
    }
}
fn scatter_into<R: DeviceElement>(
    context: &KernelContext<'_>,
    source: &Buffer,
    destination: &Buffer,
    layout: &crate::preparation::layout::Layout,
    modified: Option<&crate::preparation::native_data::NativeData<R>>,
) -> staged_compute::Result<()> {
    if source.byte_len() == 0 {
        return Ok(());
    }
    if source.byte_len() != layout.len() * size_of::<R>()
        || destination.byte_len() > u32::MAX as usize
    {
        return Err(staged_compute::Error::new(
            Phase::Execution,
            "device write cardinality or address range differs from the destination",
        ));
    }
    let mapping = layout.device_mapping().ok_or_else(|| {
        staged_compute::Error::new(
            Phase::Backend,
            "device write layout exceeds the supported address range",
        )
    })?;
    let mapping = context.upload(u32::as_bytes(&mapping))?;
    // SAFETY: source is a private complete snapshot of the result, so overlapping
    // views cannot race. Destination addressing is injective and prevalidated;
    // modify preserves all bytes between selected entries and outside the view.
    unsafe {
        context.launch_access(
            &[
                BufferAccess::read(source, 0..source.byte_len()),
                BufferAccess::read(&mapping, 0..mapping.byte_len()),
                BufferAccess::modify(destination, 0..destination.byte_len()),
            ],
            |client, handles| {
                if let Some(data) = modified {
                    data.device_modified();
                }
                scatter::launch(
                    client,
                    CubeCount::Static(source.byte_len().div_ceil(256) as u32, 1, 1),
                    CubeDim::new_1d(256),
                    BufferArg::from_raw_parts(handles[0].clone(), source.byte_len()),
                    BufferArg::from_raw_parts(handles[1].clone(), mapping.byte_len() / 4),
                    BufferArg::from_raw_parts(handles[2].clone(), destination.byte_len()),
                    size_of::<R>(),
                );
                Ok(())
            },
        )?;
    }
    Ok(())
}
/// GPU results can update an existing mathematical owner without a numerical
/// readback. Fields and Booleans have no additional destination range condition;
/// constrained integers retain the existing checked lifetime-validation path.
pub(in crate::preparation) fn copy_into(
    context: &KernelContext<'_>,
    source: &crate::preparation::runtime::ResidentStorage,
    destination: &crate::preparation::runtime::ResidentStorage,
    metadata: &crate::preparation::value::ObjectMetadata,
) -> Option<staged_compute::Result<()>> {
    if metadata.storage != crate::object::Storage::Dense
        || metadata.integer_bounds.is_some()
        || context.gpu_capabilities().is_none()
        || (source.payload.device_read().is_none() && destination.payload.device_read().is_none())
    {
        return None;
    }
    if source.payload.len() != destination.payload.len() {
        return Some(Err(staged_compute::Error::new(
            Phase::Execution,
            "device write cardinality differs from destination",
        )));
    }
    fn typed<R: DeviceElement>(
        context: &KernelContext<'_>,
        source: &crate::preparation::runtime::ResidentStorage,
        destination: &crate::preparation::runtime::ResidentStorage,
        metadata: &crate::preparation::value::ObjectMetadata,
    ) -> staged_compute::Result<()> {
        context.on_target(staged_compute::ExecutionTarget::Gpu, |context| {
            let source = crate::preparation::value::ResidentValue {
                metadata: metadata.clone(),
                storage: source.alias(),
            };
            let private = copy::<R>(context, &source, &metadata.axes)?;
            let (source, _) = private.payload.device_read().expect("private device copy");
            if let Some((owner, layout)) = destination.payload.device_read() {
                return scatter_into::<R>(context, source, owner, layout, None);
            }
            if let Some((owner, layout)) = destination.payload.native_read()
                && let Some(owner) = owner.downcast_ref::<std::sync::Arc<
                    staged_compute::HostAllocation<crate::preparation::native_data::NativeData<R>>,
                >>()
            {
                let data = context.host(owner)?;
                let values = data.values.write().map_err(|_| {
                    staged_compute::Error::new(
                        Phase::Execution,
                        "native device destination lock is poisoned",
                    )
                })?;
                let mut cache = data
                    .device
                    .get_or_init(|| std::sync::Mutex::new(None))
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(buffer) = cache.as_ref()
                    && !context.buffer_is_resident(buffer, staged_compute::ExecutionTarget::Gpu)?
                    && data.host_is_current()
                {
                    *cache = None;
                }
                if cache.is_none() {
                    *cache = Some(context.upload(R::native_bytes(&values))?);
                }
                let result =
                    scatter_into::<R>(context, source, cache.as_ref().unwrap(), layout, Some(data));
                return result;
            }
            Err(staged_compute::Error::new(
                Phase::Backend,
                "device write requires a registered dense native destination",
            ))
        })
    }
    macro_rules! native {($($r:ty),*)=>{$(if metadata.representation==std::any::type_name::<$r>() {return Some(typed::<$r>(context,source,destination,metadata));})*};}
    native!(
        f32,
        f64,
        crate::scalar::ComplexValue<f32>,
        crate::scalar::ComplexValue<f64>,
        bool
    );
    None
}

/// Scalar broadcast is a native byte copy with no source arguments.
pub(in crate::preparation) fn broadcast(
    output: &crate::preparation::value::ObjectMetadata,
    inputs: &[crate::preparation::value::ObjectMetadata],
) -> crate::Result<Option<super::PreparedCudaPrimitive>> {
    lower_copy(output, inputs, Some(&[]), false)
}

/// Prepared permutation metadata for numerical providers; values remain untouched.
#[cfg(feature = "transforms")]
pub(crate) fn frame_mapping(axes: &[crate::domain::Axis], order: &[usize]) -> Option<Vec<u32>> {
    crate::preparation::layout::Layout::dense(axes)
        .permuted(order)
        .device_mapping()
}
