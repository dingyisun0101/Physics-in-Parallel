//! Shape-only registration and one native representation dispatch per object.
use super::super::device::{self, DeviceField};
use super::kernels;
use crate::{
    Error, ErrorKind, Result,
    object::PreparedPrimitive,
    preparation::{diagnostic::at_local_entry, general::failure, value::ObjectMetadata},
};
use cubecl::prelude::*;
use staged_compute::BufferAccess;
fn supported(output: &ObjectMetadata, inputs: &[ObjectMetadata]) -> bool {
    output.storage == crate::object::Storage::Dense
        && inputs.iter().all(|i| {
            i.storage == crate::object::Storage::Dense && i.representation == output.representation
        })
        && [
            "f32",
            "f64",
            std::any::type_name::<crate::scalar::ComplexValue<f32>>(),
            std::any::type_name::<crate::scalar::ComplexValue<f64>>(),
        ]
        .contains(&output.representation)
        && output
            .axes
            .iter()
            .try_fold(1usize, |n, a| n.checked_mul(a.len()))
            .is_some_and(|n| n <= u32::MAX as usize / 16)
}

/// Free output slots precede contracted slots, independently of source layout.
pub(in crate::preparation) fn contraction(
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
    left: &[usize],
    right: &[usize],
    contracted: &[usize],
    conjugate: bool,
) -> Result<Option<super::super::PreparedCudaPrimitive>> {
    if !supported(output, inputs) {
        return Ok(None);
    }
    let mut lengths: Vec<_> = output.axes.iter().map(|a| a.len()).collect();
    lengths.extend_from_slice(contracted);
    let terms = contracted.iter().try_fold(1usize, |n, k| n.checked_mul(*k));
    let Some(terms) = terms.filter(|n| *n <= u32::MAX as usize) else {
        return Ok(None);
    };
    prepare(
        output,
        left.to_vec(),
        right.to_vec(),
        lengths,
        terms,
        true,
        conjugate,
    )
}
/// Ordered selected-axis sum, with retained axes in their declared order.
pub(in crate::preparation) fn reduction(
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
    retained: &[usize],
    reduced: &[usize],
    terms: usize,
) -> Result<Option<super::super::PreparedCudaPrimitive>> {
    if !supported(output, inputs) || terms > u32::MAX as usize {
        return Ok(None);
    }
    let mut lengths: Vec<_> = output.axes.iter().map(|a| a.len()).collect();
    lengths.extend(reduced.iter().map(|&axis| inputs[0].axes[axis].len()));
    let mut arguments = vec![0; inputs[0].axes.len()];
    for (slot, &axis) in retained.iter().chain(reduced).enumerate() {
        arguments[axis] = slot;
    }
    prepare(output, arguments, Vec::new(), lengths, terms, false, false)
}
/// Repeated source slots produce the diagonal stride without a gather array.
pub(in crate::preparation) fn trace(
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
    terms: usize,
) -> Result<Option<super::super::PreparedCudaPrimitive>> {
    if !supported(output, inputs) || terms > u32::MAX as usize {
        return Ok(None);
    }
    prepare(
        output,
        vec![0, 0],
        Vec::new(),
        vec![terms],
        terms,
        false,
        false,
    )
}
/// Explicit source arguments retain their mathematical meaning under broadcast.
pub(in crate::preparation) fn broadcast(
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
    slots: &[usize],
) -> Result<Option<super::super::PreparedCudaPrimitive>> {
    super::super::transport::lower_copy(output, inputs, Some(slots), false)
}
/// Ordinary transpose preserves native bits; Hermitian transpose conjugates them.
#[cfg(feature = "algorithms")]
pub(crate) fn transpose(
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
    conjugate: bool,
) -> Result<Option<super::super::PreparedCudaPrimitive>> {
    super::super::transport::lower_copy(output, inputs, Some(&[1, 0]), conjugate)
}

fn prepare(
    output: &ObjectMetadata,
    left: Vec<usize>,
    right: Vec<usize>,
    lengths: Vec<usize>,
    terms: usize,
    product: bool,
    conjugate: bool,
) -> Result<Option<super::super::PreparedCudaPrimitive>> {
    macro_rules! select {($($r:ty),*)=>{$(if output.representation==std::any::type_name::<$r>() {return Ok(Some(super::super::PreparedCudaPrimitive::from(lower::<$r>(output,left,right,lengths,terms,product,conjugate)).with_work(terms.saturating_mul(if product {2}else{1})).with_serial_terms(terms)));})*};}
    select!(
        f32,
        f64,
        crate::scalar::ComplexValue<f32>,
        crate::scalar::ComplexValue<f64>
    );
    Ok(None)
}
fn lower<R>(
    output: &ObjectMetadata,
    left_slots: Vec<usize>,
    right_slots: Vec<usize>,
    lengths: Vec<usize>,
    terms: usize,
    product: bool,
    conjugate: bool,
) -> PreparedPrimitive
where
    R: DeviceField,
{
    let axes = output.axes.clone();
    let length = axes.iter().map(|a| a.len()).product::<usize>();
    let free = axes.len();
    Box::new(move |context, inputs| {
        let (left, left_map) = device::argument::<R>(context, inputs[0], &left_slots, &lengths)?;
        let left_map = context.upload(u32::as_bytes(&left_map))?;
        let output = context.allocate(length * size_of::<R>())?;
        if length == 0 {
            return Ok(device::output::<R>(output, &axes));
        }
        // SAFETY: compact descriptors were checked against the source layout;
        // every lane writes one exclusive output and all accesses are declared.
        unsafe {
            let (right, right_map) = if product {
                let (owner, map) =
                    device::argument::<R>(context, inputs[1], &right_slots, &lengths)?;
                (owner, context.upload(u32::as_bytes(&map))?)
            } else {
                (left.clone(), left_map.clone())
            };
            let status = context.upload(u32::as_bytes(&[u32::MAX]))?;
            context.launch_access(
                &[
                    BufferAccess::read(&left, 0..left.byte_len()),
                    BufferAccess::read(&right, 0..right.byte_len()),
                    BufferAccess::read(&left_map, 0..left_map.byte_len()),
                    BufferAccess::read(&right_map, 0..right_map.byte_len()),
                    BufferAccess::overwrite(&output, 0..output.byte_len()),
                    BufferAccess::modify(&status, 0..4),
                ],
                |client, handles| {
                    kernels::fold::launch::<R::Component>(
                        client,
                        CubeCount::Static(length.div_ceil(256) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        BufferArg::from_raw_parts(
                            handles[0].clone(),
                            left.byte_len() / size_of::<R::Component>(),
                        ),
                        BufferArg::from_raw_parts(
                            handles[1].clone(),
                            right.byte_len() / size_of::<R::Component>(),
                        ),
                        BufferArg::from_raw_parts(handles[2].clone(), left_map.byte_len() / 4),
                        BufferArg::from_raw_parts(handles[3].clone(), right_map.byte_len() / 4),
                        BufferArg::from_raw_parts(
                            handles[4].clone(),
                            output.byte_len() / size_of::<R::Component>(),
                        ),
                        BufferArg::from_raw_parts(handles[5].clone(), 1),
                        free,
                        terms,
                        product,
                        R::COMPLEX,
                        conjugate,
                    );
                    Ok(())
                },
            )?;
            let status = context.read(&status)?;
            let entry = u32::from_ne_bytes(status[..4].try_into().unwrap());
            if entry != u32::MAX {
                return Err(failure(at_local_entry::<R>(
                    Error::new(
                        ErrorKind::Overflow,
                        "CUDA tensor fold produced a nonfinite product or partial sum",
                    ),
                    "tensor fold",
                    entry as usize,
                    &axes,
                )));
            }
        }
        Ok(device::output::<R>(output, &axes))
    })
}
