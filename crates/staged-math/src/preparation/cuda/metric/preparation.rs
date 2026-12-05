//! Metric registration preserves the source's real component and output ownership.
use super::super::{
    PreparedCudaPrimitive,
    device::{self, DeviceField},
};
use super::kernels;
use crate::{
    Error, ErrorKind, Result,
    object::{PreparedPrimitive, Storage},
    preparation::{general::failure, value::ObjectMetadata},
};
use cubecl::prelude::*;
use staged_compute::BufferAccess;
#[derive(Clone, Copy)]
struct Meaning {
    axis: Option<usize>,
    entrywise: bool,
    squared: bool,
    maximum: bool,
    normalization: bool,
}
pub(crate) fn metric(
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
    reduction: bool,
    squared: bool,
    maximum: bool,
) -> Result<Option<PreparedCudaPrimitive>> {
    prepare(
        output,
        inputs,
        Meaning {
            axis: None,
            entrywise: !reduction,
            squared,
            maximum,
            normalization: false,
        },
    )
}
#[cfg(feature = "tensor")]
pub(in crate::preparation) fn axis_metric(
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
    axis: usize,
    squared: bool,
) -> Result<Option<PreparedCudaPrimitive>> {
    prepare(
        output,
        inputs,
        Meaning {
            axis: Some(axis),
            entrywise: false,
            squared,
            maximum: false,
            normalization: false,
        },
    )
}
#[cfg(feature = "tensor")]
pub(in crate::preparation) fn normalization(
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
    axis: Option<usize>,
) -> Result<Option<PreparedCudaPrimitive>> {
    prepare(
        output,
        inputs,
        Meaning {
            axis,
            entrywise: false,
            squared: false,
            maximum: false,
            normalization: true,
        },
    )
}
fn prepare(
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
    meaning: Meaning,
) -> Result<Option<PreparedCudaPrimitive>> {
    if output.storage != Storage::Dense
        || inputs[0].storage != Storage::Dense
        || crate::domain::validate_axes(&inputs[0].axes)? > u32::MAX as usize / 4
    {
        return Ok(None);
    }
    macro_rules! select {($($r:ty),*)=>{$(if inputs[0].representation==std::any::type_name::<$r>() {return Ok(Some(lower::<$r>(output,&inputs[0],meaning)?.into()));})*};}
    select!(
        f32,
        f64,
        crate::scalar::ComplexValue<f32>,
        crate::scalar::ComplexValue<f64>
    );
    Ok(None)
}
fn lower<R: DeviceField>(
    output: &ObjectMetadata,
    input: &ObjectMetadata,
    meaning: Meaning,
) -> Result<PreparedPrimitive> {
    let axes = output.axes.clone();
    let terms = if meaning.entrywise {
        1
    } else if let Some(axis) = meaning.axis {
        input.axes[axis].len()
    } else {
        crate::domain::validate_axes(&input.axes)?
    };
    let free_axes: Vec<_> = if meaning.entrywise {
        input.axes.to_vec()
    } else {
        input
            .axes
            .iter()
            .enumerate()
            .filter(|(i, _)| meaning.axis.is_some_and(|axis| *i != axis))
            .map(|(_, a)| a.clone())
            .collect()
    };
    let vectors = crate::domain::validate_axes(&free_axes)?;
    let mut lengths: Vec<_> = free_axes.iter().map(|a| a.len()).collect();
    let mut slots = vec![0; input.axes.len()];
    if meaning.entrywise {
        for (i, slot) in slots.iter_mut().enumerate() {
            *slot = i;
        }
    } else if let Some(axis) = meaning.axis {
        let mut free = 0;
        for (i, slot) in slots.iter_mut().enumerate() {
            if i == axis {
                *slot = free_axes.len();
            } else {
                *slot = free;
                free += 1;
            }
        }
        lengths.push(terms);
    } else {
        lengths.extend(input.axes.iter().map(|a| a.len()));
        for (i, slot) in slots.iter_mut().enumerate() {
            *slot = i;
        }
    }
    let trailing = if let Some(axis) = meaning.axis {
        crate::domain::validate_axes(&input.axes[axis + 1..])?
    } else {
        1
    };
    let length = crate::domain::validate_axes(&axes)?;
    Ok(Box::new(move |context, inputs| {
        if meaning.normalization && terms == 0 && vectors > 0 {
            return Err(failure(Error::new(
                ErrorKind::Domain,
                "cannot normalize an empty or zero vector",
            )));
        }
        let output = context.allocate(
            length
                * if meaning.normalization {
                    size_of::<R>()
                } else {
                    size_of::<R::Component>()
                },
        )?;
        if length == 0 {
            return Ok(if meaning.normalization {
                device::output::<R>(output, &axes)
            } else {
                device::output::<R::Component>(output, &axes)
            });
        }
        let (source, mapping) = device::argument::<R>(context, inputs[0], &slots, &lengths)?;
        let mapping = context.upload(u32::as_bytes(&mapping))?;
        let mut parts = terms.div_ceil(256).max(1);
        let mut pairs = context.allocate(vectors * parts * 2 * size_of::<R::Component>())?;
        // SAFETY: each partial owns exactly one scale/sum pair. Mappings were
        // checked against the native owner and loops contain at most 256 terms.
        unsafe {
            context.launch_access(
                &[
                    BufferAccess::read(&source, 0..source.byte_len()),
                    BufferAccess::read(&mapping, 0..mapping.byte_len()),
                    BufferAccess::overwrite(&pairs, 0..pairs.byte_len()),
                ],
                |client, handles| {
                    kernels::blocks::launch::<R::Component>(
                        client,
                        CubeCount::Static((vectors * parts).div_ceil(256) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        BufferArg::from_raw_parts(
                            handles[0].clone(),
                            source.byte_len() / size_of::<R::Component>(),
                        ),
                        BufferArg::from_raw_parts(handles[1].clone(), mapping.byte_len() / 4),
                        BufferArg::from_raw_parts(handles[2].clone(), vectors * parts * 2),
                        vectors,
                        terms,
                        parts,
                        free_axes.len(),
                        R::COMPLEX,
                        meaning.maximum,
                    );
                    Ok(())
                },
            )?;
        }
        while parts > 1 {
            let next = parts.div_ceil(2);
            let combined = context.allocate(vectors * next * 2 * size_of::<R::Component>())?;
            unsafe {
                context.launch_access(
                    &[
                        BufferAccess::read(&pairs, 0..pairs.byte_len()),
                        BufferAccess::overwrite(&combined, 0..combined.byte_len()),
                    ],
                    |client, handles| {
                        kernels::merge::launch::<R::Component>(
                            client,
                            CubeCount::Static((vectors * next).div_ceil(256) as u32, 1, 1),
                            CubeDim::new_1d(256),
                            BufferArg::from_raw_parts(
                                handles[0].clone(),
                                pairs.byte_len() / size_of::<R::Component>(),
                            ),
                            BufferArg::from_raw_parts(
                                handles[1].clone(),
                                combined.byte_len() / size_of::<R::Component>(),
                            ),
                            parts,
                            next,
                            meaning.maximum,
                        );
                        Ok(())
                    },
                )?;
            }
            pairs = combined;
            parts = next;
        }
        let normal_mapping = if meaning.normalization {
            let (_, map) = device::input::<R>(context, inputs[0])?;
            context.upload(u32::as_bytes(&map))?
        } else {
            mapping.clone()
        };
        let status = context.upload(u32::as_bytes(&[u32::MAX]))?;
        unsafe {
            context.launch_access(
                &[
                    BufferAccess::read(&source, 0..source.byte_len()),
                    BufferAccess::read(&normal_mapping, 0..normal_mapping.byte_len()),
                    BufferAccess::read(&pairs, 0..pairs.byte_len()),
                    BufferAccess::overwrite(&output, 0..output.byte_len()),
                    BufferAccess::modify(&status, 0..4),
                ],
                |client, handles| {
                    kernels::publish::launch::<R::Component>(
                        client,
                        CubeCount::Static(length.div_ceil(256) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        BufferArg::from_raw_parts(
                            handles[0].clone(),
                            source.byte_len() / size_of::<R::Component>(),
                        ),
                        BufferArg::from_raw_parts(
                            handles[1].clone(),
                            normal_mapping.byte_len() / 4,
                        ),
                        BufferArg::from_raw_parts(
                            handles[2].clone(),
                            pairs.byte_len() / size_of::<R::Component>(),
                        ),
                        BufferArg::from_raw_parts(
                            handles[3].clone(),
                            output.byte_len() / size_of::<R::Component>(),
                        ),
                        BufferArg::from_raw_parts(handles[4].clone(), 1),
                        terms,
                        trailing,
                        R::COMPLEX,
                        meaning.normalization,
                        meaning.squared,
                        meaning.maximum,
                    );
                    Ok(())
                },
            )?;
        }
        let status = context.read(&status)?;
        let entry = u32::from_ne_bytes(status[..4].try_into().unwrap());
        if entry != u32::MAX {
            return Err(failure(Error::new(
                if entry % 2 == 1 {
                    ErrorKind::Domain
                } else {
                    ErrorKind::Overflow
                },
                if entry % 2 == 1 {
                    "cannot normalize a zero vector"
                } else {
                    "norm exceeds the selected component representation"
                },
            )));
        }
        Ok(if meaning.normalization {
            device::output::<R>(output, &axes)
        } else {
            device::output::<R::Component>(output, &axes)
        })
    }))
}
