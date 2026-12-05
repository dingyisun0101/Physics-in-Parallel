//! CSR indices are cached beside immutable sparse values and invalidated on commit.
use super::super::{
    PreparedCudaPrimitive,
    device::{self, DeviceField},
    transport,
};
use super::kernels;
use crate::{
    Error, ErrorKind, Result,
    object::{PreparedPrimitive, Storage},
    preparation::{general::failure, layout::Layout, sparse::SparseData, value::ObjectMetadata},
};
use cubecl::prelude::*;
use staged_compute::{Buffer, BufferAccess, HostAllocation, KernelContext, Phase};
use std::sync::{Arc, RwLock};
/// One current mathematical layout, with no dense copy of implicit zeros.
pub(in crate::preparation) struct Csr {
    layout: Layout,
    rows: Buffer,
    columns: Buffer,
    values: Buffer,
}
fn input<R: DeviceField>(
    context: &KernelContext<'_>,
    source: &crate::preparation::value::ResidentValue,
) -> staged_compute::Result<(Buffer, Buffer, Buffer)> {
    let (owner, layout) = source.storage.payload.sparse_read().ok_or_else(|| {
        staged_compute::Error::new(Phase::Backend, "CSR input requires native sparse storage")
    })?;
    let owner = owner
        .downcast_ref::<Arc<HostAllocation<RwLock<SparseData<R>>>>>()
        .ok_or_else(|| {
            staged_compute::Error::new(
                Phase::Backend,
                "CSR representation differs from the bound source",
            )
        })?;
    let data = context.host(owner)?.read().map_err(|_| {
        staged_compute::Error::new(Phase::Execution, "sparse CSR source lock is poisoned")
    })?;
    let mut cache = data
        .device
        .get_or_init(|| std::sync::Mutex::new(None))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if cache.as_ref().is_none_or(|cache| {
        !cache.layout.same_addressing(layout)
            || [&cache.rows, &cache.columns, &cache.values]
                .iter()
                .any(|buffer| {
                    !matches!(
                        context.buffer_is_resident(buffer, staged_compute::ExecutionTarget::Gpu),
                        Ok(true)
                    )
                })
    }) {
        let rows = source.metadata.axes[0].len();
        let inner = source.metadata.axes[1].len();
        let _temporary = context.allocate_host(
            data.entries
                .len()
                .saturating_mul(size_of::<(usize, R)>() + size_of::<R>() + 4)
                .saturating_add((rows + 1) * 4),
            || Ok(()),
        )?;
        let mut entries: Vec<_> = data
            .entries
            .iter()
            .filter_map(|&(entry, value)| layout.ordinal(entry).map(|entry| (entry, value)))
            .collect();
        entries.sort_unstable_by_key(|(entry, _)| *entry);
        if entries.len() > u32::MAX as usize {
            return Err(staged_compute::Error::new(
                Phase::Resource,
                "CSR stored entry count exceeds the device index range",
            ));
        }
        let mut offsets = vec![0_u32; rows + 1];
        let mut columns = Vec::with_capacity(entries.len());
        let mut values = Vec::with_capacity(entries.len());
        for (entry, value) in entries {
            offsets[entry / inner + 1] += 1;
            columns.push((entry % inner) as u32);
            values.push(value);
        }
        for row in 0..rows {
            offsets[row + 1] += offsets[row];
        }
        *cache = Some(Csr {
            layout: layout.clone(),
            rows: context.upload(u32::as_bytes(&offsets))?,
            columns: context.upload(u32::as_bytes(&columns))?,
            values: context.upload(R::native_bytes(&values))?,
        });
    }
    let cache = cache.as_ref().unwrap();
    Ok((
        cache.rows.clone(),
        cache.columns.clone(),
        cache.values.clone(),
    ))
}
/// Dense output is an explicit mathematical storage choice. Sparse output keeps
/// its native sparse controller rather than silently retaining a dense GPU owner.
pub(in crate::preparation) fn prepare(
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
) -> Result<Option<PreparedCudaPrimitive>> {
    if output.storage != Storage::Dense
        || inputs[0].storage != Storage::Sparse
        || inputs[1].storage != Storage::Dense
        || inputs[0].axes.len() != 2
        || !(1..=2).contains(&inputs[1].axes.len())
        || inputs
            .iter()
            .any(|m| m.representation != output.representation)
        || inputs[0].axes.iter().any(|a| a.len() > u32::MAX as usize)
        || crate::domain::validate_axes(&output.axes)? > u32::MAX as usize / 2
    {
        return Ok(None);
    }
    macro_rules! select {($($r:ty),*)=>{$(if output.representation==std::any::type_name::<$r>() {return Ok(Some(lower::<$r>(output).into()));})*};}
    select!(
        f32,
        f64,
        crate::scalar::ComplexValue<f32>,
        crate::scalar::ComplexValue<f64>
    );
    Ok(None)
}
fn lower<R: DeviceField>(output: &ObjectMetadata) -> PreparedPrimitive {
    let axes = output.axes.clone();
    let columns = axes.get(1).map_or(1, |a| a.len());
    let count = axes.iter().map(|a| a.len()).product::<usize>();
    Box::new(move |context, inputs| {
        let output = context.allocate(count * size_of::<R>())?;
        if count == 0 {
            return Ok(device::output::<R>(output, &axes));
        }
        let (rows, indices, values) = input::<R>(context, inputs[0])?;
        let (right, offset) = transport::contiguous::<R>(context, inputs[1])?;
        let status = context.upload(u32::as_bytes(&[u32::MAX]))?;
        // SAFETY: the cached CSR is sorted and validated against the logical
        // matrix. Every output lane folds one row in original contracted order;
        // the right operand and all device regions have exact bound widths.
        unsafe {
            context.launch_access(
                &[
                    BufferAccess::read(&rows, 0..rows.byte_len()),
                    BufferAccess::read(&indices, 0..indices.byte_len()),
                    BufferAccess::read(&values, 0..values.byte_len()),
                    BufferAccess::read(
                        &right,
                        offset..offset + inputs[1].storage.payload.len() * size_of::<R>(),
                    ),
                    BufferAccess::overwrite(&output, 0..output.byte_len()),
                    BufferAccess::modify(&status, 0..4),
                ],
                |client, handles| {
                    kernels::product::launch::<R::Component>(
                        client,
                        CubeCount::Static(count.div_ceil(256) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        BufferArg::from_raw_parts(handles[0].clone(), rows.byte_len() / 4),
                        BufferArg::from_raw_parts(handles[1].clone(), indices.byte_len() / 4),
                        BufferArg::from_raw_parts(
                            handles[2].clone(),
                            values.byte_len() / size_of::<R::Component>(),
                        ),
                        BufferArg::from_raw_parts(
                            handles[3].clone(),
                            inputs[1].storage.payload.len() * size_of::<R>()
                                / size_of::<R::Component>(),
                        ),
                        BufferArg::from_raw_parts(
                            handles[4].clone(),
                            output.byte_len() / size_of::<R::Component>(),
                        ),
                        BufferArg::from_raw_parts(handles[5].clone(), 1),
                        columns,
                        R::COMPLEX,
                    );
                    Ok(())
                },
            )?;
        }
        let bytes = context.read(&status)?;
        let entry = u32::from_ne_bytes(bytes[..4].try_into().unwrap());
        if entry != u32::MAX {
            return Err(failure(
                crate::preparation::diagnostic::at_local_entry::<R>(
                    Error::new(
                        ErrorKind::Overflow,
                        "CSR product produced a nonfinite product or partial sum",
                    ),
                    "sparse matrix action",
                    entry as usize,
                    &axes,
                ),
            ));
        }
        Ok(device::output::<R>(output, &axes))
    })
}

/// Sparse placement uses compressed payload, never the dense logical cardinality.
pub(in crate::preparation::cuda) fn transfer_cost(
    context: &KernelContext<'_>,
    source: &crate::preparation::value::ResidentValue,
) -> staged_compute::Result<Option<(usize, usize, usize)>> {
    let Some((owner, layout)) = source.storage.payload.sparse_read() else {
        return Ok(None);
    };
    fn cost<R: DeviceField>(
        context: &KernelContext<'_>,
        owner: &dyn std::any::Any,
        layout: &Layout,
        rows: usize,
    ) -> staged_compute::Result<Option<(usize, usize, usize)>> {
        let Some(owner) = owner.downcast_ref::<Arc<HostAllocation<RwLock<SparseData<R>>>>>() else {
            return Ok(None);
        };
        let data = context.host(owner)?.read().map_err(|_| {
            staged_compute::Error::new(Phase::Execution, "sparse cost source lock is poisoned")
        })?;
        let upper = data
            .entries
            .len()
            .saturating_mul(size_of::<R>() + 4)
            .saturating_add((rows + 1) * 4);
        if let Some(cache) = data.device.get()
            && let Some(cache) = cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .as_ref()
            && cache.layout.same_addressing(layout)
            && [&cache.rows, &cache.columns, &cache.values]
                .into_iter()
                .all(|buffer| {
                    matches!(
                        context.buffer_is_resident(buffer, staged_compute::ExecutionTarget::Gpu),
                        Ok(true)
                    )
                })
        {
            return Ok(Some((
                cache.rows.byte_len() + cache.columns.byte_len() + cache.values.byte_len(),
                0,
                0,
            )));
        }
        Ok(Some((upper, upper, 0)))
    }
    macro_rules! native {($($r:ty),*)=>{$(if source.metadata.representation==std::any::type_name::<$r>() {return cost::<$r>(context,owner,layout,source.metadata.axes[0].len());})*};}
    native!(
        f32,
        f64,
        crate::scalar::ComplexValue<f32>,
        crate::scalar::ComplexValue<f64>
    );
    Ok(None)
}
