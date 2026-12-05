//! Shape-only graph registration and admitted immutable adjacency buffers.
use super::super::kernel::Operation;
use super::kernels;
use crate::{
    Error, ErrorKind, Result,
    object::{PreparedPrimitive, Storage},
    preparation::{
        KernelElement, PreparedCudaPrimitive,
        device::{self, NativeElement, NativeField},
        kernel_failure as failure,
        value::ObjectMetadata,
    },
};
use cubecl::prelude::*;
use staged_compute::{Buffer, BufferAccess};
use std::sync::{Arc, Mutex};
struct Topology {
    rows: Buffer,
    neighbors: Buffer,
    edges: Buffer,
    divisors: Buffer,
}
pub(in crate::structure::graph) fn prepare(
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
    nodes: usize,
    edges: Arc<[[usize; 2]]>,
    operation: Operation,
) -> Result<Option<PreparedCudaPrimitive>> {
    if output.storage != Storage::Dense
        || inputs.iter().any(|i| i.storage != Storage::Dense)
        || nodes > u32::MAX as usize / 2
        || edges.len() > u32::MAX as usize / 2
    {
        return Ok(None);
    }
    // Complex means retain the scalar division contract on CPU, including its
    // checked amplified intermediate products. Selected and weighted sums use GPU.
    let normalized = matches!(operation, Operation::SelectedMean);
    if normalized && output.representation != "f32" && output.representation != "f64" {
        return Ok(None);
    }
    macro_rules! select {($($r:ty),*)=>{$(if output.representation==std::any::type_name::<$r>() {return Ok(Some(PreparedCudaPrimitive::from(lower::<$r>(output,nodes,edges,operation)).with_work(2usize.saturating_mul(inputs[0].axes[0].len()).div_ceil(nodes.max(1)).saturating_mul(2))));})*};}
    select!(
        f32,
        f64,
        crate::scalar::ComplexValue<f32>,
        crate::scalar::ComplexValue<f64>
    );
    Ok(None)
}
fn lower<R: NativeField>(
    output: &ObjectMetadata,
    nodes: usize,
    edges: Arc<[[usize; 2]]>,
    operation: Operation,
) -> PreparedPrimitive {
    let axes = output.axes.clone();
    let weighted = matches!(operation, Operation::WeightedSum);
    let normalized = matches!(operation, Operation::SelectedMean);
    let cache = Mutex::new(None::<Topology>);
    Box::new(move |context, inputs| {
        let output = context.allocate(nodes * size_of::<R>())?;
        if nodes == 0 {
            return Ok(device::output::<R>(output, &axes));
        }
        let mut cache = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if cache.as_ref().is_none_or(|topology| {
            [
                &topology.rows,
                &topology.neighbors,
                &topology.edges,
                &topology.divisors,
            ]
            .iter()
            .any(|buffer| {
                !matches!(
                    context.buffer_is_resident(buffer, staged_compute::ExecutionTarget::Gpu),
                    Ok(true)
                )
            })
        }) {
            let _workspace = context.allocate_host(
                (nodes + 1) * 8 + nodes * size_of::<R::Component>() + edges.len() * 16,
                || Ok(()),
            )?;
            let mut rows = vec![0_u32; nodes + 1];
            for &[left, right] in edges.iter() {
                rows[left + 1] += 1;
                rows[right + 1] += 1;
            }
            let mut divisors = Vec::with_capacity(nodes);
            for node in 0..nodes {
                let degree = rows[node + 1];
                let divisor = R::Component::parse_literal(&degree.to_string()).map_err(failure)?;
                if normalized
                    && <usize as num_traits::NumCast>::from(divisor) != Some(degree as usize)
                {
                    return Err(failure(Error::new(
                        ErrorKind::Representation,
                        format!(
                            "degree at node {} does not fit the fixed component representation",
                            node + 1
                        ),
                    )));
                }
                divisors.push(divisor);
            }
            for node in 0..nodes {
                rows[node + 1] += rows[node];
            }
            let mut cursor = rows[..nodes].to_vec();
            let mut neighbors = vec![0_u32; edges.len() * 2];
            let mut ordinals = vec![0_u32; edges.len() * 2];
            for (entry, &[left, right]) in edges.iter().enumerate() {
                for (node, neighbor) in [(left, right), (right, left)] {
                    let index = cursor[node] as usize;
                    neighbors[index] = neighbor as u32;
                    ordinals[index] = entry as u32;
                    cursor[node] += 1;
                }
            }
            *cache = Some(Topology {
                rows: context.upload(u32::as_bytes(&rows))?,
                neighbors: context.upload(u32::as_bytes(&neighbors))?,
                edges: context.upload(u32::as_bytes(&ordinals))?,
                divisors: context.upload(R::Component::native_bytes(&divisors))?,
            });
        }
        let topology = cache.as_ref().unwrap();
        let (weights, weight_map) = device::input::<R>(context, inputs[0])?;
        let weight_map = context.upload(u32::as_bytes(&weight_map))?;
        let (field, field_map) = if weighted {
            device::input::<R>(context, inputs[1])?
        } else {
            device::input::<bool>(context, inputs[1])?
        };
        let field_map = context.upload(u32::as_bytes(&field_map))?;
        let status = context.upload(u32::as_bytes(&[u32::MAX]))?;
        // SAFETY: topology validation precedes lowering; each adjacency refers to
        // one original edge and valid node. Every node folds in insertion order,
        // writes one exclusive result, and all regions have their native widths.
        unsafe {
            context.launch_access(
                &[
                    BufferAccess::read(&topology.rows, 0..topology.rows.byte_len()),
                    BufferAccess::read(&topology.neighbors, 0..topology.neighbors.byte_len()),
                    BufferAccess::read(&topology.edges, 0..topology.edges.byte_len()),
                    BufferAccess::read(&weights, 0..weights.byte_len()),
                    BufferAccess::read(&weight_map, 0..weight_map.byte_len()),
                    BufferAccess::read(&field, 0..field.byte_len()),
                    BufferAccess::read(&field, 0..field.byte_len()),
                    BufferAccess::read(&field_map, 0..field_map.byte_len()),
                    BufferAccess::read(&topology.divisors, 0..topology.divisors.byte_len()),
                    BufferAccess::overwrite(&output, 0..output.byte_len()),
                    BufferAccess::modify(&status, 0..4),
                ],
                |client, handles| {
                    kernels::reduce::launch::<R::Component>(
                        client,
                        CubeCount::Static(nodes.div_ceil(256) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        BufferArg::from_raw_parts(handles[0].clone(), topology.rows.byte_len() / 4),
                        BufferArg::from_raw_parts(
                            handles[1].clone(),
                            topology.neighbors.byte_len() / 4,
                        ),
                        BufferArg::from_raw_parts(
                            handles[2].clone(),
                            topology.edges.byte_len() / 4,
                        ),
                        BufferArg::from_raw_parts(
                            handles[3].clone(),
                            weights.byte_len() / size_of::<R::Component>(),
                        ),
                        BufferArg::from_raw_parts(handles[4].clone(), weight_map.byte_len() / 4),
                        BufferArg::from_raw_parts(
                            handles[5].clone(),
                            if weighted {
                                field.byte_len() / size_of::<R::Component>()
                            } else {
                                0
                            },
                        ),
                        BufferArg::from_raw_parts(
                            handles[6].clone(),
                            if weighted { 0 } else { field.byte_len() },
                        ),
                        BufferArg::from_raw_parts(handles[7].clone(), field_map.byte_len() / 4),
                        BufferArg::from_raw_parts(
                            handles[8].clone(),
                            topology.divisors.byte_len() / size_of::<R::Component>(),
                        ),
                        BufferArg::from_raw_parts(
                            handles[9].clone(),
                            output.byte_len() / size_of::<R::Component>(),
                        ),
                        BufferArg::from_raw_parts(handles[10].clone(), 1),
                        R::COMPLEX,
                        weighted,
                        normalized,
                    );
                    Ok(())
                },
            )?;
        }
        let bytes = context.read(&status)?;
        let entry = u32::from_ne_bytes(bytes[..4].try_into().unwrap());
        if entry != u32::MAX {
            return Err(failure(Error::new(
                ErrorKind::Overflow,
                format!(
                    "neighborhood arithmetic overflow at mathematical node ordinal {}",
                    entry + 1
                ),
            )));
        }
        Ok(device::output::<R>(output, &axes))
    })
}
