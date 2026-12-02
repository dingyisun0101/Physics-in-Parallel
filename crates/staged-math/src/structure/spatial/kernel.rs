//! Opaque cell caches use checked composite roots and compute's native allocation leases.
use super::{NativeSpatialIndex, SpatialIndexError, SpatialReal};
use crate::{
    Error, ErrorKind, Result,
    domain::Real,
    domain::{Axis, Index},
    preparation::{
        KernelElement, ResidentObjects, execution_error, kernel_failure as failure,
        value::ResidentValue,
    },
    tensor::{Tensor, TensorObservation},
};
use staged_compute::{HostAllocation, Instance, KernelContext, Observation, Value};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Metadata {
    pub(super) axes: Arc<[Axis]>,
    pub(super) representation: &'static str,
}
pub(super) struct IndexValue {
    metadata: Metadata,
    payload: Box<dyn Payload>,
}
impl Value for IndexValue {
    type Metadata = Metadata;
    type Snapshot = ();
    fn metadata(&self) -> Metadata {
        self.metadata.clone()
    }
    fn buffers(&self) -> Vec<staged_compute::Buffer> {
        Vec::new()
    }
    fn observe(&self, _: &KernelContext<'_>) -> staged_compute::Result<()> {
        Ok(())
    }
}
trait Payload: Send + Sync {
    fn pairs(
        &self,
        context: &KernelContext<'_>,
        axis: &Axis,
    ) -> staged_compute::Result<Vec<[Index; 2]>>;
}
struct Native<R: SpatialReal> {
    owner: HostAllocation<NativeSpatialIndex<R>>,
}
fn geometry_error(error: SpatialIndexError, axes: &[Axis]) -> Error {
    let kind = match error {
        SpatialIndexError::Capacity { .. } => ErrorKind::Overflow,
        SpatialIndexError::NonfinitePosition { .. } => ErrorKind::NonFinite,
        _ => ErrorKind::Domain,
    };
    let coordinate = if let SpatialIndexError::NonfinitePosition { index } = error {
        format!(
            " at point {:?}, component {:?}",
            axes[0]
                .index_set()
                .at_position(index / axes[1].len())
                .expect("validated point ordinal"),
            axes[1]
                .index_set()
                .at_position(index % axes[1].len())
                .expect("validated component ordinal")
        )
    } else {
        String::new()
    };
    Error::new(kind, format!("spatial index{coordinate}: {error}"))
}
fn bytes<R>(points: usize, dimension: usize) -> Result<usize> {
    let stencil = (0..dimension)
        .try_fold(1usize, |size, _| size.checked_mul(3))
        .filter(|&size| size <= 65_536)
        .unwrap_or(0);
    let offsets = dimension
        .checked_mul(size_of::<isize>())
        .and_then(|bytes| bytes.checked_add(2 * size_of::<Vec<isize>>()))
        .and_then(|bytes| bytes.checked_mul(stencil));
    points
        .checked_mul(128)
        .and_then(|bytes| {
            dimension
                .checked_mul(2 * size_of::<R>() + 2 * size_of::<usize>())
                .and_then(|geometry| bytes.checked_add(geometry))
        })
        .and_then(|bytes| offsets.and_then(|offsets| bytes.checked_add(offsets)))
        .and_then(|bytes| bytes.checked_add(1024))
        .ok_or_else(|| {
            Error::new(
                ErrorKind::Overflow,
                "spatial index payload allowance overflows metadata",
            )
        })
}
fn build<R: SpatialReal + KernelElement>(
    context: &KernelContext<'_>,
    inputs: &[&ResidentValue],
    metadata: Metadata,
) -> staged_compute::Result<IndexValue> {
    let dimension = metadata.axes[1].len();
    let points = metadata.axes[0].len();
    let workspace = points
        .checked_add(2)
        .and_then(|rows| rows.checked_mul(dimension))
        .and_then(|entries| entries.checked_mul(size_of::<R>()))
        .ok_or_else(|| {
            failure(Error::new(
                ErrorKind::Overflow,
                "spatial coordinate workspace overflows metadata",
            ))
        })?;
    let owner = crate::preparation::host_allocation(
        context,
        bytes::<R>(points, dimension).map_err(failure)?,
        || {
            let _scratch = crate::preparation::host_allocation(context, workspace, || Ok(()))?;
            let minimum = inputs[1]
                .storage
                .read::<R>(context)?
                .iter()
                .collect::<Vec<_>>();
            let maximum = inputs[2]
                .storage
                .read::<R>(context)?
                .iter()
                .collect::<Vec<_>>();
            let width = inputs[3].storage.read::<R>(context)?.get(0);
            let mut index = NativeSpatialIndex::new(&minimum, &maximum, width)
                .map_err(|error| failure(geometry_error(error, &metadata.axes)))?;
            let positions = inputs[0].storage.read::<R>(context)?;
            let packed;
            let values = if let Some(values) = positions.contiguous() {
                values
            } else {
                packed = positions.iter().collect::<Vec<_>>();
                &packed
            };
            index
                .rebuild(values, points)
                .map_err(|error| failure(geometry_error(error, &metadata.axes)))?;
            Ok(index)
        },
    )?;
    Ok(IndexValue {
        metadata,
        payload: Box::new(Native::<R> { owner }),
    })
}
pub(super) fn compile(
    source: &Instance<ResidentObjects>,
    slots: &[usize],
    axes: Arc<[Axis]>,
) -> Result<Instance<IndexValue>> {
    let representation = source
        .metadata()
        .get(slots[0])
        .ok_or_else(|| Error::new(ErrorKind::Execution, "missing spatial source"))?
        .representation;
    let metadata = Metadata {
        axes,
        representation,
    };
    match representation {
        "f32" => {
            crate::preparation::derive_roots(source, slots, metadata.clone(), |context, inputs| {
                build::<f32>(context, inputs, metadata)
            })
        }
        "f64" => {
            crate::preparation::derive_roots(source, slots, metadata.clone(), |context, inputs| {
                build::<f64>(context, inputs, metadata)
            })
        }
        _ => Err(Error::new(
            ErrorKind::Representation,
            "spatial coordinates must have a registered Real precision",
        )),
    }
}
impl<R: SpatialReal> Payload for Native<R> {
    fn pairs(
        &self,
        context: &KernelContext<'_>,
        axis: &Axis,
    ) -> staged_compute::Result<Vec<[Index; 2]>> {
        let index = context.host(&self.owner)?;
        let scratch_bytes = index
            .dimension()
            .checked_mul(2 * size_of::<usize>())
            .ok_or_else(|| {
                failure(Error::new(
                    ErrorKind::Overflow,
                    "spatial traversal workspace overflows metadata",
                ))
            })?;
        let _traversal = crate::preparation::host_allocation(context, scratch_bytes, || Ok(()))?;
        let mut count = Some(0usize);
        index.for_each_candidate_pair(|_, _| count = count.and_then(|count| count.checked_add(1)));
        let count = count.ok_or_else(|| {
            failure(Error::new(
                ErrorKind::Overflow,
                "spatial candidate count overflows metadata",
            ))
        })?;
        let bytes = count.checked_mul(size_of::<[Index; 2]>()).ok_or_else(|| {
            failure(Error::new(
                ErrorKind::Overflow,
                "spatial pair observation overflows metadata",
            ))
        })?;
        let _scratch = crate::preparation::host_allocation(context, bytes, || Ok(()))?;
        let mut pairs = Vec::with_capacity(count);
        index.for_each_candidate_pair(|left, right| {
            pairs.push([
                axis.index_set()
                    .at_position(left)
                    .expect("validated point ordinal"),
                axis.index_set()
                    .at_position(right)
                    .expect("validated point ordinal"),
            ])
        });
        Ok(pairs)
    }
}
struct PairObservation;
impl Observation<IndexValue> for PairObservation {
    type Output = Vec<[Index; 2]>;
    fn observe(
        &self,
        context: &KernelContext<'_>,
        value: &IndexValue,
    ) -> staged_compute::Result<Self::Output> {
        value.payload.pairs(context, &value.metadata.axes[0])
    }
}
pub(super) fn observe_pairs(index: &Instance<IndexValue>) -> Result<Vec<[Index; 2]>> {
    index.observe_with(PairObservation).map_err(execution_error)
}
pub(super) fn observe_positions(
    source: &Instance<ResidentObjects>,
    slot: usize,
) -> Result<TensorObservation> {
    Ok(
        <Tensor<Real> as crate::execution::object::Sealed>::from_observation(
            crate::preparation::observe_root(source, slot)?,
        ),
    )
}
