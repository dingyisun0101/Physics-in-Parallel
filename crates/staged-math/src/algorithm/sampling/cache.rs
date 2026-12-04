//! Independent admitted caches retain native weights and a separately fixed summary width.
use super::{
    SamplingCoordinates,
    mass::{self, MassIndex},
};
use crate::{
    Error, ErrorKind, Result,
    algorithm::random::IndexedRng,
    preparation::{
        KernelElement, kernel_failure as failure,
        value::{NativeSnapshot, ObjectMetadata, ResidentValue},
    },
    scalar::{IntegerArithmetic, IntegerBounds},
};
use num_traits::PrimInt;
use staged_compute::{HostAllocation, KernelContext, Value};
use std::sync::{Arc, RwLock};

#[derive(Clone, Debug, PartialEq)]
pub(super) struct CacheMetadata {
    pub(super) weights: ObjectMetadata,
    pub(super) total_bounds: IntegerBounds,
    pub(super) requested_total_bounds: Option<IntegerBounds>,
}
/// Exact host diagnostics; these discrete metadata counts are independent of numerical array storage.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DistributionSummary {
    /// Number of mathematical items, including zero-weight items.
    pub items: usize,
    /// Unchanged representation selected for the owned weights.
    pub weight_representation: &'static str,
    /// Independently selected fixed capacity of the internal partial sums.
    pub summary_representation: &'static str,
    /// Exact current Integer mass, exposed as wide host metadata without floating normalization.
    pub total_weight: u128,
}
/// Clones are private aliases used only for immutable graph dependencies or ownership transfer.
#[derive(Clone)]
pub(super) struct CacheValue {
    pub(super) metadata: CacheMetadata,
    payload: Arc<dyn WeightPayload>,
}
impl Value for CacheValue {
    type Metadata = CacheMetadata;
    type Snapshot = DistributionSummary;
    fn metadata(&self) -> CacheMetadata {
        self.metadata.clone()
    }
    fn buffers(&self) -> Vec<staged_compute::Buffer> {
        Vec::new()
    }
    fn observe(&self, context: &KernelContext<'_>) -> staged_compute::Result<DistributionSummary> {
        self.payload.summary(context, &self.metadata)
    }
}
impl crate::preparation::RunSnapshot for CacheValue {
    fn source_snapshot(
        &self,
        context: &KernelContext<'_>,
    ) -> staged_compute::Result<NativeSnapshot> {
        self.payload.snapshot(context)
    }
}
impl CacheValue {
    pub(super) fn weights(
        &self,
        context: &KernelContext<'_>,
        output: &ObjectMetadata,
    ) -> staged_compute::Result<crate::preparation::runtime::ResidentStorage> {
        self.payload.weights(context, output)
    }
    pub(super) fn converted<R: IntegerArithmetic>(
        &self,
        context: &KernelContext<'_>,
        metadata: &CacheMetadata,
        exact: bool,
    ) -> staged_compute::Result<Self> {
        use crate::object::Primitive;
        let operation = crate::preparation::CastPrimitive::new::<R>(exact)
            .prepare(
                &metadata.weights,
                std::slice::from_ref(&self.metadata.weights),
            )
            .map_err(failure)?;
        let source = ResidentValue {
            metadata: self.metadata.weights.clone(),
            storage: crate::preparation::runtime::ResidentStorage::from_run_snapshot(
                self.clone(),
                self.metadata.weights.axes[0].len(),
            ),
        };
        let converted = ResidentValue {
            metadata: metadata.weights.clone(),
            storage: operation(context, &[&source])?,
        };
        build(context, &converted, metadata)
    }
    pub(super) fn sample(
        &self,
        context: &KernelContext<'_>,
        random: &IndexedRng,
        coordinates: SamplingCoordinates,
        excluded: Option<usize>,
    ) -> staged_compute::Result<usize> {
        self.payload.sample(context, random, coordinates, excluded)
    }
    /// A graph snapshot cannot be edited through an aliased ready owner.
    pub(super) fn edit(
        &mut self,
        context: &KernelContext<'_>,
        change: Change,
        amount: &ResidentValue,
    ) -> staged_compute::Result<()> {
        if Arc::strong_count(&self.payload) != 1 {
            return Err(failure(Error::new(
                ErrorKind::Aliasing,
                "a shared distribution snapshot cannot be mutated",
            )));
        }
        self.payload.edit(context, &self.metadata, change, amount)
    }
    pub(super) fn independent_copy(
        &self,
        context: &KernelContext<'_>,
    ) -> staged_compute::Result<Self> {
        Ok(Self {
            metadata: self.metadata.clone(),
            payload: self.payload.independent_copy(context, &self.metadata)?,
        })
    }
    /// Copies into an explicitly supplied binding; values and total are checked before publication.
    pub(super) fn copy_into_binding(
        &self,
        context: &KernelContext<'_>,
        metadata: &CacheMetadata,
    ) -> staged_compute::Result<Self> {
        Ok(Self {
            metadata: metadata.clone(),
            payload: self.payload.independent_copy(context, metadata)?,
        })
    }
}
#[derive(Clone, Copy)]
pub(super) enum Change {
    Replacement(usize),
    Transfer { from: usize, to: usize },
}
trait WeightPayload: Send + Sync {
    fn weights(
        &self,
        context: &KernelContext<'_>,
        output: &ObjectMetadata,
    ) -> staged_compute::Result<crate::preparation::runtime::ResidentStorage>;
    fn summary(
        &self,
        context: &KernelContext<'_>,
        metadata: &CacheMetadata,
    ) -> staged_compute::Result<DistributionSummary>;
    fn snapshot(&self, context: &KernelContext<'_>) -> staged_compute::Result<NativeSnapshot>;
    fn sample(
        &self,
        context: &KernelContext<'_>,
        random: &IndexedRng,
        coordinates: SamplingCoordinates,
        excluded: Option<usize>,
    ) -> staged_compute::Result<usize>;
    fn edit(
        &self,
        context: &KernelContext<'_>,
        metadata: &CacheMetadata,
        change: Change,
        amount: &ResidentValue,
    ) -> staged_compute::Result<()>;
    fn independent_copy(
        &self,
        context: &KernelContext<'_>,
        metadata: &CacheMetadata,
    ) -> staged_compute::Result<Arc<dyn WeightPayload>>;
}
struct Data<C> {
    weights: Vec<C>,
    mass: Box<dyn MassIndex>,
}
struct NativeWeights<C> {
    owner: HostAllocation<RwLock<Data<C>>>,
}
fn lock_error() -> staged_compute::Error {
    failure(Error::new(
        ErrorKind::Execution,
        "sampling cache lock was poisoned",
    ))
}
fn bytes<C>(length: usize, bounds: IntegerBounds) -> Result<usize> {
    length
        .checked_mul(std::mem::size_of::<C>())
        .and_then(|weights| {
            length
                .checked_add(1)?
                .checked_mul(mass::width(bounds))?
                .checked_add(weights)
        })
        .ok_or_else(super::tree::capacity)
}
impl<C: KernelElement + IntegerArithmetic + PrimInt> WeightPayload for NativeWeights<C> {
    fn weights(
        &self,
        context: &KernelContext<'_>,
        output: &ObjectMetadata,
    ) -> staged_compute::Result<crate::preparation::runtime::ResidentStorage> {
        let cache = context
            .host(&self.owner)?
            .read()
            .map_err(|_| lock_error())?;
        crate::preparation::produce_values::<C>(context, output.storage, &output.axes, |ordinal| {
            Ok(cache.weights[ordinal])
        })
    }
    fn summary(
        &self,
        context: &KernelContext<'_>,
        metadata: &CacheMetadata,
    ) -> staged_compute::Result<DistributionSummary> {
        let cache = context
            .host(&self.owner)?
            .read()
            .map_err(|_| lock_error())?;
        Ok(DistributionSummary {
            items: cache.weights.len(),
            weight_representation: metadata.weights.representation,
            summary_representation: cache.mass.representation(),
            total_weight: cache.mass.total(),
        })
    }
    fn snapshot(&self, context: &KernelContext<'_>) -> staged_compute::Result<NativeSnapshot> {
        Ok(NativeSnapshot::new(
            context
                .host(&self.owner)?
                .read()
                .map_err(|_| lock_error())?
                .weights
                .clone(),
        ))
    }
    fn sample(
        &self,
        context: &KernelContext<'_>,
        random: &IndexedRng,
        coordinates: SamplingCoordinates,
        excluded: Option<usize>,
    ) -> staged_compute::Result<usize> {
        let cache = context
            .host(&self.owner)?
            .read()
            .map_err(|_| lock_error())?;
        let excluded = excluded
            .map(|ordinal| {
                cache
                    .weights
                    .get(ordinal)
                    .and_then(|weight| weight.to_u128())
                    .map(|weight| (ordinal, weight))
                    .ok_or_else(|| {
                        failure(Error::new(
                            ErrorKind::Indices,
                            "excluded mathematical item is outside this distribution",
                        ))
                    })
            })
            .transpose()?;
        cache
            .mass
            .select(random, coordinates, excluded)
            .map_err(failure)
    }
    fn edit(
        &self,
        context: &KernelContext<'_>,
        metadata: &CacheMetadata,
        change: Change,
        amount: &ResidentValue,
    ) -> staged_compute::Result<()> {
        let value = amount.storage.read::<C>(context)?;
        if value.len() != 1 {
            return Err(failure(Error::new(
                ErrorKind::Indices,
                "a weight change requires one scalar Integer",
            )));
        }
        let value = value.get(0);
        if value < C::zero() {
            return Err(failure(Error::new(
                ErrorKind::Domain,
                "weight changes require nonnegative Integers",
            )));
        }
        let wide = value
            .to_u128()
            .ok_or_else(|| failure(super::tree::capacity()))?;
        let mut cache = context
            .host(&self.owner)?
            .write()
            .map_err(|_| lock_error())?;
        let validate = |weight: C| -> staged_compute::Result<()> {
            if metadata
                .weights
                .integer_bounds
                .is_some_and(|bounds| !bounds.contains(weight))
            {
                return Err(failure(Error::new(
                    ErrorKind::Domain,
                    "weight change violates the fixed weight lifetime bounds",
                )));
            }
            Ok(())
        };
        match change {
            Change::Replacement(ordinal) => {
                validate(value)?;
                let previous = cache.weights[ordinal]
                    .to_u128()
                    .expect("nonnegative weights");
                let total = cache
                    .mass
                    .total()
                    .checked_sub(previous)
                    .and_then(|remaining| remaining.checked_add(wide))
                    .ok_or_else(|| failure(super::tree::capacity()))?;
                if total == 0 || !metadata.total_bounds.contains(total) {
                    return Err(failure(Error::new(
                        ErrorKind::Domain,
                        "weight replacement violates the positive total or fixed total lifetime bounds",
                    )));
                }
                cache
                    .mass
                    .replace(ordinal, previous, wide)
                    .map_err(failure)?;
                cache.weights[ordinal] = value;
            }
            Change::Transfer { from, to } => {
                if value > cache.weights[from] {
                    return Err(failure(Error::new(
                        ErrorKind::Domain,
                        "weight transfer exceeds its source balance",
                    )));
                }
                if from == to || value == C::zero() {
                    return Ok(());
                }
                let debit = cache.weights[from] - value;
                let credit = cache.weights[to].checked_add(&value).ok_or_else(|| {
                    failure(Error::new(
                        ErrorKind::Overflow,
                        "weight transfer exceeds the fixed weight representation",
                    ))
                })?;
                validate(debit)?;
                validate(credit)?;
                cache.mass.transfer(from, to, wide).map_err(failure)?;
                cache.weights[from] = debit;
                cache.weights[to] = credit;
            }
        }
        Ok(())
    }
    fn independent_copy(
        &self,
        context: &KernelContext<'_>,
        metadata: &CacheMetadata,
    ) -> staged_compute::Result<Arc<dyn WeightPayload>> {
        let cache = context
            .host(&self.owner)?
            .read()
            .map_err(|_| lock_error())?;
        if !metadata.total_bounds.contains(cache.mass.total())
            || cache.weights.iter().any(|&weight| {
                metadata
                    .weights
                    .integer_bounds
                    .is_some_and(|bounds| !bounds.contains(weight))
            })
        {
            return Err(failure(Error::new(
                ErrorKind::Domain,
                "copied distribution violates the destination's fixed weight or total lifetime bounds",
            )));
        }
        let owner = crate::preparation::host_allocation(
            context,
            bytes::<C>(cache.weights.len(), metadata.total_bounds).map_err(failure)?,
            || {
                Ok(RwLock::new(Data {
                    weights: cache.weights.clone(),
                    mass: if cache.mass.representation()
                        == metadata.total_bounds.representation_name()
                    {
                        cache.mass.clone_index()
                    } else {
                        mass::build(&cache.weights, metadata.total_bounds).map_err(failure)?
                    },
                }))
            },
        )?;
        Ok(Arc::new(NativeWeights::<C> { owner }))
    }
}
pub(super) fn build(
    context: &KernelContext<'_>,
    source: &ResidentValue,
    metadata: &CacheMetadata,
) -> staged_compute::Result<CacheValue> {
    fn typed<C: KernelElement + IntegerArithmetic + PrimInt>(
        context: &KernelContext<'_>,
        source: &ResidentValue,
        metadata: &CacheMetadata,
    ) -> staged_compute::Result<CacheValue> {
        let source = source.storage.read::<C>(context)?;
        let owner = crate::preparation::host_allocation(
            context,
            bytes::<C>(source.len(), metadata.total_bounds).map_err(failure)?,
            || {
                let mut weights = Vec::with_capacity(source.len());
                for (ordinal, weight) in source.iter().enumerate() {
                    if weight < C::zero() {
                        return Err(failure(Error::new(
                            ErrorKind::Domain,
                            format!(
                                "sampling weight at mathematical item {:?} is negative",
                                metadata.weights.axes[0]
                                    .index_set()
                                    .at_position(ordinal)
                                    .map_err(failure)?
                            ),
                        )));
                    }
                    weights.push(weight);
                }
                let mass = mass::build(&weights, metadata.total_bounds).map_err(failure)?;
                if mass.total() == 0 || !metadata.total_bounds.contains(mass.total()) {
                    return Err(failure(Error::new(
                        ErrorKind::Domain,
                        "sampling weights require a positive total within fixed lifetime bounds",
                    )));
                }
                Ok(RwLock::new(Data { weights, mass }))
            },
        )?;
        Ok(CacheValue {
            metadata: metadata.clone(),
            payload: Arc::new(NativeWeights::<C> { owner }),
        })
    }
    macro_rules! dispatch {($($native:ty),*)=>{$(if source.metadata.representation==std::any::type_name::<$native>(){return typed::<$native>(context,source,metadata);})*};}
    dispatch!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
    Err(failure(Error::new(
        ErrorKind::Domain,
        "weighted distributions require Integer weights",
    )))
}
