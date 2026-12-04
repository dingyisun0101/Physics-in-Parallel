//! Deferred distribution dependencies share one immutable cache per initialized graph.
use super::{
    SamplingCoordinates,
    cache::{self, CacheMetadata, CacheValue},
};
use crate::{
    Error, ErrorKind, Result,
    algorithm::random::IndexedRng,
    object::{BindingRelation, PreparedPrimitive, Primitive, StorageRule},
    preparation::{runtime::ResidentStorage, value::ObjectMetadata},
    scalar::IntegerBounds,
};

#[derive(Clone, Debug)]
pub(super) struct DistributionPrimitive {
    pub(super) total_bounds: Option<IntegerBounds>,
}
pub(super) fn total_bounds(
    source: &ObjectMetadata,
    requested: Option<IntegerBounds>,
) -> Result<IntegerBounds> {
    if let Some(bounds) = requested {
        if bounds.includes_negative_values() {
            return Err(Error::new(
                ErrorKind::Domain,
                "total weight lifetime bounds must be nonnegative",
            ));
        }
        return Ok(bounds);
    }
    let maximum = if let Some(bounds) = source.integer_bounds {
        bounds.nonnegative_maximum().ok_or_else(|| {
            Error::new(
                ErrorKind::Domain,
                "weight lifetime bounds allow no nonnegative sampling weights",
            )
        })?
    } else {
        macro_rules! native {($($native:ty),*)=>{$(if source.representation==std::any::type_name::<$native>() {return_capacity!(<$native>::MAX as u128);})*};}
        // This block returns only the endpoint; binding remains independent of the summary width.
        macro_rules! return_capacity {
            ($maximum:expr) => {{
                return summed_capacity($maximum, source.axes[0].len());
            }};
        }
        native!(
            i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
        );
        return Err(Error::new(
            ErrorKind::Domain,
            "weighted distributions require Integer weights",
        ));
    };
    summed_capacity(maximum, source.axes[0].len())
}
fn summed_capacity(maximum: u128, length: usize) -> Result<IntegerBounds> {
    let total=maximum.checked_mul(length as u128).ok_or_else(||Error::new(ErrorKind::Overflow,"weight lifetime bounds exceed u128 total capacity; supply an explicit with_total_bounds requirement"))?;
    IntegerBounds::inclusive(0..=total)
}
impl Primitive for DistributionPrimitive {
    fn name(&self) -> &'static str {
        "weighted distribution snapshot"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainKind::Integer.admissible()
    }
    fn storage(&self) -> StorageRule {
        StorageRule::Input(0)
    }
    fn integer_bounds(&self, inputs: &[Option<IntegerBounds>]) -> Option<IntegerBounds> {
        inputs[0]
    }
    fn is_run_snapshot(&self) -> bool {
        true
    }
    fn lower(
        &self,
        _output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        let metadata = CacheMetadata {
            weights: inputs[0].clone(),
            total_bounds: total_bounds(&inputs[0], self.total_bounds)?,
            requested_total_bounds: self.total_bounds,
        };
        let length = inputs[0].axes[0].len();
        Ok(Box::new(move |context, inputs| {
            Ok(ResidentStorage::from_run_snapshot(
                cache::build(context, inputs[0], &metadata)?,
                length,
            ))
        }))
    }
}
#[derive(Clone, Debug)]
pub(super) struct SamplingPrimitive {
    pub(super) random: IndexedRng,
    pub(super) coordinates: SamplingCoordinates,
    pub(super) excluded: Option<usize>,
}
#[derive(Clone, Debug)]
pub(super) struct WeightsPrimitive;
impl Primitive for WeightsPrimitive {
    fn name(&self) -> &'static str {
        "distribution weight snapshot"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainKind::Integer.admissible()
    }
    fn storage(&self) -> StorageRule {
        StorageRule::Input(0)
    }
    fn integer_bounds(&self, inputs: &[Option<IntegerBounds>]) -> Option<IntegerBounds> {
        inputs[0]
    }
    fn lower(&self, output: &ObjectMetadata, _: &[ObjectMetadata]) -> Result<PreparedPrimitive> {
        let output = output.clone();
        Ok(Box::new(move |context, inputs| {
            inputs[0]
                .storage
                .run_snapshot::<CacheValue>()?
                .weights(context, &output)
        }))
    }
}
impl Primitive for SamplingPrimitive {
    fn name(&self) -> &'static str {
        "exact Integer weighted sampling"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::Independent
    }
    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainKind::Integer.admissible()
    }
    fn operand_domains(&self, _: usize) -> crate::domain::DomainSet {
        crate::domain::DomainKind::Integer.admissible()
    }
    fn lower(&self, output: &ObjectMetadata, _: &[ObjectMetadata]) -> Result<PreparedPrimitive> {
        macro_rules! dispatch {($($native:ty),*)=>{$(if output.representation==std::any::type_name::<$native>() {
            let request=self.clone();
            return Ok(Box::new(move|context,inputs|{
                let ordinal=inputs[0].storage.run_snapshot::<CacheValue>()?.sample(context,&request.random,request.coordinates,request.excluded)?;
                let ordinal=<$native>::try_from(ordinal).map_err(|_|crate::preparation::kernel_failure(Error::new(ErrorKind::Overflow,"selected item exceeds structural ordinal capacity")))?;
                ResidentStorage::native::<$native>(context,&[],|values|{values.push(ordinal);Ok(())})
            }));
        })*};}
        dispatch!(u8, u16, u32, u64, u128, usize);
        Err(Error::new(
            ErrorKind::Representation,
            "sampled mathematical indices require an unsigned ordinal binding",
        ))
    }
}
