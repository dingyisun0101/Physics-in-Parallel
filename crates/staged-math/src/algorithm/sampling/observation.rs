//! Collection observations retain the distribution role and an independent native weight snapshot.
use super::{DistributionSummary, WeightedDistribution};
use crate::{
    Result,
    execution::{
        MathematicalObject,
        object::{NumericalObservation, Sealed},
    },
    preparation::{CapturedObject, ObjectRequirements, value::NativeObservation},
    tensor::{Vector, VectorObservation},
};

/// Independent observation of a distribution; numerical arrays preserve their native weight representation.
pub struct DistributionObservation {
    weights: VectorObservation,
    summary: DistributionSummary,
}
impl DistributionObservation {
    /// Borrows the exact authoritative weights in mathematical item order, including labels and storage metadata.
    pub fn weights(&self) -> &VectorObservation {
        &self.weights
    }
    /// Borrows exact discrete diagnostics; this is not a mutable cache or a resident alias.
    pub fn summary(&self) -> &DistributionSummary {
        &self.summary
    }
}
impl Sealed for WeightedDistribution {
    fn capture(&self) -> CapturedObject {
        CapturedObject::new(self.definition.clone())
    }
    fn object_key(&self) -> usize {
        self.definition.key()
    }
    fn object_requirements(&self) -> ObjectRequirements {
        ObjectRequirements::of(&self.definition)
    }
    fn observation_from(&self, observed: NativeObservation) -> Result<DistributionObservation> {
        fn total<C: crate::scalar::IntegerArithmetic + num_traits::PrimInt>(
            observed: &NativeObservation,
        ) -> Result<u128> {
            observed
                .values
                .native_values::<C>()?
                .iter()
                .try_fold(0_u128, |sum, weight| {
                    sum.checked_add(weight.to_u128().ok_or_else(super::tree::capacity)?)
                        .ok_or_else(super::tree::capacity)
                })
        }
        let mut mass = None;
        macro_rules! dispatch {($($native:ty),*)=>{$(if observed.metadata.representation==std::any::type_name::<$native>(){mass=Some(total::<$native>(&observed)?);})*};}
        dispatch!(
            i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
        );
        let summary = DistributionSummary {
            items: self.item_axis().len(),
            weight_representation: observed.metadata.representation,
            summary_representation: super::primitive::total_bounds(
                &observed.metadata,
                self.total_bound_requirement(),
            )?
            .representation_name(),
            total_weight: mass.ok_or_else(super::tree::capacity)?,
        };
        Ok(DistributionObservation {
            weights: <Vector as NumericalObservation>::from_observation(observed),
            summary,
        })
    }
}
impl MathematicalObject for WeightedDistribution {
    type Observation = DistributionObservation;
}
