//! Canonical records save authoritative weights and lifetime requirements, never a Fenwick cache.
use super::{WeightedDistribution, WeightedDistributionState, cache::CacheValue};
use crate::{
    Result,
    input::EncodedObject,
    preparation::{RunSnapshot, execution_error},
    scalar::{IntegerArithmetic, IntegerBounds},
    serialization::{
        PreparedDeserialization, PreparedSerialization, Record, SerializationDestination,
        SerializationSource,
    },
    tensor::Vector,
};
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Descriptor {
    total_bounds: Option<IntegerBounds>,
}
fn restore(
    record: Record,
    convert: fn(&EncodedObject) -> Result<Vector>,
) -> Result<WeightedDistribution> {
    let (descriptor, mut weights): (Descriptor, _) =
        record.into_described("weighted-distribution", 1)?;
    let distribution = WeightedDistribution::from_weights(&convert(
        &weights.pop().expect("checked distribution payload"),
    )?)?;
    match descriptor.total_bounds {
        Some(bounds) => distribution.with_total_bounds(bounds),
        None => Ok(distribution),
    }
}
struct SourceObservation;
impl staged_compute::Observation<CacheValue> for SourceObservation {
    type Output = EncodedObject;
    fn observe(
        &self,
        context: &staged_compute::KernelContext<'_>,
        cache: &CacheValue,
    ) -> staged_compute::Result<EncodedObject> {
        crate::input::encode_object(&cache.source_snapshot(context)?, &cache.metadata.weights)
            .map_err(crate::preparation::kernel_failure)
    }
}
impl WeightedDistribution {
    /// Prepares current authoritative weights and lifetime bounds from this materialized identity.
    pub fn prepare_serialization_to<'a>(
        &'a self,
        destination: impl Into<SerializationDestination<'a>>,
    ) -> Result<PreparedSerialization<'a>> {
        PreparedSerialization::new(destination, move || {
            let observation = self.observe()?;
            Record::described(
                "weighted-distribution",
                &Descriptor {
                    total_bounds: self.total_bound_requirement(),
                },
                vec![observation.weights().encoded_object()?],
            )
        })
    }
    /// Prepares reading canonical Integer weights and total requirements; cache construction waits for initialization.
    pub fn prepare_deserialization_from<'a>(
        source: impl Into<SerializationSource<'a>>,
    ) -> Result<PreparedDeserialization<'a, Self>> {
        PreparedDeserialization::new(source, |record| {
            restore(record, |encoded| {
                Vector::from_tensor(&encoded.tensor_definition()?)
            })
        })
    }
}
impl WeightedDistributionState {
    /// Prepares saving current owned weights, item labels and lifetime bounds; the derived cache is rebuilt on load.
    pub fn prepare_serialization_to<'a>(
        &'a self,
        destination: impl Into<SerializationDestination<'a>>,
    ) -> Result<PreparedSerialization<'a>> {
        PreparedSerialization::new(destination, move || {
            let weights = self
                .instance
                .observe_with(SourceObservation)
                .map_err(execution_error)?;
            Record::described(
                "weighted-distribution",
                &Descriptor {
                    total_bounds: self.instance.metadata().requested_total_bounds,
                },
                vec![weights],
            )
        })
    }
}
impl PreparedDeserialization<'_, WeightedDistribution> {
    /// Requests one explicit new weight representation; exact nonnegative weights and total bounds are revalidated.
    pub fn with_conversion_to<R: IntegerArithmetic>(self) -> Result<Self> {
        self.with_conversion::<R>(|record| {
            restore(record, |encoded| {
                Vector::from_tensor(&encoded.converted_tensor_definition::<R>()?)
            })
        })
    }
    /// Requires exact weight round trips before rebuilding the distribution.
    pub fn with_exact_conversion_to<R: IntegerArithmetic>(self) -> Result<Self> {
        self.with_conversion::<R>(|record| {
            restore(record, |encoded| {
                Vector::from_tensor(&encoded.exactly_converted_tensor_definition::<R>()?)
            })
        })
    }
}
