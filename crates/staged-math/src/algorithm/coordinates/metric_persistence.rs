//! One canonical metric record retains the space and exact coefficient dtype, excluding recomputable certificates.
use super::{MetricTensor, MetricTensorState};
use crate::{
    Result,
    serialization::{
        PreparedDeserialization, PreparedSerialization, Record, SerializationDestination,
        SerializationSource,
    },
    structure::CoordinateSpace,
    tensor::Matrix,
};

fn snapshot(metric: &MetricTensorState) -> Result<Record> {
    Record::described(
        "metric_tensor",
        &metric.space,
        vec![metric.coefficients.encoded_object()?],
    )
}
fn restore(
    record: Record,
    decode: fn(&crate::input::EncodedObject) -> Result<Matrix>,
) -> Result<MetricTensor> {
    let (space, mut objects): (CoordinateSpace, _) = record.into_described("metric_tensor", 1)?;
    MetricTensor::from_coefficients(
        space,
        decode(&objects.pop().expect("checked metric payload"))?,
        false,
    )
}
impl MetricTensor {
    /// Prepares a coherent canonical save; I/O occurs only when the prepared write executes.
    pub fn prepare_serialization_to<'a>(
        &'a self,
        destination: impl Into<SerializationDestination<'a>>,
    ) -> Result<PreparedSerialization<'a>> {
        PreparedSerialization::new(destination, move || {
            Record::described(
                "metric_tensor",
                &self.space,
                vec![self.observe()?.encoded_object()?],
            )
        })
    }
    /// Retains the canonical source endpoint; reading binds metadata and keeps numerical decoding deferred.
    pub fn prepare_deserialization_from<'a>(
        source: impl Into<SerializationSource<'a>>,
    ) -> Result<PreparedDeserialization<'a, Self>> {
        PreparedDeserialization::new(source, |record| {
            restore(record, crate::input::EncodedObject::matrix_definition)
        })
    }
}
impl MetricTensorState {
    /// Prepares the same canonical format as an in-place materialized metric.
    pub fn prepare_serialization_to<'a>(
        &'a self,
        destination: impl Into<SerializationDestination<'a>>,
    ) -> Result<PreparedSerialization<'a>> {
        PreparedSerialization::new(destination, move || snapshot(self))
    }
}
impl PreparedDeserialization<'_, MetricTensor> {
    /// Explicitly converts new coefficient values and revalidates the metric at initialization.
    pub fn with_conversion_to<R: crate::scalar::Representation>(self) -> Result<Self> {
        self.with_conversion::<R>(|record| {
            restore(
                record,
                crate::input::EncodedObject::converted_matrix_definition::<R>,
            )
        })
    }
    /// Requires exact coefficient round trips when requesting another representation.
    pub fn with_exact_conversion_to<R: crate::scalar::Representation>(self) -> Result<Self> {
        self.with_conversion::<R>(|record| {
            restore(
                record,
                crate::input::EncodedObject::exactly_converted_matrix_definition::<R>,
            )
        })
    }
}
