//! Save authoritative positions and geometry; derived nonperiodic cell memberships are rebuilt.
use super::{SpatialIndex, SpatialIndexState, SpatialReal};
use crate::{
    Result,
    input::EncodedObject,
    scalar::Scalar,
    serialization::{
        PreparedDeserialization, PreparedSerialization, Record, SerializationDestination,
        SerializationSource,
    },
    tensor::{Tensor, Vector},
};

/// Restores four roles in fixed order, validating dimensions and component indices without filling values.
fn restore(
    record: Record,
    tensor: fn(&EncodedObject) -> Result<Tensor>,
    vector: fn(&EncodedObject) -> Result<Vector>,
    scalar: fn(&EncodedObject) -> Result<Scalar>,
) -> Result<SpatialIndex> {
    let ((), objects) = record.into_described("spatial_index", 4)?;
    SpatialIndex::new(
        &tensor(&objects[0])?,
        &vector(&objects[1])?,
        &vector(&objects[2])?,
        &scalar(&objects[3])?,
    )
}
impl SpatialIndex {
    /// Prepares a coherent save of this materialized index's four authoritative inputs.
    pub fn prepare_serialization_to<'a>(
        &'a self,
        destination: impl Into<SerializationDestination<'a>>,
    ) -> Result<PreparedSerialization<'a>> {
        PreparedSerialization::new(destination, move || {
            crate::execution::with_object_state(self, snapshot)
        })
    }
    /// Prepares reading positions, bounds and cell width; numerical geometry is checked at initialization.
    pub fn prepare_deserialization_from<'a>(
        source: impl Into<SerializationSource<'a>>,
    ) -> Result<PreparedDeserialization<'a, Self>> {
        PreparedDeserialization::new(source, |record| {
            restore(
                record,
                EncodedObject::tensor_definition,
                EncodedObject::vector_definition,
                EncodedObject::scalar_definition,
            )
        })
    }
}
impl SpatialIndexState {
    /// Prepares one coherent snapshot of all four inputs, excluding derived candidate lists and cell caches.
    pub fn prepare_serialization_to<'a>(
        &'a self,
        destination: impl Into<SerializationDestination<'a>>,
    ) -> Result<PreparedSerialization<'a>> {
        PreparedSerialization::new(destination, move || snapshot(self))
    }
}

/// Capture all geometry and position inputs in one compute observation.
fn snapshot(state: &SpatialIndexState) -> Result<Record> {
    let inputs = crate::preparation::observe_roots(&state.source, &state.slots)?;
    let objects = inputs
        .iter()
        .map(|input| crate::input::encode_object(&input.values, &input.metadata))
        .collect::<Result<_>>()?;
    Record::described("spatial_index", &(), objects)
}
impl PreparedDeserialization<'_, SpatialIndex> {
    /// Chooses one explicit new Real precision for every coordinate and geometry input.
    pub fn with_conversion_to<R: SpatialReal>(self) -> Result<Self> {
        self.with_conversion::<R>(|record| {
            restore(
                record,
                EncodedObject::converted_tensor_definition::<R>,
                EncodedObject::converted_vector_definition::<R>,
                EncodedObject::converted_scalar_definition::<R>,
            )
        })
    }
    /// Requires exact round trips for all four inputs before rebuilding the spatial cache.
    pub fn with_exact_conversion_to<R: SpatialReal>(self) -> Result<Self> {
        self.with_conversion::<R>(|record| {
            restore(
                record,
                EncodedObject::exactly_converted_tensor_definition::<R>,
                EncodedObject::exactly_converted_vector_definition::<R>,
                EncodedObject::exactly_converted_scalar_definition::<R>,
            )
        })
    }
}
