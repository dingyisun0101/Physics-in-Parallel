//! Field topology is structural metadata; numerical values retain their common tensor owner.
use super::{Field, FieldState};
use crate::{
    Result,
    serialization::{
        PreparedDeserialization, PreparedSerialization, Record, SerializationDestination,
        SerializationSource,
    },
    structure::CartesianLattice,
};
fn restore(
    record: Record,
    convert: fn(&crate::input::EncodedObject) -> Result<crate::tensor::Tensor>,
) -> Result<Field> {
    let (topology, mut objects): (CartesianLattice, _) = record.into_described("field", 1)?;
    Field::from_tensor(
        topology,
        &convert(&objects.pop().expect("checked field payload"))?,
    )
}
impl Field {
    /// Prepares topology and current values from this materialized field, including shared State ownership.
    pub fn prepare_serialization_to<'a>(
        &'a self,
        destination: impl Into<SerializationDestination<'a>>,
    ) -> Result<PreparedSerialization<'a>> {
        PreparedSerialization::new(destination, move || {
            Record::described(
                "field",
                self.topology(),
                vec![self.observe()?.encoded_object()?],
            )
        })
    }
    /// Prepares loading topology and encoded values; initialization fills one authoritative tensor.
    pub fn prepare_deserialization_from<'a>(
        source: impl Into<SerializationSource<'a>>,
    ) -> Result<PreparedDeserialization<'a, Self>> {
        PreparedDeserialization::new(source, |record| {
            restore(record, crate::input::EncodedObject::tensor_definition)
        })
    }
}
impl PreparedDeserialization<'_, Field> {
    /// Converts a new field's values explicitly while preserving the complete lattice descriptor.
    pub fn with_conversion_to<R: crate::scalar::Representation>(self) -> Result<Self> {
        self.with_conversion::<R>(|record| {
            restore(
                record,
                crate::input::EncodedObject::converted_tensor_definition::<R>,
            )
        })
    }
    /// Requires exact value round trips when the field initializes at the requested precision.
    pub fn with_exact_conversion_to<R: crate::scalar::Representation>(self) -> Result<Self> {
        self.with_conversion::<R>(|record| {
            restore(
                record,
                crate::input::EncodedObject::exactly_converted_tensor_definition::<R>,
            )
        })
    }
}
impl FieldState {
    /// Prepares saving the field's topology and one coherent numerical payload.
    pub fn prepare_serialization_to<'a>(
        &'a self,
        destination: impl Into<SerializationDestination<'a>>,
    ) -> Result<PreparedSerialization<'a>> {
        PreparedSerialization::new(destination, move || {
            Record::described(
                "field",
                self.topology(),
                vec![self.values().encoded_object()?],
            )
        })
    }
}

impl crate::execution::InputSchemaObject for Field {
    fn input_descriptor(&self) -> Result<crate::execution::InputDescriptor> {
        Ok(crate::execution::InputDescriptor {
            role: "field".into(),
            metadata: serde_json::to_value(self.topology()).map_err(|error| {
                crate::Error::new(
                    crate::ErrorKind::Domain,
                    format!("describe model field topology: {error}"),
                )
            })?,
        })
    }
    fn encode_input(
        observation: crate::tensor::TensorObservation,
    ) -> Result<crate::input::EncodedObject> {
        observation.encoded_object()
    }
    fn validate_input_descriptor(
        &self,
        descriptor: &crate::execution::InputDescriptor,
    ) -> Result<()> {
        if descriptor.role != "field" {
            return Err(crate::Error::new(
                crate::ErrorKind::Domain,
                "model field source has a different mathematical role",
            ));
        }
        let topology: CartesianLattice = serde_json::from_value(descriptor.metadata.clone())
            .map_err(|error| {
                crate::Error::new(
                    crate::ErrorKind::Domain,
                    format!("model field topology metadata is invalid: {error}"),
                )
            })?;
        crate::domain::compatible_axes(self.topology().axes(), topology.axes())?;
        if self.topology().periodic_axes() != topology.periodic_axes() {
            return Err(crate::Error::new(
                crate::ErrorKind::Indices,
                "model field input has different lattice periodicity",
            ));
        }
        Ok(())
    }
}
