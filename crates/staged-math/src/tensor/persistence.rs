//! Container roles use the common canonical codec without exposing native type labels.
use super::{
    Matrix, MatrixObservation, MatrixState, Tensor, TensorObservation, TensorState, Vector,
    VectorObservation, VectorState,
};
use crate::{
    Result,
    serialization::{
        PreparedDeserialization, PreparedSerialization, Record, SerializationDestination,
        SerializationSource,
    },
};
macro_rules! role {
    ($object:ty,$state:ty,$observation:ty,$name:literal,$restore:ident,$convert:ident,$exact:ident) => {
        impl $object {
            /// Prepares writing this materialized identity, including an alias owned by a State.
            pub fn prepare_serialization_to<'a>(
                &'a self,
                destination: impl Into<SerializationDestination<'a>>,
            ) -> Result<PreparedSerialization<'a>> {
                PreparedSerialization::new(destination, move || {
                    Ok(Record::single($name, self.observe()?.encoded_object()?))
                })
            }
            /// Prepares a canonical source; execution returns a definition retaining encoded values.
            pub fn prepare_deserialization_from<'a>(
                source: impl Into<SerializationSource<'a>>,
            ) -> Result<PreparedDeserialization<'a, Self>> {
                PreparedDeserialization::new(source, |record| record.into_single($name)?.$restore())
            }
        }
        impl crate::execution::InputSchemaObject for $object {
            fn input_descriptor(&self) -> Result<crate::execution::InputDescriptor> {
                Ok(crate::execution::InputDescriptor {
                    role: $name.into(),
                    metadata: serde_json::Value::Null,
                })
            }
            fn encode_input(observation: $observation) -> Result<crate::input::EncodedObject> {
                observation.encoded_object()
            }
        }
        impl PreparedDeserialization<'_, $object> {
            /// Describes explicit launch-time conversion, preserving mathematical indices and storage.
            pub fn with_conversion_to<R: crate::scalar::Representation>(self) -> Result<Self> {
                self.with_conversion::<R>(|record| record.into_single($name)?.$convert::<R>())
            }
            /// Requires every entry to survive an exact numerical round trip at initialization.
            pub fn with_exact_conversion_to<R: crate::scalar::Representation>(
                self,
            ) -> Result<Self> {
                self.with_conversion::<R>(|record| record.into_single($name)?.$exact::<R>())
            }
        }
        impl $state {
            /// Prepares a canonical write; execution observes one coherent current owner.
            pub fn prepare_serialization_to<'a>(
                &'a self,
                destination: impl Into<SerializationDestination<'a>>,
            ) -> Result<PreparedSerialization<'a>> {
                PreparedSerialization::new(destination, move || {
                    Ok(Record::single($name, self.encoded_object()?))
                })
            }
        }
        impl $observation {
            /// Prepares writing this independent observation without another numerical readback.
            pub fn prepare_serialization_to<'a>(
                &'a self,
                destination: impl Into<SerializationDestination<'a>>,
            ) -> Result<PreparedSerialization<'a>> {
                PreparedSerialization::new(destination, move || {
                    Ok(Record::single($name, self.encoded_object()?))
                })
            }
        }
    };
}
role!(
    Tensor,
    TensorState,
    TensorObservation,
    "tensor",
    tensor_definition,
    converted_tensor_definition,
    exactly_converted_tensor_definition
);
role!(
    Vector,
    VectorState,
    VectorObservation,
    "vector",
    vector_definition,
    converted_vector_definition,
    exactly_converted_vector_definition
);
role!(
    Matrix,
    MatrixState,
    MatrixObservation,
    "matrix",
    matrix_definition,
    converted_matrix_definition,
    exactly_converted_matrix_definition
);
