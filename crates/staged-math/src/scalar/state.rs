mod consuming;
mod operations;
use super::{Representation, Scalar};
pub use crate::preparation::{BindingReport, ObjectBinding};
use crate::{
    Result,
    execution::ExecutionContext,
    preparation::{
        InferredPreparedObject, execution_error,
        value::{NativeObservation, ObjectMetadata, ResidentValue},
    },
};
mod cartesian;
mod conversion;
mod embedding;
mod magnitude;

/// Independent host observation of one scalar, preserving its bound representation.
#[derive(Debug)]
pub struct ScalarObservation {
    /// No numerical alias escapes the backend's read-only observation scope.
    observed: NativeObservation,
}
impl ScalarObservation {
    /// Encodes this independent observation with its exact type, labels and lifetime requirements.
    pub fn encoded_object(&self) -> Result<crate::input::EncodedObject> {
        crate::input::encode_object(&self.observed.values, &self.observed.metadata)
    }
    /// Reports independent host payload size, excluding metadata and resident storage.
    pub fn byte_len(&self) -> usize {
        self.observed.values.byte_len()
    }
    /// Reports the actual representation without converting it.
    pub fn representation_name(&self) -> &'static str {
        self.observed.metadata.representation
    }
    /// Returns the one native value only when the requested representation matches.
    pub fn native_value<R: Representation>(&self) -> Result<R> {
        Ok(self.observed.values.native_values::<R>()?[0])
    }
}

/// One ready scalar owner; representation cannot be rebound and state cannot clone.
pub struct ScalarState {
    /// The same compute lifecycle used by containers, without enabling tensors.
    instance: staged_compute::Instance<ResidentValue>,
    /// Fixed logical/numerical metadata available without host observation.
    metadata: ObjectMetadata,
}
impl ScalarState {
    /// Supplies the shared compute value protocol to container scalar actions.
    pub(crate) fn instance(&self) -> Result<&staged_compute::Instance<ResidentValue>> {
        Ok(&self.instance)
    }
    /// Overwrites the scalar after validating its fixed representation and bounds.
    pub fn write_native_value<R: Representation>(&mut self, value: R) -> Result<()> {
        self.instance
            .edit_with(crate::preparation::WriteNative::full(&[value]))
            .map_err(execution_error)
    }
    /// Borrows the environment already admitted for this owner.
    pub fn execution_context(&self) -> &ExecutionContext {
        self.instance.execution_context()
    }
    /// Reports the representation fixed before initialization.
    pub fn representation_name(&self) -> &'static str {
        self.metadata.representation
    }
    /// Borrows the immutable integer lifetime requirement when present.
    pub fn integer_bounds(&self) -> Option<&super::IntegerBounds> {
        self.metadata.integer_bounds.as_ref()
    }
    /// Encodes coherent current values; compute performs any necessary observation/readback.
    pub fn encoded_object(&self) -> Result<crate::input::EncodedObject> {
        self.observe()?.encoded_object()
    }
    /// Creates an independent host observation through compute's resource scope.
    pub fn observe(&self) -> Result<ScalarObservation> {
        Ok(ScalarObservation {
            observed: self.instance.observe().map_err(execution_error)?,
        })
    }
}

/// Reusable scalar plan; independent launches share recipes rather than mutable data.
pub struct PreparedScalar {
    /// Common compiler fixes representation before any numerical initialization.
    prepared: InferredPreparedObject,
}
impl PreparedScalar {
    /// Borrows selected bindings, including any lower-layer-independent dependencies.
    pub fn binding_report(&self) -> &BindingReport {
        self.prepared.binding_report()
    }
    /// Fills one independent scalar owner with the already fixed representation.
    pub fn initialize(&self) -> Result<ScalarState> {
        Ok(ScalarState {
            instance: self.prepared.initialize()?,
            metadata: self.prepared.metadata.clone(),
        })
    }
}
impl Scalar {
    /// Resolves requirements and specializes execution without filling the scalar.
    pub fn prepare(&self, context: &ExecutionContext) -> Result<PreparedScalar> {
        Ok(PreparedScalar {
            prepared: self.definition.prepare(context)?,
        })
    }
    /// Prepares and initializes once without enabling the tensor layer.
    pub fn initialize(&self, context: &ExecutionContext) -> Result<ScalarState> {
        self.prepare(context)?.initialize()
    }
    /// Supplies a declared scalar's source at launch; independent calls create independent state.
    pub fn initialize_from(
        &self,
        source: impl crate::initialization::InitializerRecipe<Self>,
        context: &ExecutionContext,
    ) -> Result<ScalarState> {
        self.prepare_from(source, context)?.initialize()
    }
    /// Binds a late scalar source without numerical filling or the tensor layer.
    pub fn prepare_from(
        &self,
        source: impl crate::initialization::InitializerRecipe<Self>,
        context: &ExecutionContext,
    ) -> Result<PreparedScalar> {
        let source = Self::from_initializer(source)?;
        Ok(PreparedScalar {
            prepared: self.definition.prepare_from(source.definition, context)?,
        })
    }
}

impl crate::execution::object::Sealed for Scalar {
    fn observation_from(&self, observed: NativeObservation) -> Result<ScalarObservation> {
        Ok(<Self as crate::execution::object::NumericalObservation>::from_observation(observed))
    }
    fn capture(&self) -> crate::preparation::CapturedObject {
        crate::preparation::CapturedObject::new(self.definition.clone())
    }
    fn object_key(&self) -> usize {
        self.definition.key()
    }
    fn object_requirements(&self) -> crate::preparation::ObjectRequirements {
        crate::preparation::ObjectRequirements::of(&self.definition)
    }
}
impl crate::execution::object::NumericalObservation for Scalar {
    fn from_observation(
        observed: NativeObservation,
    ) -> <Self as crate::execution::MathematicalObject>::Observation {
        ScalarObservation { observed }
    }
}
impl crate::execution::MathematicalObject for Scalar {
    type Observation = ScalarObservation;
}
impl crate::execution::InitializableObject for Scalar {
    type InitialValues = Self;
}

impl<Destination> crate::WriteResultTo<Destination> for ScalarState {
    type Writer = crate::ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        crate::ResultWriter {
            source: self,
            destination,
        }
    }
}
