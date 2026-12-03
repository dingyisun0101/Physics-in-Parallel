mod consuming;
mod operations;
use super::{Representation, Scalar};
pub use crate::preparation::{BindingReport, ObjectBinding};
use crate::{
    Result,
    domain::Domain,
    execution::ExecutionContext,
    preparation::{
        PreparedObject, execution_error,
        value::{NativeObservation, ObjectMetadata, ResidentValue},
    },
};
use std::marker::PhantomData;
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
    pub fn encoded_object(
        &self,
        order: crate::input::ByteOrder,
    ) -> Result<crate::input::EncodedObject> {
        crate::input::encode_object(&self.observed.values, &self.observed.metadata, order)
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
pub struct ScalarState<D: Domain> {
    /// The same compute lifecycle used by containers, without enabling tensors.
    instance: staged_compute::Instance<ResidentValue>,
    /// Fixed logical/numerical metadata available without host observation.
    metadata: ObjectMetadata,
    /// Mathematical domain is static, independently of physical representation.
    domain: PhantomData<D>,
}
impl<D: Domain> ScalarState<D> {
    /// Supplies the shared compute value protocol to container scalar actions.
    pub(crate) fn instance(&self) -> Result<&staged_compute::Instance<ResidentValue>> {
        Ok(&self.instance)
    }
    /// Overwrites the scalar after validating its fixed representation and bounds.
    pub fn write_native_value<R: Representation<Domain = D>>(&mut self, value: R) -> Result<()> {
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
    pub fn encoded_object(
        &self,
        order: crate::input::ByteOrder,
    ) -> Result<crate::input::EncodedObject> {
        self.observe()?.encoded_object(order)
    }
    /// Creates an independent host observation through compute's resource scope.
    pub fn observe(&self) -> Result<ScalarObservation> {
        Ok(ScalarObservation {
            observed: self.instance.observe().map_err(execution_error)?,
        })
    }
}

/// Reusable scalar plan; independent launches share recipes rather than mutable data.
pub struct PreparedScalar<D: Domain> {
    /// Common compiler fixes representation before any numerical initialization.
    prepared: PreparedObject<D>,
}
impl<D: Domain> PreparedScalar<D> {
    /// Borrows selected bindings, including any lower-layer-independent dependencies.
    pub fn binding_report(&self) -> &BindingReport {
        self.prepared.binding_report()
    }
    /// Fills one independent scalar owner with the already fixed representation.
    pub fn initialize(&self) -> Result<ScalarState<D>> {
        Ok(ScalarState {
            instance: self.prepared.initialize()?,
            metadata: self.prepared.metadata.clone(),
            domain: PhantomData,
        })
    }
}
impl<D: Domain> Scalar<D> {
    /// Resolves requirements and specializes execution without filling the scalar.
    pub fn prepare(&self, context: &ExecutionContext) -> Result<PreparedScalar<D>> {
        Ok(PreparedScalar {
            prepared: self.definition.prepare(context)?,
        })
    }
    /// Prepares and initializes once without enabling the tensor layer.
    pub fn initialize(&self, context: &ExecutionContext) -> Result<ScalarState<D>> {
        self.prepare(context)?.initialize()
    }
    /// Supplies a declared scalar's source at launch; independent calls create independent state.
    pub fn initialize_from(
        &self,
        source: impl crate::initialization::InitializerRecipe<Self>,
        context: &ExecutionContext,
    ) -> Result<ScalarState<D>> {
        let source = Self::from_initializer(source)?;
        PreparedScalar {
            prepared: self.definition.prepare_from(source.definition, context)?,
        }
        .initialize()
    }
}

impl<D: Domain> crate::execution::object::Sealed for Scalar<D> {
    fn capture(&self) -> crate::preparation::CapturedObject {
        crate::preparation::CapturedObject::new(self.definition.clone())
    }
    fn object_key(&self) -> usize {
        self.definition.key()
    }
    fn object_requirements(&self) -> crate::preparation::ObjectRequirements {
        crate::preparation::ObjectRequirements::of(&self.definition)
    }
    fn from_observation(
        observed: NativeObservation,
    ) -> <Self as crate::execution::MathematicalObject>::Observation {
        ScalarObservation { observed }
    }
}
impl<D: Domain> crate::execution::MathematicalObject for Scalar<D> {
    type Observation = ScalarObservation;
}

impl<D: crate::domain::Domain, Destination> crate::WriteResultTo<Destination> for ScalarState<D> {
    type Writer = crate::ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        crate::ResultWriter {
            source: self,
            destination,
        }
    }
}
