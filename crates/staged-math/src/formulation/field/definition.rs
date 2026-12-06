//! Topological field declarations and their single numerical owner.
use super::*;

/// A field on a Cartesian topology; trailing tensor axes describe explicit value components.
/// Topology and values share mathematical arguments. No force, evolution law or scheduler is implied.
#[derive(Clone, Debug)]
pub struct Field {
    pub(super) topology: CartesianLattice,
    pub(super) values: Tensor,
}
/// Fixed first-binding plan without a filled field.
pub struct PreparedField {
    pub(super) topology: CartesianLattice,
    pub(super) values: PreparedTensor,
}
/// Independently owned initialized field with a single authoritative tensor allocation.
pub struct FieldState {
    pub(super) topology: CartesianLattice,
    pub(super) values: TensorState,
}
impl Field {
    /// Declares lattice sites and trailing component axes without a numerical value recipe.
    pub fn declare(
        topology: CartesianLattice,
        component_axes: impl IntoIterator<Item = crate::domain::Axis>,
    ) -> Result<Self> {
        let axes = topology
            .axes()
            .iter()
            .cloned()
            .chain(component_axes)
            .collect::<Vec<_>>();
        let values = Tensor::declare(axes)?;
        Self::from_tensor(topology, &values)
    }
    /// Attaches deferred values in place while preserving the field's topology and identity.
    pub fn with_initializer(&mut self, recipe: impl InitializerRecipe<Tensor>) -> Result<()> {
        crate::execution::ensure_unmaterialized(self)?;
        self.values.with_initializer(recipe)
    }
    /// Associates values whose leading ordered index sets match the topology.
    /// Optional local argument names may differ without changing the domain.
    /// Additional trailing axes explicitly describe vector/tensor components.
    pub fn from_tensor(topology: CartesianLattice, values: &Tensor) -> Result<Self> {
        if values.axes().len() < topology.axes().len() {
            return Err(crate::Error::new(
                crate::ErrorKind::Indices,
                "field values have fewer arguments than their topology",
            ));
        }
        compatible_value_axes(topology.axes(), &values.axes()[..topology.axes().len()])?;
        Ok(Self {
            topology,
            values: values.clone(),
        })
    }
    /// Borrows topology without choosing the field's representation.
    pub fn topology(&self) -> &CartesianLattice {
        &self.topology
    }
    /// Borrows the ordinary mathematical tensor; views and expressions retain this identity.
    pub fn values(&self) -> &Tensor {
        &self.values
    }
    /// Adds one first-binding representation requirement without converting native input.
    pub fn with_representation<R: Representation>(mut self) -> Result<Self> {
        crate::execution::ensure_unmaterialized(&self)?;
        self.values = self.values.with_representation::<R>()?;
        Ok(self)
    }
    /// Selects the common tensor storage before first binding; initialized owners cannot be rebound.
    pub fn with_storage(mut self, storage: crate::tensor::Storage) -> Result<Self> {
        crate::execution::ensure_unmaterialized(&self)?;
        self.values = self.values.with_storage(storage)?;
        Ok(self)
    }
    /// Resolves representation and placement without filling a field.
    pub fn prepare(&self, context: &ExecutionContext) -> Result<PreparedField> {
        Ok(PreparedField {
            topology: self.topology.clone(),
            values: self.values.prepare(context)?,
        })
    }
    /// Initializes independently through the common compute owner.
    pub fn instantiate(&self, context: &ExecutionContext) -> Result<FieldState> {
        self.prepare(context)?.instantiate()
    }
    /// Binds late field values and reports their requirements without numerical filling.
    pub fn prepare_from(
        &self,
        source: impl InitializerRecipe<Tensor>,
        context: &ExecutionContext,
    ) -> Result<PreparedField> {
        Ok(PreparedField {
            topology: self.topology.clone(),
            values: self.values.prepare_from(source, context)?,
        })
    }
}
impl Field {
    /// Declares conserved/lifetime bounds before the single integer binding decision.
    pub fn with_integer_bounds(mut self, bounds: IntegerBounds) -> Result<Self> {
        crate::execution::ensure_unmaterialized(&self)?;
        self.values = self.values.with_integer_bounds(bounds)?;
        Ok(self)
    }
}
impl PreparedField {
    /// Reports the actual component binding and placement.
    pub fn binding_report(&self) -> &crate::execution::BindingReport {
        self.values.binding_report()
    }
    /// Fills a new field owner on every call; initialized owners do not alias each other.
    pub fn instantiate(&self) -> Result<FieldState> {
        Ok(FieldState {
            topology: self.topology.clone(),
            values: self.values.instantiate()?,
        })
    }
}
impl FieldState {
    /// Reports the authoritative tensor's fixed storage without numerical observation.
    pub fn storage(&self) -> crate::tensor::Storage {
        self.values.storage()
    }
    /// Borrows the topology retained at manifestation.
    pub fn topology(&self) -> &CartesianLattice {
        &self.topology
    }
    /// Borrows values with their unchanged binding; numerical operations use the common result writer.
    pub fn values(&self) -> &TensorState {
        &self.values
    }
    /// Observes only this authoritative field; no second host-state mirror is retained.
    pub fn observe(&self) -> Result<TensorObservation> {
        self.values.observe()
    }
    /// Explicitly clones a field into another representation, retaining its topology.
    pub fn try_clone_as<R: Representation>(&self) -> Result<FieldState> {
        Ok(FieldState {
            topology: self.topology.clone(),
            values: self.values.try_clone_as::<R>()?,
        })
    }
    /// Consumes on success; failure returns the complete original field owner.
    pub fn try_into_representation<R: Representation>(
        self,
    ) -> std::result::Result<FieldState, Box<crate::OperationFailure<Self>>> {
        self.try_clone_as::<R>()
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self)))
    }
}
impl ResultWriter<&Tensor, &mut Field> {
    /// Defines a retained assignment, preserving field topology, axes and one fixed representation.
    pub fn field_assignment(self) -> Result<TensorUpdate> {
        compatible_value_axes(self.destination.values.axes(), self.source.axes())?;
        TensorUpdate::from_assignment(&self.destination.values, self.source.clone())
    }
}
impl ResultWriter<&TensorState, &mut FieldState> {
    /// Publishes checked values transactionally into an initialized field's existing binding.
    pub fn field_assignment(self) -> Result<()> {
        compatible_value_axes(self.destination.values.axes(), self.source.axes())?;
        self.destination.values.assign_result(self.source)
    }
}
impl ResultWriter<&Field, NewObject> {
    /// Describes an independent numerical copy with the same topology and representation.
    pub fn independent_copy(self) -> Result<Field> {
        use crate::WriteResultTo;
        Ok(Field {
            topology: self.source.topology.clone(),
            values: self
                .source
                .values()
                .write_result_to(NewObject)
                .independent_copy()?,
        })
    }
}
impl crate::execution::object::Sealed for Field {
    fn observation_from(
        &self,
        observed: crate::preparation::value::NativeObservation,
    ) -> Result<TensorObservation> {
        crate::execution::object::Sealed::observation_from(&self.values, observed)
    }
    fn capture(&self) -> crate::preparation::CapturedObject {
        crate::execution::object::Sealed::capture(&self.values)
    }
    fn object_key(&self) -> usize {
        crate::execution::object::Sealed::object_key(&self.values)
    }
    fn object_requirements(&self) -> crate::preparation::ObjectRequirements {
        crate::execution::object::Sealed::object_requirements(&self.values)
    }
}
impl crate::execution::object::NumericalObservation for Field {
    fn from_observation(
        observation: crate::preparation::value::NativeObservation,
    ) -> <Self as MathematicalObject>::Observation {
        <Tensor as crate::execution::object::NumericalObservation>::from_observation(observation)
    }
}
impl MathematicalObject for Field {
    type Observation = TensorObservation;
}
impl crate::execution::InitializableObject for Field {
    type InitialValues = Tensor;
}

pub(super) fn compatible_value_axes(
    topology: &[crate::domain::Axis],
    values: &[crate::domain::Axis],
) -> Result<()> {
    crate::domain::compatible_axes(topology, values).map_err(|error| {
        crate::Error::new(
            error.kind(),
            format!("field value arguments are incompatible: {error}"),
        )
    })
}
impl ResultWriter<&FieldState, NewObject> {
    /// Copies the numerical values into an independent owner with identical topology and binding.
    pub fn independent_copy(self) -> Result<FieldState> {
        use crate::WriteResultTo;
        Ok(FieldState {
            topology: self.source.topology.clone(),
            values: (&self.source.values)
                .write_result_to(NewObject)
                .independent_copy()?,
        })
    }
}

crate::execution::materializable_role!(
    Field,
    FieldState,
    |self| &self.values.definition,
    |state| Ok(state.observe()?.into_native())
);

impl Field {
    /// Observes this object after successful in-place materialization.
    pub fn observe(&self) -> crate::Result<crate::tensor::TensorObservation> {
        crate::execution::object::Sealed::observation_from(
            self,
            crate::execution::observe_object(self)?,
        )
    }
}

impl Field {
    /// Rewraps an already validated mathematical result while creating a fresh lifecycle.
    pub(super) fn from_values(topology: CartesianLattice, values: Tensor) -> Self {
        Self { topology, values }
    }
}
impl FieldState {
    /// Rewraps a numerical result without copying its authoritative owner.
    pub(super) fn from_values(topology: CartesianLattice, values: TensorState) -> Self {
        Self { topology, values }
    }
}
