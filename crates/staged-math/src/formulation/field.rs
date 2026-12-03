//! A field adds topology metadata while retaining the tensor's single numerical identity.
mod builder;
mod codomain;
mod operations;
use crate::{
    NewObject, Result, ResultWriter,
    domain::Domain,
    domain::Integer,
    execution::{ExecutionContext, MathematicalObject},
    initialization::InitializerRecipe,
    scalar::{IntegerBounds, Representation},
    structure::CartesianLattice,
    tensor::{PreparedTensor, Tensor, TensorObservation, TensorState, TensorUpdate},
};
pub use builder::FieldBuilder;

/// A field on a Cartesian topology; trailing tensor axes describe explicit value components.
/// Topology and values share mathematical arguments. No force, evolution law or scheduler is implied.
#[derive(Clone, Debug)]
pub struct Field<D: Domain> {
    topology: CartesianLattice,
    values: Tensor<D>,
}
/// Fixed first-binding plan without a filled field.
pub struct PreparedField<D: Domain> {
    topology: CartesianLattice,
    values: PreparedTensor<D>,
}
/// Independently owned initialized field with a single authoritative tensor allocation.
pub struct FieldState<D: Domain> {
    topology: CartesianLattice,
    values: TensorState<D>,
}
impl<D: Domain> Field<D> {
    /// Declares a field's lattice independently of its numerical source and precision.
    pub fn on_lattice(topology: CartesianLattice) -> FieldBuilder<D> {
        FieldBuilder::new(topology)
    }
    /// Describes initialization on every declared site without filling numbers or choosing precision.
    pub fn from_initializer(
        topology: CartesianLattice,
        initializer: impl InitializerRecipe<Tensor<D>>,
    ) -> Result<Self> {
        let values = topology.field(initializer)?;
        Ok(Self { topology, values })
    }
    /// Associates values whose leading axes exactly match the topology.
    /// Additional trailing axes explicitly describe vector/tensor components.
    pub fn from_tensor(topology: CartesianLattice, values: &Tensor<D>) -> Result<Self> {
        if values.axes().len() < topology.axes().len() {
            return Err(crate::Error::new(
                crate::ErrorKind::Indices,
                "field values have fewer arguments than their topology",
            ));
        }
        exact_axes(topology.axes(), &values.axes()[..topology.axes().len()])?;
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
    pub fn values(&self) -> &Tensor<D> {
        &self.values
    }
    /// Adds one first-binding representation requirement without converting native input.
    pub fn with_representation<R: Representation<Domain = D>>(mut self) -> Result<Self> {
        self.values = self.values.with_representation::<R>()?;
        Ok(self)
    }
    /// Resolves representation and placement without filling a field.
    pub fn prepare(&self, context: &ExecutionContext) -> Result<PreparedField<D>> {
        Ok(PreparedField {
            topology: self.topology.clone(),
            values: self.values.prepare(context)?,
        })
    }
    /// Initializes independently through the common compute owner.
    pub fn initialize(&self, context: &ExecutionContext) -> Result<FieldState<D>> {
        self.prepare(context)?.initialize()
    }
    /// Supplies declared field values at task startup through the common Tensor owner.
    pub fn initialize_from(
        &self,
        source: impl InitializerRecipe<Tensor<D>>,
        context: &ExecutionContext,
    ) -> Result<FieldState<D>> {
        Ok(FieldState {
            topology: self.topology.clone(),
            values: self.values.initialize_from(source, context)?,
        })
    }
}
impl Field<Integer> {
    /// Declares conserved/lifetime bounds before the single integer binding decision.
    pub fn with_integer_bounds(mut self, bounds: IntegerBounds) -> Result<Self> {
        self.values = self.values.with_integer_bounds(bounds)?;
        Ok(self)
    }
}
impl<D: Domain> PreparedField<D> {
    /// Reports the actual component binding and placement.
    pub fn binding_report(&self) -> &crate::execution::BindingReport {
        self.values.binding_report()
    }
    /// Fills a new field owner on every call; initialized owners do not alias each other.
    pub fn initialize(&self) -> Result<FieldState<D>> {
        Ok(FieldState {
            topology: self.topology.clone(),
            values: self.values.initialize()?,
        })
    }
}
impl<D: Domain> FieldState<D> {
    /// Borrows the topology retained at manifestation.
    pub fn topology(&self) -> &CartesianLattice {
        &self.topology
    }
    /// Borrows values with their unchanged binding; numerical operations use the common result writer.
    pub fn values(&self) -> &TensorState<D> {
        &self.values
    }
    /// Observes only this authoritative field; no second host-state mirror is retained.
    pub fn observe(&self) -> Result<TensorObservation> {
        self.values.observe()
    }
    /// Explicitly clones a field into another representation, retaining its topology.
    pub fn try_clone_as<R: Representation>(&self) -> Result<FieldState<R::Domain>> {
        Ok(FieldState {
            topology: self.topology.clone(),
            values: self.values.try_clone_as::<R>()?,
        })
    }
    /// Consumes on success; failure returns the complete original field owner.
    pub fn try_into_representation<R: Representation>(
        self,
    ) -> std::result::Result<FieldState<R::Domain>, Box<crate::OperationFailure<Self>>> {
        self.try_clone_as::<R>()
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self)))
    }
}
impl<D: Domain> ResultWriter<&Tensor<D>, &mut Field<D>> {
    /// Defines a retained assignment, preserving field topology, axes and one fixed representation.
    pub fn field_assignment(self) -> Result<TensorUpdate<D>> {
        exact_axes(self.destination.values.axes(), self.source.axes())?;
        TensorUpdate::from_assignment(&self.destination.values, self.source.clone())
    }
}
impl<D: Domain> ResultWriter<&TensorState<D>, &mut FieldState<D>> {
    /// Publishes checked values transactionally into an initialized field's existing binding.
    pub fn field_assignment(self) -> Result<()> {
        exact_axes(self.destination.values.axes(), self.source.axes())?;
        self.destination.values.assign_result(self.source)
    }
}
impl<D: Domain> ResultWriter<&Field<D>, NewObject> {
    /// Describes an independent numerical copy with the same topology and representation.
    pub fn independent_copy(self) -> Result<Field<D>> {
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
impl<D: Domain> crate::execution::object::Sealed for Field<D> {
    fn capture(&self) -> crate::preparation::CapturedObject {
        crate::execution::object::Sealed::capture(&self.values)
    }
    fn object_key(&self) -> usize {
        crate::execution::object::Sealed::object_key(&self.values)
    }
    fn object_requirements(&self) -> crate::preparation::ObjectRequirements {
        crate::execution::object::Sealed::object_requirements(&self.values)
    }
    fn from_observation(
        observation: crate::preparation::value::NativeObservation,
    ) -> <Self as MathematicalObject>::Observation {
        <Tensor<D> as crate::execution::object::Sealed>::from_observation(observation)
    }
}
impl<D: Domain> MathematicalObject for Field<D> {
    type Observation = TensorObservation;
}

fn exact_axes(topology: &[crate::domain::Axis], values: &[crate::domain::Axis]) -> Result<()> {
    if topology != values {
        return Err(crate::Error::new(
            crate::ErrorKind::Indices,
            "field value axes must exactly match its topology; relabel explicitly before assignment",
        ));
    }
    Ok(())
}
impl<D: Domain> ResultWriter<&FieldState<D>, NewObject> {
    /// Copies the numerical values into an independent owner with identical topology and binding.
    pub fn independent_copy(self) -> Result<FieldState<D>> {
        use crate::WriteResultTo;
        Ok(FieldState {
            topology: self.source.topology.clone(),
            values: (&self.source.values)
                .write_result_to(NewObject)
                .independent_copy()?,
        })
    }
}
