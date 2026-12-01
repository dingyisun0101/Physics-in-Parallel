use super::{Tensor, TensorState};
use crate::{
    OperationFailure, Result,
    domain::{Domain, Integer},
    object::{ObjectDefinition, ObjectExpression},
    scalar::Representation,
};

impl<D: Domain> TensorState<D> {
    /// Makes an independent owner with unchanged values, indices and binding.
    pub fn try_clone(&self) -> Result<Self> {
        let observed = self.observe()?;
        let values = crate::preparation::native_copy(&observed.values, self.representation_name())?;
        let mut definition =
            ObjectDefinition::<D>::new(self.axes().into(), ObjectExpression::Native(values))?;
        definition.representation = Some(self.representation_name());
        definition.integer_bounds = self.metadata.integer_bounds;
        Tensor { definition }.initialize(&self.execution_context()?)
    }
    /// Copies into an explicitly selected representation and its mathematical domain.
    pub fn try_clone_as<T: Representation>(&self) -> Result<TensorState<T::Domain>> {
        self.converted::<T>(false)
    }
    /// Copies only if every mathematical value survives an exact native round trip.
    pub fn try_clone_exact_as<T: Representation>(&self) -> Result<TensorState<T::Domain>> {
        self.converted::<T>(true)
    }
    /// Consumes on success; failure returns the unchanged original owner.
    pub fn try_into_representation<T: Representation>(
        self,
    ) -> std::result::Result<TensorState<T::Domain>, Box<OperationFailure<Self>>> {
        self.try_clone_as::<T>()
            .map_err(|error| Box::new(OperationFailure::new(error, self)))
    }
    /// Uses the same source conversion policy as native scalar values.
    fn converted<T: Representation>(&self, exact: bool) -> Result<TensorState<T::Domain>> {
        let observed = self.observe()?;
        let values =
            crate::preparation::convert::<T>(&observed.values, self.representation_name(), exact)?;
        let mut definition = ObjectDefinition::<T::Domain>::new(
            self.axes().into(),
            ObjectExpression::Native(crate::initialization::NativeValues::new(values)),
        )?;
        if std::any::TypeId::of::<T::Domain>() == std::any::TypeId::of::<Integer>() {
            definition.integer_bounds = self.metadata.integer_bounds;
        }
        Tensor { definition }.initialize(&self.execution_context()?)
    }
}
