use super::super::{Representation, Scalar, ScalarState};
use crate::OperationFailure;
use crate::{
    Result,
    domain::{Domain, Integer},
    object::{ObjectDefinition, ObjectExpression},
};

impl<D: Domain> ScalarState<D> {
    /// Makes an independent scalar with unchanged mathematical and native binding.
    pub fn try_clone(&self) -> Result<Self> {
        let observed = self.observe()?;
        let values =
            crate::preparation::native_copy(&observed.observed.values, self.representation_name())?;
        let mut definition =
            ObjectDefinition::<D>::new([].into(), ObjectExpression::Native(values))?;
        definition.integer_bounds = self.metadata.integer_bounds;
        Scalar::from_definition(definition).initialize(self.execution_context())
    }
    /// Explicitly copies and converts into a separately bound scalar owner.
    pub fn try_clone_as<T: Representation>(&self) -> Result<ScalarState<T::Domain>> {
        self.converted::<T>(false)
    }
    /// Rejects any numerical rounding or projection that changes the value.
    pub fn try_clone_exact_as<T: Representation>(&self) -> Result<ScalarState<T::Domain>> {
        self.converted::<T>(true)
    }
    /// Returns the unchanged source owner when explicit conversion fails.
    pub fn try_into_representation<T: Representation>(
        self,
    ) -> std::result::Result<ScalarState<T::Domain>, Box<OperationFailure<Self>>> {
        self.try_clone_as::<T>()
            .map_err(|error| Box::new(OperationFailure::new(error, self)))
    }
    /// Converts directly between the two registered native representations.
    fn converted<T: Representation>(&self, exact: bool) -> Result<ScalarState<T::Domain>> {
        let observed = self.observe()?;
        let values = crate::preparation::convert::<T>(
            &observed.observed.values,
            self.representation_name(),
            exact,
        )?;
        let mut definition = ObjectDefinition::<T::Domain>::new(
            [].into(),
            ObjectExpression::Native(crate::initialization::NativeValues::new(values)),
        )?;
        if std::any::TypeId::of::<T::Domain>() == std::any::TypeId::of::<Integer>() {
            definition.integer_bounds = self.metadata.integer_bounds;
        }
        Scalar::from_definition(definition).initialize(self.execution_context())
    }
}
