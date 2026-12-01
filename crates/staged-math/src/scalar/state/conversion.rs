use super::super::{Representation, ScalarState};
use crate::{OperationFailure, Result, domain::Domain};

impl<D: Domain> ScalarState<D> {
    /// Makes an independent scalar with unchanged mathematical and native binding.
    pub fn try_clone(&self) -> Result<Self> {
        Ok(Self::from_instance(crate::preparation::ready_unary(
            &self.instance,
            &self.metadata,
            self.metadata.clone(),
            crate::preparation::CopyPrimitive,
        )?))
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
        let mut output = self.metadata.clone();
        output.representation = std::any::type_name::<T>();
        Ok(ScalarState::from_instance(crate::preparation::ready_unary(
            &self.instance,
            &self.metadata,
            output,
            crate::preparation::CastPrimitive::new::<T>(exact),
        )?))
    }
}
