use super::TensorState;
use crate::{OperationFailure, Result, domain::Domain, scalar::Representation};

impl<D: Domain> TensorState<D> {
    /// Copies into explicitly chosen storage, preserving precision, indices and lifetime bounds.
    pub fn try_clone_with_storage(&self, storage: super::Storage) -> Result<Self> {
        self.derived(
            self.axes().to_vec(),
            self.representation_name(),
            crate::preparation::StorageCopyPrimitive(storage),
        )
    }
    /// Consumes on success; failure returns the original owner unchanged.
    pub fn try_into_storage(
        self,
        storage: super::Storage,
    ) -> std::result::Result<Self, Box<OperationFailure<Self>>> {
        self.try_clone_with_storage(storage)
            .map_err(|error| Box::new(OperationFailure::new(error, self)))
    }

    /// Makes an independent owner with unchanged values, indices and binding.
    pub fn try_clone(&self) -> Result<Self> {
        self.derived(
            self.axes().to_vec(),
            self.representation_name(),
            crate::preparation::CopyPrimitive,
        )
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
        self.derived::<T::Domain>(
            self.axes().to_vec(),
            std::any::type_name::<T>(),
            crate::preparation::CastPrimitive::new::<T>(exact),
        )
    }
}

impl<D: Domain> crate::ResultWriter<&super::Tensor<D>, crate::NewObject> {
    /// Defines an independent copy into the requested physical storage without a numerical cast.
    pub fn storage_conversion(self, storage: super::Storage) -> Result<super::Tensor<D>> {
        Ok(super::Tensor::from_definition(
            self.source
                .definition
                .independent_copy()?
                .with_storage(storage)?,
        ))
    }
}
