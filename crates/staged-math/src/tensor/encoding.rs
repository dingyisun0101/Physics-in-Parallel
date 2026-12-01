//! Ranked restoration conveniences sit above the common encoded-source contract.
use crate::{Result, domain::Domain, input::EncodedObject, scalar::Representation};
impl EncodedObject {
    /// Binds the raw source to a tensor definition without decoding or casting values.
    pub fn tensor_definition<D: Domain>(&self) -> Result<crate::tensor::Tensor<D>> {
        Ok(crate::tensor::Tensor::from_definition(
            self.definition::<D>()?,
        ))
    }
    /// Describes an explicit conversion during initialization of a new tensor owner.
    pub fn converted_tensor_definition<T: Representation>(
        &self,
    ) -> Result<crate::tensor::Tensor<T::Domain>> {
        Ok(crate::tensor::Tensor::from_definition(
            self.converted::<T>(false)?,
        ))
    }
    /// Describes an exact tensor conversion; representation loss is an initialization error.
    pub fn exactly_converted_tensor_definition<T: Representation>(
        &self,
    ) -> Result<crate::tensor::Tensor<T::Domain>> {
        Ok(crate::tensor::Tensor::from_definition(
            self.converted::<T>(true)?,
        ))
    }

    /// Binds a two-axis encoded source as a matrix definition without decoding numbers.
    pub fn matrix_definition<D: Domain>(&self) -> Result<super::Matrix<D>> {
        super::Matrix::from_tensor(&self.tensor_definition()?)
    }
    /// Binds a one-axis encoded source as a vector definition without decoding numbers.
    pub fn vector_definition<D: Domain>(&self) -> Result<super::Vector<D>> {
        super::Vector::from_tensor(&self.tensor_definition()?)
    }
    /// Explicitly converts the source when initializing a new matrix owner.
    pub fn converted_matrix_definition<T: Representation>(
        &self,
    ) -> Result<super::Matrix<T::Domain>> {
        super::Matrix::from_tensor(&self.converted_tensor_definition::<T>()?)
    }
    /// Requires exact native round trips while restoring into a new matrix representation.
    pub fn exactly_converted_matrix_definition<T: Representation>(
        &self,
    ) -> Result<super::Matrix<T::Domain>> {
        super::Matrix::from_tensor(&self.exactly_converted_tensor_definition::<T>()?)
    }
    /// Explicitly converts the source when initializing a new vector owner.
    pub fn converted_vector_definition<T: Representation>(
        &self,
    ) -> Result<super::Vector<T::Domain>> {
        super::Vector::from_tensor(&self.converted_tensor_definition::<T>()?)
    }
    /// Requires exact native round trips while restoring into a new vector representation.
    pub fn exactly_converted_vector_definition<T: Representation>(
        &self,
    ) -> Result<super::Vector<T::Domain>> {
        super::Vector::from_tensor(&self.exactly_converted_tensor_definition::<T>()?)
    }
}
