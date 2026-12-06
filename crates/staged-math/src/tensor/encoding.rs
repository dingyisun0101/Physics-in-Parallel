//! Ranked restoration conveniences sit above the common encoded-source contract.
#[cfg(feature = "serde")]
use crate::scalar::Representation;
use crate::{Result, input::EncodedObject};
#[cfg(feature = "serde")]
impl EncodedObject {
    /// Binds the raw source to a tensor definition without decoding or casting values.
    pub(crate) fn tensor_definition(&self) -> Result<crate::tensor::Tensor> {
        Ok(crate::tensor::Tensor::from_definition(self.definition()?))
    }
    /// Describes an explicit conversion during initialization of a new tensor owner.
    pub(crate) fn converted_tensor_definition<T: Representation>(
        &self,
    ) -> Result<crate::tensor::Tensor> {
        Ok(crate::tensor::Tensor::from_definition(
            self.converted::<T>(false)?,
        ))
    }
    /// Describes an exact tensor conversion; representation loss is an initialization error.
    pub(crate) fn exactly_converted_tensor_definition<T: Representation>(
        &self,
    ) -> Result<crate::tensor::Tensor> {
        Ok(crate::tensor::Tensor::from_definition(
            self.converted::<T>(true)?,
        ))
    }

    /// Binds a two-axis encoded source as a matrix definition without decoding numbers.
    pub(crate) fn matrix_definition(&self) -> Result<super::Matrix> {
        super::Matrix::from_tensor(&self.tensor_definition()?)
    }
    /// Binds a one-axis encoded source as a vector definition without decoding numbers.
    pub(crate) fn vector_definition(&self) -> Result<super::Vector> {
        super::Vector::from_tensor(&self.tensor_definition()?)
    }
    /// Explicitly converts the source when initializing a new matrix owner.
    pub(crate) fn converted_matrix_definition<T: Representation>(&self) -> Result<super::Matrix> {
        super::Matrix::from_tensor(&self.converted_tensor_definition::<T>()?)
    }
    /// Requires exact native round trips while restoring into a new matrix representation.
    pub(crate) fn exactly_converted_matrix_definition<T: Representation>(
        &self,
    ) -> Result<super::Matrix> {
        super::Matrix::from_tensor(&self.exactly_converted_tensor_definition::<T>()?)
    }
    /// Explicitly converts the source when initializing a new vector owner.
    pub(crate) fn converted_vector_definition<T: Representation>(&self) -> Result<super::Vector> {
        super::Vector::from_tensor(&self.converted_tensor_definition::<T>()?)
    }
    /// Requires exact native round trips while restoring into a new vector representation.
    pub(crate) fn exactly_converted_vector_definition<T: Representation>(
        &self,
    ) -> Result<super::Vector> {
        super::Vector::from_tensor(&self.exactly_converted_tensor_definition::<T>()?)
    }
}

impl crate::initialization::InitializerRecipe<super::Tensor> for EncodedObject {
    fn define(self, axes: &[crate::domain::Axis]) -> Result<super::Tensor> {
        crate::initialization::InitializerRecipe::define(
            crate::initialization::Initializer::from(self),
            axes,
        )
    }
}
impl crate::initialization::InitializerRecipe<super::Tensor> for &EncodedObject {
    fn define(self, axes: &[crate::domain::Axis]) -> Result<super::Tensor> {
        self.clone().define(axes)
    }
}
