//! Private regression adapter for the checked scalar kernels.
use crate::scalar::{ScalarEmbedding, ScalarSquareRoot, ScalarValue};
use crate::{CodomainDestination, NewObject, Result, ResultWriter, domain::NumericDomain};
impl<R: ScalarEmbedding<D>, D: NumericDomain>
    ResultWriter<&ScalarValue<R>, CodomainDestination<NewObject, D>>
{
    /// Includes a native value into the requested domain as an independent scalar.
    pub(crate) fn domain_embedding(self) -> Result<ScalarValue<R::Output>> {
        ScalarValue::try_from_native(self.source.native_value().embed_in_domain()?)
    }
    /// Computes the principal square root after the explicit domain inclusion.
    pub(crate) fn square_root(self) -> Result<ScalarValue<R::Output>>
    where
        R::Output: ScalarSquareRoot,
    {
        let value = self.domain_embedding()?;
        ResultWriter {
            source: &value,
            destination: NewObject,
        }
        .square_root()
    }
}
impl<R: ScalarEmbedding<D>, D: NumericDomain>
    ResultWriter<ScalarValue<R>, CodomainDestination<NewObject, D>>
{
    /// Consumes on success; an unrepresentable embedding returns the original value.
    pub(crate) fn domain_embedding(
        self,
    ) -> std::result::Result<ScalarValue<R::Output>, crate::OperationFailure<ScalarValue<R>>> {
        ResultWriter {
            source: &self.source,
            destination: self.destination,
        }
        .domain_embedding()
        .map_err(|error| crate::OperationFailure::new(error, self.source))
    }
    /// Consumes on success; a failed square root returns the original value.
    pub(crate) fn square_root(
        self,
    ) -> std::result::Result<ScalarValue<R::Output>, crate::OperationFailure<ScalarValue<R>>>
    where
        R::Output: ScalarSquareRoot,
    {
        ResultWriter {
            source: &self.source,
            destination: self.destination,
        }
        .square_root()
        .map_err(|error| crate::OperationFailure::new(error, self.source))
    }
}
