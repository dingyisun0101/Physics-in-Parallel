//! Private checked-conversion regression adapter.
use crate::scalar::{ExplicitConversion, NonFinitePolicy, Representation, ScalarValue};
use crate::{Error, ErrorKind, OperationFailure, Result};
impl<R: Representation, P: NonFinitePolicy> ScalarValue<R, P> {
    /// Converts only if the mathematical value can be preserved exactly.
    pub(crate) fn try_clone_exact_as<T: ExplicitConversion<R>>(&self) -> Result<ScalarValue<T, P>>
    where
        R: ExplicitConversion<T>,
    {
        let converted = T::convert_explicitly(self.value)?;
        let recovered = R::convert_explicitly(converted).map_err(|_| {
            Error::new(
                ErrorKind::Inexact,
                "requested exact conversion changes the mathematical value",
            )
        })?;
        if recovered != self.value {
            return Err(Error::new(
                ErrorKind::Inexact,
                "requested exact conversion would round the source value",
            ));
        }
        Ok(ScalarValue::from_validated(converted))
    }
    /// Copies and explicitly converts the current value into an independent binding.
    pub(crate) fn try_clone_as<T: ExplicitConversion<R>>(&self) -> Result<ScalarValue<T, P>> {
        Ok(ScalarValue::from_validated(T::convert_explicitly(
            self.value,
        )?))
    }
    /// Consumes on success; numerical failure returns the unchanged original value.
    pub(crate) fn try_into_representation<T: ExplicitConversion<R>>(
        self,
    ) -> std::result::Result<ScalarValue<T, P>, OperationFailure<Self>> {
        self.try_clone_as::<T>()
            .map_err(|error| OperationFailure::new(error, self))
    }
}
