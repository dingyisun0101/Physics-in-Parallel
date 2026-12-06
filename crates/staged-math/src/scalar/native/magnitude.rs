//! Private regression adapter for the checked scalar kernels.
use crate::scalar::{
    ScalarMagnitude, ScalarValue,
    kernel::{MagnitudeKernel, ValidatedScalar},
};
use crate::{CodomainDestination, NewObject, Result, ResultWriter, domain::Real};
impl<R: ScalarMagnitude> ResultWriter<&ScalarValue<R>, CodomainDestination<NewObject, Real>> {
    /// Computes absolute magnitude in the explicitly requested Real codomain.
    pub(crate) fn absolute_value(self) -> Result<ScalarValue<R::Real>> {
        Ok(ScalarValue::from_validated(
            crate::scalar::kernel::magnitude(self.source.value)?,
        ))
    }
    /// Computes squared magnitude with checked output representability.
    pub(crate) fn squared_magnitude(self) -> Result<ScalarValue<R::Real>> {
        Ok(ScalarValue::from_validated(
            crate::scalar::kernel::squared_magnitude(self.source.value)?,
        ))
    }
}
impl<R: ScalarMagnitude> ResultWriter<ScalarValue<R>, CodomainDestination<NewObject, Real>> {
    /// Consumes on success; magnitude overflow returns the unchanged source.
    pub(crate) fn absolute_value(
        self,
    ) -> std::result::Result<ScalarValue<R::Real>, crate::OperationFailure<ScalarValue<R>>> {
        ResultWriter {
            source: &self.source,
            destination: self.destination,
        }
        .absolute_value()
        .map_err(|error| crate::OperationFailure::new(error, self.source))
    }
    /// Consumes on success; squared-magnitude failure returns the unchanged source.
    pub(crate) fn squared_magnitude(
        self,
    ) -> std::result::Result<ScalarValue<R::Real>, crate::OperationFailure<ScalarValue<R>>> {
        ResultWriter {
            source: &self.source,
            destination: self.destination,
        }
        .squared_magnitude()
        .map_err(|error| crate::OperationFailure::new(error, self.source))
    }
}

/// Concrete supplied-destination pairs preserve fixed field widths; integers may
/// introduce either real width directly, without a provisional f32 value.
macro_rules! real_destination {
    ($source:ty=>$target:ty) => {
        impl ResultWriter<&ScalarValue<$source>, &mut ScalarValue<$target>> {
            /// Writes an intrinsic real magnitude into the explicitly typed destination.
            #[inline]
            pub(crate) fn absolute_value(self) -> Result<()> {
                let value = <$source as MagnitudeKernel<$target>>::magnitude_validated(
                    ValidatedScalar::new(self.source.value),
                )?;
                self.destination.value = value;
                Ok(())
            }
            /// Writes a checked squared magnitude; an error leaves the destination unchanged.
            #[inline]
            pub(crate) fn squared_magnitude(self) -> Result<()> {
                let magnitude = <$source as MagnitudeKernel<$target>>::magnitude_validated(
                    ValidatedScalar::new(self.source.value),
                )?;
                let value = crate::scalar::kernel::multiplication(magnitude, magnitude)?;
                self.destination.value = value;
                Ok(())
            }
        }
    };
}
/// Enumerates the same pair for every native integer width at compile time.
macro_rules! integer_destinations {($($source:ty),*)=>{$(
    real_destination!($source=>f32);real_destination!($source=>f64);
)*};}
integer_destinations!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);
real_destination!(crate::scalar::ComplexValue<f32> => f32);
real_destination!(crate::scalar::ComplexValue<f64> => f64);
