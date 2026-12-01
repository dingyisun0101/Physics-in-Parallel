use super::{
    ScalarArithmetic, ScalarValue,
    kernel::{MagnitudeKernel, ValidatedScalar},
};
use crate::{CodomainDestination, NewObject, Result, ResultWriter, domain::Real};

/// Real-valued magnitude with a statically selected result precision. Complex
/// values preserve component width. Integers explicitly included into Real use
/// f32 for a new default result; an existing real destination can select f64 directly.
pub trait ScalarMagnitude: ScalarArithmetic + MagnitudeKernel<Self::Real> {
    /// Real native result representation; no erased numerical payload is used.
    type Real: ScalarArithmetic<Domain = Real>;
    /// Validates raw input and computes its Euclidean magnitude.
    fn magnitude(self) -> Result<Self::Real> {
        self.validate()?;
        Self::magnitude_validated(ValidatedScalar::new(self))
    }
}
macro_rules! integers {($($kind:ty),*)=>{$(impl ScalarMagnitude for $kind {type Real=f32;})*};}
integers!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);
impl ScalarMagnitude for f32 {
    type Real = f32;
}
impl ScalarMagnitude for f64 {
    type Real = f64;
}
impl ScalarMagnitude for super::ComplexValue<f32> {
    type Real = f32;
}
impl ScalarMagnitude for super::ComplexValue<f64> {
    type Real = f64;
}

impl<R: ScalarMagnitude> ResultWriter<&ScalarValue<R>, CodomainDestination<NewObject, Real>> {
    /// Computes absolute magnitude in the explicitly requested Real codomain.
    pub fn absolute_value(self) -> Result<ScalarValue<R::Real>> {
        Ok(ScalarValue::from_validated(super::kernel::magnitude(
            self.source.value,
        )?))
    }
    /// Computes squared magnitude with checked output representability.
    pub fn squared_magnitude(self) -> Result<ScalarValue<R::Real>> {
        Ok(ScalarValue::from_validated(
            super::kernel::squared_magnitude(self.source.value)?,
        ))
    }
}
impl<R: ScalarMagnitude> ResultWriter<ScalarValue<R>, CodomainDestination<NewObject, Real>> {
    /// Consumes on success; magnitude overflow returns the unchanged source.
    pub fn absolute_value(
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
    pub fn squared_magnitude(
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
            pub fn absolute_value(self) -> Result<()> {
                let value = <$source as MagnitudeKernel<$target>>::magnitude_validated(
                    ValidatedScalar::new(self.source.value),
                )?;
                self.destination.value = value;
                Ok(())
            }
            /// Writes a checked squared magnitude; an error leaves the destination unchanged.
            #[inline]
            pub fn squared_magnitude(self) -> Result<()> {
                let magnitude = <$source as MagnitudeKernel<$target>>::magnitude_validated(
                    ValidatedScalar::new(self.source.value),
                )?;
                let value = super::kernel::multiplication(magnitude, magnitude)?;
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
real_destination!(super::ComplexValue<f32> => f32);
real_destination!(super::ComplexValue<f64> => f64);
