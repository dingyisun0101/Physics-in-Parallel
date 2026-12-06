use super::ValidatedScalar;
use crate::{
    Error, ErrorKind, Result,
    scalar::{ComplexValue, ExplicitConversion, Representation},
};

/// Sealed validated-input magnitude kernel; public scalar capabilities cannot forge its proof.
pub trait MagnitudeKernel<Real: Representation>: Representation {
    /// Returns magnitude in the statically selected real component representation.
    fn magnitude_validated(value: ValidatedScalar<Self>) -> Result<Real>;
}
macro_rules! integers {($component:ty;$($kind:ty),*)=>{$(impl MagnitudeKernel<$component> for $kind {
    fn magnitude_validated(value:ValidatedScalar<Self>)->Result<$component> {
        Ok(<$component>::convert_explicitly(value.value())?.abs())
    }
})*};}
integers!(f32;
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);
integers!(f64;i8,i16,i32,i64,i128,isize,u8,u16,u32,u64,u128,usize);
macro_rules! real {($($component:ty),*)=>{$(
    impl MagnitudeKernel<$component> for $component {
        fn magnitude_validated(value:ValidatedScalar<Self>)->Result<$component> {Ok(value.value().abs())}
    }
    impl MagnitudeKernel<$component> for ComplexValue<$component> {
        fn magnitude_validated(value:ValidatedScalar<Self>)->Result<$component> {
            let value=value.value();let magnitude=value.re.hypot(value.im);
            magnitude.validate().map_err(|_|Error::new(ErrorKind::Overflow,"complex magnitude is not representable in the fixed real component precision"))?;
            Ok(magnitude)
        }
    }
)*};}
real!(f32, f64);

/// Reuses validated finite input without a second per-entry validation pass.
#[inline]
#[cfg(any(test, feature = "deferred"))]
pub(crate) fn magnitude<R: crate::scalar::ScalarMagnitude>(value: R) -> Result<R::Real> {
    R::magnitude_validated(ValidatedScalar::new(value))
}
/// Squared magnitude checks representability in the explicitly requested real codomain.
#[inline]
#[cfg(test)]
pub(in crate::scalar) fn squared_magnitude<R: crate::scalar::ScalarMagnitude>(
    value: R,
) -> Result<R::Real> {
    let magnitude = magnitude(value)?;
    super::multiplication(magnitude, magnitude)
}
