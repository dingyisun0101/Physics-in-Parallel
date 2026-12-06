use super::{
    ScalarArithmetic,
    kernel::{MagnitudeKernel, ValidatedScalar},
};
use crate::{Result, domain::Real};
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
