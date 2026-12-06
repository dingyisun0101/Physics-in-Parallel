use crate::{
    Error, ErrorKind, Result,
    scalar::{ComplexValue, Representation, ScalarAbsoluteValue},
};

/// Unforgeable finite/IEEE input proof; the selected operation enforces its output policy.
#[repr(transparent)]
pub struct ValidatedScalar<R> {
    value: R,
}
impl<R> ValidatedScalar<R> {
    pub(in crate::scalar) fn new(value: R) -> Self {
        Self { value }
    }
    pub(in crate::scalar) fn value(self) -> R {
        self.value
    }
}
/// Sealed ordered-domain absolute value consumes a validated operand.
pub trait AbsoluteValueKernel: Representation {
    /// Rejects an integer absolute value that does not fit the fixed representation.
    fn absolute_value_validated(value: ValidatedScalar<Self>) -> Result<Self>;
}
/// Sealed field square root; negative real values report a domain error.
pub trait SquareRootKernel: Representation {
    /// Computes a checked principal square root in the unchanged field.
    fn square_root_validated(value: ValidatedScalar<Self>) -> Result<Self>;
}
#[inline]
#[cfg(any(test, feature = "deferred"))]
pub(crate) fn negation<R: crate::scalar::ScalarArithmetic>(value: R) -> Result<R> {
    R::negation_validated(ValidatedScalar::new(value))
}
#[inline]
#[cfg(any(test, feature = "deferred"))]
pub(crate) fn conjugation<R: crate::scalar::ScalarArithmetic>(value: R) -> Result<R> {
    R::conjugation_validated(ValidatedScalar::new(value))
}
#[inline]
#[cfg(any(test, feature = "deferred"))]
pub(crate) fn absolute_value<R: ScalarAbsoluteValue>(value: R) -> Result<R> {
    R::absolute_value_validated(ValidatedScalar::new(value))
}
#[inline]
#[cfg(any(test, feature = "deferred"))]
pub(crate) fn square_root<R: crate::scalar::ScalarSquareRoot>(value: R) -> Result<R> {
    R::square_root_validated(ValidatedScalar::new(value))
}
/// The unchanged ordered domain squares directly; signed minima need no prior absolute value.
#[inline]
pub(in crate::scalar) fn same_domain_squared_magnitude<R: ScalarAbsoluteValue>(
    value: R,
) -> Result<R> {
    super::multiplication(value, value)
}

/// Signed minima have no same-width additive inverse.
macro_rules! signed {($($kind:ty),*)=>{$(impl AbsoluteValueKernel for $kind {
    fn absolute_value_validated(value:ValidatedScalar<Self>)->Result<Self> {value.value().checked_abs().ok_or_else(||Error::new(ErrorKind::Overflow,"integer absolute value overflow"))}
})*};}
signed!(i8, i16, i32, i64, i128, isize);
macro_rules! unsigned {($($kind:ty),*)=>{$(impl AbsoluteValueKernel for $kind {
    fn absolute_value_validated(value:ValidatedScalar<Self>)->Result<Self> {Ok(value.value())}
})*};}
unsigned!(u8, u16, u32, u64, u128, usize);
macro_rules! real {($($kind:ty),*)=>{$(
    impl AbsoluteValueKernel for $kind {fn absolute_value_validated(value:ValidatedScalar<Self>)->Result<Self> {Ok(value.value().abs())}}
    impl SquareRootKernel for $kind {fn square_root_validated(value:ValidatedScalar<Self>)->Result<Self> {
        let value=value.value();if value<0.0 {return Err(Error::new(ErrorKind::Domain,"real square root of a negative value"));}Ok(value.sqrt())
    }}
)*};}
real!(f32, f64);

/// Scaling avoids overflow and loss of all significant data at either precision's extremes.
macro_rules! complex {($($component:ty),*)=>{$(impl SquareRootKernel for ComplexValue<$component> {
    fn square_root_validated(value:ValidatedScalar<Self>)->Result<Self> {
        let value=value.value();
        if value.im==0.0 {
            return Ok(if value.re>=0.0 {Self::new(value.re.abs().sqrt(),value.im)} else {Self::new(0.0,(-value.re).sqrt().copysign(value.im))});
        }
        let real_magnitude=value.re.abs();let imaginary_magnitude=value.im.abs();
        let scale=real_magnitude.max(imaginary_magnitude);
        let real_scaled=real_magnitude/scale;let imaginary_scaled=imaginary_magnitude/scale;
        let norm_scaled=(real_scaled*real_scaled+imaginary_scaled*imaginary_scaled).sqrt();
        let dominant=scale.sqrt()*((norm_scaled+real_scaled)*0.5).sqrt();
        let result=if value.re>=0.0 {Self::new(dominant,value.im/(2.0*dominant))} else {Self::new(imaginary_magnitude/(2.0*dominant),dominant.copysign(value.im))};
        result.validate().map_err(|_|Error::new(ErrorKind::Inexact,"complex square-root algorithm produced an unrepresentable intermediate"))?;
        Ok(result)
    }
})*};}
complex!(f32, f64);
