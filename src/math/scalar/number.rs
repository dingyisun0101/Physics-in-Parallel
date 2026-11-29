//! Exact mathematical inputs shared by formulation and representation binding.

use crate::math::{Complex, Scalar, ScalarCastError};

/// A setup number whose concrete execution representation has not been selected.
///
/// This enum is construction metadata. Prepared arrays contain primitive scalar
/// values, never per-element `Number` tags. Integer inputs retain all 128 bits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Number {
    /// Signed mathematical integer input.
    Integer(i128),
    /// Nonnegative mathematical integer input.
    Count(u128),
    /// Real literal/input; preparation may select a narrower representation.
    Real(f64),
    /// Complex literal/input, retaining separate real and imaginary components.
    Complex(Complex<f64>),
}

impl Number {
    /// Selects a concrete scalar using PiP's range-checked scalar conversion.
    ///
    /// Integer-to-integer casts preserve all bits when the value fits. As with
    /// [`Scalar::try_cast`], a float-to-integer cast truncates the fraction and a
    /// real target discards an imaginary component. Model preparation validates
    /// the mathematical domain before this conversion.
    pub fn try_cast<T: Scalar>(self) -> Result<T, ScalarCastError> {
        match self {
            Self::Integer(value) => value.try_cast(),
            Self::Count(value) => value.try_cast(),
            Self::Real(value) => value.try_cast(),
            Self::Complex(value) => value.try_cast(),
        }
    }

    /// Whether the mathematical value is real, without discarding an imaginary part.
    pub(crate) fn is_real(self) -> bool {
        !matches!(self, Self::Complex(value) if value.im != 0.0)
    }

    /// Whether an input can describe a mathematical integer without truncation.
    pub(crate) fn is_integer(self) -> bool {
        match self {
            Self::Integer(_) | Self::Count(_) => true,
            Self::Real(value) => value.is_finite() && value.fract() == 0.0,
            Self::Complex(value) => {
                value.im == 0.0 && value.re.is_finite() && value.re.fract() == 0.0
            }
        }
    }

    /// Whether an input can describe a nonnegative integer without truncation.
    pub(crate) fn is_count(self) -> bool {
        self.is_integer()
            && match self {
                Self::Integer(value) => value >= 0,
                Self::Count(_) => true,
                Self::Real(value) => value >= 0.0,
                Self::Complex(value) => value.re >= 0.0,
            }
    }
}

macro_rules! signed_inputs {
    ($($ty:ty),* $(,)?) => {$ (
        impl From<$ty> for Number {
            fn from(value: $ty) -> Self { Self::Integer(value as i128) }
        }
    )*};
}
macro_rules! count_inputs {
    ($($ty:ty),* $(,)?) => {$ (
        impl From<$ty> for Number {
            fn from(value: $ty) -> Self { Self::Count(value as u128) }
        }
    )*};
}
signed_inputs!(i8, i16, i32, i64, i128, isize);
count_inputs!(u8, u16, u32, u64, u128, usize);

impl<T: Copy> From<&T> for Number
where
    Number: From<T>,
{
    fn from(value: &T) -> Self {
        Self::from(*value)
    }
}

impl From<f32> for Number {
    fn from(value: f32) -> Self {
        Self::Real(f64::from(value))
    }
}
impl From<f64> for Number {
    fn from(value: f64) -> Self {
        Self::Real(value)
    }
}
impl From<Complex<f32>> for Number {
    fn from(value: Complex<f32>) -> Self {
        Self::Complex(Complex::new(f64::from(value.re), f64::from(value.im)))
    }
}
impl From<Complex<f64>> for Number {
    fn from(value: Complex<f64>) -> Self {
        Self::Complex(value)
    }
}
