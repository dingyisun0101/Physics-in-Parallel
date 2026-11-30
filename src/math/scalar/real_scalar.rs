//! Capabilities needed by continuous real algorithms. These use the same
//! `Scalar` contract and are selected statically, with no numeric wrappers.
use super::Scalar;
use core::ops::{AddAssign, DivAssign, MulAssign, Neg, SubAssign};
use serde::{Serialize, de::DeserializeOwned};

/// Real arithmetic supported by continuous numerical kernels. Ordinary callers
/// use inferred primitive numbers; generic implementations use this capability
/// bound when they require ordered real functions rather than integer/complex
/// arithmetic. Implementations are restricted by the sealed `Scalar` contract.
pub trait RealScalar:
    Scalar<Real = Self>
    + PartialOrd
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
    + Serialize
    + DeserializeOwned
{
    const MANTISSA_DIGITS: u32;
    const EPSILON: Self;
    const NAN: Self;
    const INFINITY: Self;
    const NEG_INFINITY: Self;
    /// Rounds a configuration or random input to this execution representation.
    /// Use range-checked `Scalar::try_cast` when accepting unconstrained inputs.
    fn from_f64(value: f64) -> Self;
    fn as_f64(self) -> f64;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn powi(self, exponent: i32) -> Self;
    fn next_up(self) -> Self;
    fn next_down(self) -> Self;
    fn max(self, other: Self) -> Self;
    fn min(self, other: Self) -> Self;
    fn clamp(self, min: Self, max: Self) -> Self;
    fn powf(self, exponent: Self) -> Self;
    fn hypot(self, other: Self) -> Self;
    fn ceil(self) -> Self;
    fn floor(self) -> Self;
    fn round(self) -> Self;
    fn fract(self) -> Self;
    fn rem_euclid(self, modulus: Self) -> Self;

    #[doc(hidden)]
    fn euler_into(
        position: &mut [Self],
        velocity: &mut [Self],
        acceleration: &[Self],
        dt: Self,
        semi: bool,
    ) {
        for ((r, v), &a) in position.iter_mut().zip(velocity).zip(acceleration) {
            let old = *v;
            *v += a * dt;
            *r += if semi { *v * dt } else { old * dt };
        }
    }
}

macro_rules! real_methods {
    ($ty:ty) => {
        const MANTISSA_DIGITS: u32 = <$ty>::MANTISSA_DIGITS;
        const EPSILON: Self = <$ty>::EPSILON;
        const NAN: Self = <$ty>::NAN;
        const INFINITY: Self = <$ty>::INFINITY;
        const NEG_INFINITY: Self = <$ty>::NEG_INFINITY;
        #[inline]
        fn from_f64(value: f64) -> Self {
            value as Self
        }
        #[inline]
        fn as_f64(self) -> f64 {
            self as f64
        }
        #[inline]
        fn exp(self) -> Self {
            self.exp()
        }
        #[inline]
        fn ln(self) -> Self {
            self.ln()
        }
        #[inline]
        fn sin(self) -> Self {
            self.sin()
        }
        #[inline]
        fn cos(self) -> Self {
            self.cos()
        }
        #[inline]
        fn powi(self, exponent: i32) -> Self {
            self.powi(exponent)
        }
        #[inline]
        fn next_up(self) -> Self {
            self.next_up()
        }
        #[inline]
        fn next_down(self) -> Self {
            self.next_down()
        }
        #[inline]
        fn max(self, other: Self) -> Self {
            self.max(other)
        }
        #[inline]
        fn min(self, other: Self) -> Self {
            self.min(other)
        }
        #[inline]
        fn clamp(self, min: Self, max: Self) -> Self {
            self.clamp(min, max)
        }
        #[inline]
        fn powf(self, exponent: Self) -> Self {
            self.powf(exponent)
        }
        #[inline]
        fn hypot(self, other: Self) -> Self {
            self.hypot(other)
        }
        #[inline]
        fn ceil(self) -> Self {
            self.ceil()
        }
        #[inline]
        fn floor(self) -> Self {
            self.floor()
        }
        #[inline]
        fn round(self) -> Self {
            self.round()
        }
        #[inline]
        fn fract(self) -> Self {
            self.fract()
        }
        #[inline]
        fn rem_euclid(self, modulus: Self) -> Self {
            self.rem_euclid(modulus)
        }
    };
}
impl RealScalar for f32 {
    real_methods!(f32);
}
impl RealScalar for f64 {
    real_methods!(f64);
    #[inline]
    fn euler_into(
        position: &mut [Self],
        velocity: &mut [Self],
        acceleration: &[Self],
        dt: Self,
        semi: bool,
    ) {
        crate::math::kernels::euler_f64(position, velocity, acceleration, dt, semi);
    }
}
