//! Compile-time preparation profiles and mathematical field domains.

use core::marker::PhantomData;

use num_traits::{Float, PrimInt, Signed, Unsigned};

use crate::math::{Complex, Scalar};

/// Mathematical real-valued quantities, independently of their storage width.
#[derive(Clone, Copy, Debug, Default)]
pub struct Real;

/// Mathematical signed integer quantities, independently of their storage width.
#[derive(Clone, Copy, Debug, Default)]
pub struct Integer;

/// Mathematical nonnegative counts, independently of their storage width.
#[derive(Clone, Copy, Debug, Default)]
pub struct Count;

/// Mathematical complex quantities with component precision chosen at preparation.
#[derive(Clone, Copy, Debug, Default)]
pub struct ComplexDomain;

/// Representation choices made once when preparing a numerical model.
///
/// Ordinary users select a provided profile value and let inference carry its
/// types. Profiles are zero-sized; they are absent from numerical element loops.
#[derive(Clone, Copy, Debug)]
pub struct Representation<F = f32, I = i64, U = u64>(PhantomData<(F, I, U)>);

impl Representation {
    /// Existing double-precision real arithmetic, with i64 integers/u64 counts.
    pub const F64: Representation<f64> = Representation(PhantomData);

    /// Single-precision real arithmetic, with unchanged integer/count defaults.
    pub const F32: Representation<f32> = Representation(PhantomData);
}

impl<F, I, U> Default for Representation<F, I, U> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<F, I, U> Representation<F, I, U> {
    /// Selects a signed integer representation at the preparation boundary.
    pub fn with_integer<J: Scalar + PrimInt + Signed>(self) -> Representation<F, J, U> {
        Representation(PhantomData)
    }

    /// Selects a nonnegative count representation at the preparation boundary.
    pub fn with_count<V: Scalar + PrimInt + Unsigned>(self) -> Representation<F, I, V> {
        Representation(PhantomData)
    }
}

mod sealed {
    pub trait Sealed {}
    pub trait Domain {}
}
impl sealed::Domain for Real {}
impl sealed::Domain for Integer {}
impl sealed::Domain for Count {}
impl sealed::Domain for ComplexDomain {}

/// Concrete numeric bindings supplied by a preparation profile.
///
/// This is a sealed library contract; ordinary model code never needs its bounds.
pub trait Profile: sealed::Sealed + Copy + Send + Sync + 'static {
    /// Concrete representation of mathematical real fields.
    type Real: Scalar<Real = Self::Real> + Float;
    /// Concrete representation of signed integer fields.
    type Integer: Scalar<Real = Self::Integer> + PrimInt + Signed;
    /// Concrete representation of nonnegative count fields.
    type Count: Scalar<Real = Self::Count> + PrimInt + Unsigned;
    /// Complex numbers with components in the selected real representation.
    type Complex: Scalar<Real = Self::Real>;
}

/// Mathematical domain mapped to a concrete scalar by a preparation profile.
pub trait Domain: sealed::Domain + Copy + Send + Sync + 'static {
    /// Concrete field element after preparation.
    type Element<P: Profile>: Scalar;
}

impl Domain for Real {
    type Element<P: Profile> = P::Real;
}
impl Domain for Integer {
    type Element<P: Profile> = P::Integer;
}
impl Domain for Count {
    type Element<P: Profile> = P::Count;
}
impl Domain for ComplexDomain {
    type Element<P: Profile> = P::Complex;
}

impl<F, I, U> sealed::Sealed for Representation<F, I, U>
where
    F: Scalar<Real = F> + Float,
    I: Scalar<Real = I> + PrimInt + Signed,
    U: Scalar<Real = U> + PrimInt + Unsigned,
    Complex<F>: Scalar<Real = F>,
{
}

impl<F, I, U> Profile for Representation<F, I, U>
where
    F: Scalar<Real = F> + Float,
    I: Scalar<Real = I> + PrimInt + Signed,
    U: Scalar<Real = U> + PrimInt + Unsigned,
    Complex<F>: Scalar<Real = F>,
{
    type Real = F;
    type Integer = I;
    type Count = U;
    type Complex = Complex<F>;
}

use super::{ModelError, Number};
/// Internal domain metadata and validation, used only during construction/binding.
pub(super) trait Role: Domain {
    const KIND: u8;
    fn validate(value: Number) -> Result<(), ModelError>;
}
impl Role for Real {
    const KIND: u8 = 0;
    fn validate(value: Number) -> Result<(), ModelError> {
        if value.is_real() {
            Ok(())
        } else {
            Err(ModelError::InvalidDomain("real"))
        }
    }
}
impl Role for Integer {
    const KIND: u8 = 1;
    fn validate(value: Number) -> Result<(), ModelError> {
        if value.is_integer() {
            Ok(())
        } else {
            Err(ModelError::InvalidDomain("integer"))
        }
    }
}
impl Role for Count {
    const KIND: u8 = 2;
    fn validate(value: Number) -> Result<(), ModelError> {
        if value.is_count() {
            Ok(())
        } else {
            Err(ModelError::InvalidDomain("count"))
        }
    }
}
impl Role for ComplexDomain {
    const KIND: u8 = 3;
    fn validate(_: Number) -> Result<(), ModelError> {
        Ok(())
    }
}
