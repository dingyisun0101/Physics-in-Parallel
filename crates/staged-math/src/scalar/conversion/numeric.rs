use super::super::{NonFinitePolicy, Representation, ScalarValue};
use crate::{Error, ErrorKind, Result};

/// Explicit conversion between supported native representations.
///
/// Integers require exact fit; real-to-integer conversion requires integrality.
/// Floating targets use native nearest/ties-even rounding, with finite overflow
/// rejected. This trait never authorizes an implicit cast in arithmetic.
pub trait ExplicitConversion<Source: Representation>: Representation {
    /// Converts a validated source under the mathematical conversion policy.
    fn convert_explicitly(source: Source) -> Result<Self>;
}

/// Failed consuming conversion, retaining the original unmodified native source.
#[derive(Debug)]
pub struct ConversionFailure<Source> {
    /// Why the requested target could not contain the converted value.
    error: Error,
    /// Original source, never mutated or rebound during conversion.
    source: Source,
}

impl<Source> ConversionFailure<Source> {
    /// Borrows the failure diagnostic without losing source ownership.
    pub fn error(&self) -> &Error {
        &self.error
    }
    /// Recovers the original source; native conversion cannot poison its state.
    pub fn into_source(self) -> Source {
        self.source
    }
}

impl<R: Representation, P: NonFinitePolicy> ScalarValue<R, P> {
    /// Converts only if the mathematical value can be preserved exactly.
    pub fn try_clone_exact_as<T: ExplicitConversion<R>>(&self) -> Result<ScalarValue<T, P>>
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
    pub fn try_clone_as<T: ExplicitConversion<R>>(&self) -> Result<ScalarValue<T, P>> {
        Ok(ScalarValue::from_validated(T::convert_explicitly(
            self.value,
        )?))
    }
    /// Consumes on success; numerical failure returns the unchanged original value.
    pub fn try_into_representation<T: ExplicitConversion<R>>(
        self,
    ) -> std::result::Result<ScalarValue<T, P>, ConversionFailure<Self>> {
        self.try_clone_as::<T>().map_err(|error| ConversionFailure {
            error,
            source: self,
        })
    }
}

/// Implements checked fit for the complete matrix of primitive integer widths.
macro_rules! integer_target {
    ($target:ty; $($source:ty),*) => {$(
        impl ExplicitConversion<$source> for $target {
            #[inline]
            fn convert_explicitly(source: $source) -> Result<Self> {
                Self::try_from(source).map_err(|_| Error::new(ErrorKind::Overflow, "integer conversion does not fit target representation"))
            }
        }
    )*};
}
/// Expands one target over every supported integer source, without a dtype switch.
macro_rules! integers {
    ($($target:ty),*) => {$(integer_target!($target; i8,i16,i32,i64,i128,isize,u8,u16,u32,u64,u128,usize);)*};
}
integers!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

/// Floating conversion is statically specialized, never routed through an f64 hub.
macro_rules! float_target {
    ($target:ty; $($source:ty),*) => {$(
        impl ExplicitConversion<$source> for $target {
            #[inline]
            fn convert_explicitly(source: $source) -> Result<Self> {
                source.validate()?;
                let converted = source as Self;
                if converted.is_finite() { Ok(converted) }
                else { Err(Error::new(ErrorKind::Overflow, "finite conversion exceeds floating target range")) }
            }
        }
    )*};
}
float_target!(f32; i8,i16,i32,i64,i128,isize,u8,u16,u32,u64,u128,usize,f32,f64);
float_target!(f64; i8,i16,i32,i64,i128,isize,u8,u16,u32,u64,u128,usize,f32,f64);

/// Tests exact mathematical integrality and exclusive power-of-two upper bounds.
macro_rules! float_to_integer {
    ($source:ty; $($target:ty => $signed:expr),*) => {$(
        impl ExplicitConversion<$source> for $target {
            #[inline]
            fn convert_explicitly(source: $source) -> Result<Self> {
                source.validate()?;
                if source.fract() != 0.0 { return Err(Error::new(ErrorKind::Domain, "fractional real conversion requires an explicit rounding operation")); }
                let upper = (2.0 as $source).powi(<$target>::BITS as i32 - i32::from($signed));
                let lower = if $signed { -upper } else { 0.0 };
                if source < lower || source >= upper { return Err(Error::new(ErrorKind::Overflow, "real value does not fit integer target")); }
                Ok(source as Self)
            }
        }
    )*};
}
float_to_integer!(f32; i8=>true,i16=>true,i32=>true,i64=>true,i128=>true,isize=>true,u8=>false,u16=>false,u32=>false,u64=>false,u128=>false,usize=>false);
float_to_integer!(f64; i8=>true,i16=>true,i32=>true,i64=>true,i128=>true,isize=>true,u8=>false,u16=>false,u32=>false,u64=>false,u128=>false,usize=>false);

impl ExplicitConversion<bool> for bool {
    fn convert_explicitly(source: bool) -> Result<Self> {
        Ok(source)
    }
}
/// Boolean/numeric conversion is explicit and admits only truth values zero/one.
macro_rules! boolean {
    ($($target:ty),*) => {$(
        impl ExplicitConversion<bool> for $target {
            fn convert_explicitly(source: bool) -> Result<Self> { Ok(if source { 1 as Self } else { 0 as Self }) }
        }
        impl ExplicitConversion<$target> for bool {
            fn convert_explicitly(source: $target) -> Result<Self> {
                source.validate()?;
                if source == 0 as $target { Ok(false) } else if source == 1 as $target { Ok(true) }
                else { Err(Error::new(ErrorKind::Domain, "Boolean conversion requires exactly zero or one")) }
            }
        }
    )*};
}
boolean!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
);
