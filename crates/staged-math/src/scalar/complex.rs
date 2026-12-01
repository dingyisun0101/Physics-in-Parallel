use super::{ComplexValue, ExplicitConversion, Representation, ScalarArithmetic, ScalarDivision};
use crate::{Error, ErrorKind, Result, domain::Complex};

/// Adds finite complex representations using their own component precision.
macro_rules! complex {
    ($($component:ty),*) => {$(
        impl super::representation::primitives::sealed::Sealed for ComplexValue<$component> {}
        impl Representation for ComplexValue<$component> {
            type Domain = Complex;
            fn validate_ieee(self) -> Result<()> { Ok(()) }
            fn validate(self) -> Result<()> { self.re.validate()?; self.im.validate() }
        }
        impl ScalarArithmetic for ComplexValue<$component> {
            fn ieee_addition(self, right: Self) -> Result<Self> { Ok(self + right) }
            fn ieee_subtraction(self, right: Self) -> Result<Self> { Ok(self - right) }
            fn ieee_multiplication(self, right: Self) -> Result<Self> { Ok(self * right) }
            fn addition(self, right: Self) -> Result<Self> {
                let result = self + right;
                result.validate().map_err(|_| Error::new(ErrorKind::Overflow, "complex addition overflow"))?;
                Ok(result)
            }
            fn subtraction(self, right: Self) -> Result<Self> {
                let result = self - right;
                result.validate().map_err(|_| Error::new(ErrorKind::Overflow, "complex subtraction overflow"))?;
                Ok(result)
            }
            fn multiplication(self, right: Self) -> Result<Self> {
                let result = self * right;
                result.validate().map_err(|_| Error::new(ErrorKind::Overflow, "complex multiplication overflow"))?;
                Ok(result)
            }
        }
        impl ScalarDivision for ComplexValue<$component> {
            fn ieee_division(self, right: Self) -> Result<Self> { Ok(self / right) }
            fn division(self, right: Self) -> Result<Self> {
                if right.re == 0.0 && right.im == 0.0 { return Err(Error::new(ErrorKind::Domain, "complex division by zero")); }
                let result = self / right;
                result.validate().map_err(|_| Error::new(ErrorKind::Overflow, "complex division overflow"))?;
                Ok(result)
            }
        }
    )*};
}
complex!(f32, f64);

/// Explicit scalar embeddings and checked real projections retain component width.
macro_rules! conversion {
    ($component:ty; $($primitive:ty),*) => {$(
        impl ExplicitConversion<$primitive> for ComplexValue<$component> {
            fn convert_explicitly(source: $primitive) -> Result<Self> {
                Ok(Self::new(<$component>::convert_explicitly(source)?, 0.0))
            }
        }
        impl ExplicitConversion<ComplexValue<$component>> for $primitive {
            fn convert_explicitly(source: ComplexValue<$component>) -> Result<Self> {
                source.validate()?;
                if source.im != 0.0 { return Err(Error::new(ErrorKind::Domain, "complex conversion requires zero imaginary component; request a projection explicitly")); }
                Self::convert_explicitly(source.re)
            }
        }
    )*};
}
conversion!(f32; i8,i16,i32,i64,i128,isize,u8,u16,u32,u64,u128,usize,f32,f64,bool);
conversion!(f64; i8,i16,i32,i64,i128,isize,u8,u16,u32,u64,u128,usize,f32,f64,bool);
/// Converts both components explicitly, including exact same-precision copies.
macro_rules! complex_conversion {
    ($target:ty; $($source:ty),*) => {$(
        impl ExplicitConversion<ComplexValue<$source>> for ComplexValue<$target> {
            fn convert_explicitly(source: ComplexValue<$source>) -> Result<Self> {
                source.validate()?;
                Ok(Self::new(<$target>::convert_explicitly(source.re)?, <$target>::convert_explicitly(source.im)?))
            }
        }
    )*};
}
complex_conversion!(f32;f32,f64);
complex_conversion!(f64;f32,f64);
