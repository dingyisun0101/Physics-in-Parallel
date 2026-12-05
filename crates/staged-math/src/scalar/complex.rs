use super::kernel::{ArithmeticKernel, DivisionKernel, ValidatedPair, ValidatedScalar};
use super::{ComplexValue, ExplicitConversion, Representation, ScalarArithmetic, ScalarDivision};
use crate::{Error, ErrorKind, Result, domain::Complex};

/// Complex component formulas retain their bound precision. Division refuses
/// intermediate overflow/underflow that could disguise an incorrect finite result.
macro_rules! complex {
    ($($component:ty),*) => {$(
        impl super::representation::primitives::sealed::Sealed for ComplexValue<$component> {
            #[cfg(feature="tensor")] fn storage_default()->Self { Self::new(0.0,0.0) }
            #[cfg(feature="tensor")] fn is_storage_default(&self)->bool { self.re.to_bits()==0 && self.im.to_bits()==0 }
            #[cfg(feature="tensor")] fn storage_inverse(self)->Result<Self> {Ok(Self::new(-self.re,-self.im))}
            #[cfg(feature="tensor")] fn same_storage_value(self,right:Self)->bool { self.re.to_bits()==right.re.to_bits() && self.im.to_bits()==right.im.to_bits() }
            #[cfg(feature="tensor")] #[inline] fn storage_is_finite(self)->bool {
                let exponent_mask = <$component>::INFINITY.to_bits();
                (self.re.to_bits() & exponent_mask != exponent_mask) & (self.im.to_bits() & exponent_mask != exponent_mask)
            }
        }
        impl Representation for ComplexValue<$component> {
            type Domain = Complex;
            fn validate_ieee(self) -> Result<()> { Ok(()) }
            fn validate(self) -> Result<()> { self.re.validate()?; self.im.validate() }
        }
        impl ScalarArithmetic for ComplexValue<$component> {
            fn ieee_negation(self)->Result<Self> {Ok(-self)}
            fn ieee_conjugation(self)->Result<Self> {Ok(self.conj())}
            fn ieee_addition(self, right: Self) -> Result<Self> { Ok(self + right) }
            fn ieee_subtraction(self, right: Self) -> Result<Self> { Ok(self - right) }
            fn ieee_multiplication(self, right: Self) -> Result<Self> { Ok(self * right) }
        }
        impl ArithmeticKernel for ComplexValue<$component> {
            fn additive_identity_native()->Self {Self::new(0.0,0.0)}
            fn multiplicative_identity_native()->Self {Self::new(1.0,0.0)}
            fn negation_validated(value:ValidatedScalar<Self>)->Result<Self> {Ok(-value.value())}
            fn conjugation_validated(value:ValidatedScalar<Self>)->Result<Self> {Ok(value.value().conj())}
            #[inline]
            fn addition_validated(pair: ValidatedPair<Self>) -> Result<Self> {
                let (left, right) = pair.values();
                let result = left + right;
                result.validate().map_err(|_| Error::new(ErrorKind::Overflow, "complex addition overflow"))?;
                Ok(result)
            }
            #[inline]
            fn subtraction_validated(pair: ValidatedPair<Self>) -> Result<Self> {
                let (left, right) = pair.values();
                let result = left - right;
                result.validate().map_err(|_| Error::new(ErrorKind::Overflow, "complex subtraction overflow"))?;
                Ok(result)
            }
            #[inline]
            fn multiplication_validated(pair: ValidatedPair<Self>) -> Result<Self> {
                let (left, right) = pair.values();
                let result = left * right;
                result.validate().map_err(|_| Error::new(ErrorKind::Overflow, "complex multiplication overflow"))?;
                Ok(result)
            }
        }
        impl ScalarDivision for ComplexValue<$component> {
            fn ieee_division(self, right: Self) -> Result<Self> {
                if self.re.is_finite() && self.im.is_finite()
                    && right.re.is_finite() && right.im.is_finite()
                    && (right.re != 0.0 || right.im != 0.0) {
                    // IEEE propagation does not authorize a finite answer corrupted
                    // by an unsafe intermediate in an otherwise finite calculation.
                    return Self::division_validated(ValidatedPair::new(self, right));
                }
                Ok(self / right)
            }
        }
        impl DivisionKernel for ComplexValue<$component> {
            fn division_validated(pair: ValidatedPair<Self>) -> Result<Self> {
                let (left, right) = pair.values();
                if right.re == 0.0 && right.im == 0.0 { return Err(Error::new(ErrorKind::Domain, "complex division by zero")); }
                fn failure(kind: ErrorKind, step: &str) -> Error {
                    Error::new(kind, format!("complex division in {}: {step}", stringify!($component)))
                }
                fn product(left: $component, right: $component, step: &str) -> Result<$component> {
                    let result = left * right;
                    if !result.is_finite() {
                        return Err(failure(ErrorKind::Overflow, &format!("{step} overflow")));
                    }
                    if left != 0.0 && right != 0.0 && (result == 0.0 || result.is_subnormal()) {
                        return Err(failure(ErrorKind::Inexact, &format!("{step} underflow could be amplified by division")));
                    }
                    Ok(result)
                }
                let real_square = product(right.re, right.re, "denominator real square")?;
                let imaginary_square = product(right.im, right.im, "denominator imaginary square")?;
                let denominator = real_square + imaginary_square;
                if !denominator.is_finite() {
                    return Err(failure(ErrorKind::Overflow, "denominator squared magnitude overflow"));
                }
                let real_numerator = product(left.re, right.re, "real numerator first product")?
                    + product(left.im, right.im, "real numerator second product")?;
                let imaginary_numerator = product(left.im, right.re, "imaginary numerator first product")?
                    - product(left.re, right.im, "imaginary numerator second product")?;
                if !real_numerator.is_finite() || !imaginary_numerator.is_finite() {
                    return Err(failure(ErrorKind::Overflow, "numerator component sum overflow"));
                }
                let result = Self::new(real_numerator / denominator, imaginary_numerator / denominator);
                result.validate().map_err(|_| failure(ErrorKind::Overflow, "quotient component overflow"))?;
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
