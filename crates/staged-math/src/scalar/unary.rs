use super::kernel::{AbsoluteValueKernel, SquareRootKernel, ValidatedScalar};
use super::{ScalarArithmetic, ScalarDivision};
use crate::Result;
/// Absolute value with unchanged integer or real domain and fixed representation.
pub trait ScalarAbsoluteValue: ScalarArithmetic + AbsoluteValueKernel {
    /// Validates raw input and computes squared magnitude in the unchanged ordered domain.
    fn squared_magnitude(self) -> Result<Self> {
        self.validate()?;
        super::kernel::same_domain_squared_magnitude(self)
    }
    /// Explicit IEEE same-domain squared magnitude; integer multiplication remains checked.
    fn ieee_squared_magnitude(self) -> Result<Self> {
        self.ieee_multiplication(self)
    }
    /// Validates raw input, then checks that its absolute value is representable.
    fn absolute_value(self) -> Result<Self> {
        self.validate()?;
        Self::absolute_value_validated(ValidatedScalar::new(self))
    }
    /// Explicit IEEE absolute value where supported; integer overflow rules remain checked.
    fn ieee_absolute_value(self) -> Result<Self> {
        self.absolute_value()
    }
}
/// Principal square root in a real or complex field, without a domain or width change.
pub trait ScalarSquareRoot: ScalarDivision + SquareRootKernel {
    /// Checks finite input and the real-domain restriction before computing a square root.
    fn square_root(self) -> Result<Self> {
        self.validate()?;
        Self::square_root_validated(ValidatedScalar::new(self))
    }
    /// IEEE real square root may produce NaN; unsupported complex exceptional cases error.
    fn ieee_square_root(self) -> Result<Self> {
        self.square_root()
    }
}
macro_rules! ordered {($($kind:ty),*)=>{$(impl ScalarAbsoluteValue for $kind {})*};}
ordered!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);
macro_rules! real {($($kind:ty),*)=>{$(
    impl ScalarAbsoluteValue for $kind {fn ieee_absolute_value(self)->Result<Self> {Ok(self.abs())}}
    impl ScalarSquareRoot for $kind {fn ieee_square_root(self)->Result<Self> {Ok(self.sqrt())}}
)*};}
real!(f32, f64);
impl ScalarSquareRoot for super::ComplexValue<f32> {}
impl ScalarSquareRoot for super::ComplexValue<f64> {}
