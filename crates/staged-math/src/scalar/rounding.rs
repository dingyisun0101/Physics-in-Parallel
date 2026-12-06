use super::Representation;
use crate::{
    Result,
    domain::{Boolean, Real},
};
/// Named integral rounding operations whose codomain remains Real.
pub trait RealRounding: Representation<Domain = Real> {
    /// Greatest integer value not exceeding this real value.
    fn floor(self) -> Result<Self>;
    /// Explicit IEEE rounding, including exceptional input propagation.
    fn ieee_floor(self) -> Result<Self>;
    /// Least integer value not smaller than this real value.
    fn ceiling(self) -> Result<Self>;
    /// Explicit IEEE rounding, including exceptional input propagation.
    fn ieee_ceiling(self) -> Result<Self>;
    /// Removes the fractional part toward zero.
    fn truncation(self) -> Result<Self>;
    /// Explicit IEEE rounding, including exceptional input propagation.
    fn ieee_truncation(self) -> Result<Self>;
    /// Nearest integral value, resolving midpoint ties to even.
    fn nearest_integer(self) -> Result<Self>;
    /// Explicit IEEE rounding, including exceptional input propagation.
    fn ieee_nearest_integer(self) -> Result<Self>;
}
/// Rounding uses the source precision and never changes its representation.
macro_rules! rounding {
    ($($kind:ty),*) => {$(impl RealRounding for $kind {
        fn floor(self) -> Result<Self> { self.validate()?; Ok(self.floor()) }
        fn ieee_floor(self) -> Result<Self> { Ok(self.floor()) }
        fn ceiling(self) -> Result<Self> { self.validate()?; Ok(self.ceil()) }
        fn ieee_ceiling(self) -> Result<Self> { Ok(self.ceil()) }
        fn truncation(self) -> Result<Self> { self.validate()?; Ok(self.trunc()) }
        fn ieee_truncation(self) -> Result<Self> { Ok(self.trunc()) }
        fn nearest_integer(self) -> Result<Self> { self.validate()?; Ok(self.round_ties_even()) }
        fn ieee_nearest_integer(self) -> Result<Self> { Ok(self.round_ties_even()) }
    })*};
}
rounding!(f32, f64);

/// Logical operations are separate from numerical arithmetic and integer casts.
pub trait BooleanLogic: Representation<Domain = Boolean> {
    /// True if both operands are true.
    fn conjunction(self, right: Self) -> Result<Self>;
    /// True if either operand is true.
    fn disjunction(self, right: Self) -> Result<Self>;
    /// Logical complement, without a numerical cast.
    fn negation(self) -> Result<Self>;
}
impl BooleanLogic for bool {
    fn conjunction(self, right: Self) -> Result<Self> {
        Ok(self && right)
    }
    fn disjunction(self, right: Self) -> Result<Self> {
        Ok(self || right)
    }
    fn negation(self) -> Result<Self> {
        Ok(!self)
    }
}
