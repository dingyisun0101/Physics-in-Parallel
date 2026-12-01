use super::{NonFinitePolicy, Representation, ScalarValue};
use crate::{
    NewObject, Result, ResultWriter, ThisObject,
    domain::{Boolean, Real},
};

/// Named integral rounding operations whose codomain remains Real.
pub trait RealRounding: Representation<Domain = Real> {
    /// Greatest integer value not exceeding this real value.
    fn floor(self) -> Self;
    /// Least integer value not smaller than this real value.
    fn ceiling(self) -> Self;
    /// Removes the fractional part toward zero.
    fn truncation(self) -> Self;
    /// Nearest integral value, resolving midpoint ties to even.
    fn nearest_integer(self) -> Self;
}
/// Rounding uses the source precision and never changes its representation.
macro_rules! rounding {
    ($($kind:ty),*) => {$(impl RealRounding for $kind {
        fn floor(self) -> Self { self.floor() }
        fn ceiling(self) -> Self { self.ceil() }
        fn truncation(self) -> Self { self.trunc() }
        fn nearest_integer(self) -> Self { self.round_ties_even() }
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
    fn negation(self) -> Self;
}
impl BooleanLogic for bool {
    fn conjunction(self, right: Self) -> Result<Self> {
        Ok(self && right)
    }
    fn disjunction(self, right: Self) -> Result<Self> {
        Ok(self || right)
    }
    fn negation(self) -> Self {
        !self
    }
}

/// Returns one result per explicitly chosen destination, with no persistent mode.
macro_rules! unary {
    ($capability:ident,$name:ident,$implementation:ident,$description:literal) => {
        impl<R: $capability, P: NonFinitePolicy> ResultWriter<&ScalarValue<R, P>, NewObject> {
            #[doc=$description]
            pub fn $name(self) -> Result<ScalarValue<R, P>> {
                Ok(ScalarValue::from_validated(
                    self.source.value.$implementation(),
                ))
            }
        }
        impl<R: $capability, P: NonFinitePolicy> ResultWriter<&mut ScalarValue<R, P>, ThisObject> {
            #[doc=$description]
            pub fn $name(self) -> Result<()> {
                self.source.value = self.source.value.$implementation();
                Ok(())
            }
        }
        impl<R: $capability, P: NonFinitePolicy>
            ResultWriter<&ScalarValue<R, P>, &mut ScalarValue<R, P>>
        {
            #[doc=$description]
            pub fn $name(self) -> Result<()> {
                self.destination.value = self.source.value.$implementation();
                Ok(())
            }
        }
    };
}
unary!(
    RealRounding,
    floor,
    floor,
    "Rounds toward negative infinity, retaining the Real domain."
);
unary!(
    RealRounding,
    ceiling,
    ceiling,
    "Rounds toward positive infinity, retaining the Real domain."
);
unary!(
    RealRounding,
    truncation,
    truncation,
    "Rounds toward zero, retaining the Real domain."
);
unary!(
    RealRounding,
    nearest_integer,
    nearest_integer,
    "Rounds to the nearest integer value with ties to even, retaining Real."
);
unary!(
    BooleanLogic,
    logical_negation,
    negation,
    "Computes the Boolean complement without numerical conversion."
);
