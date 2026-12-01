use super::kernel::{AbsoluteValueKernel, SquareRootKernel, ValidatedScalar};
use super::{NonFinitePolicy, ScalarArithmetic, ScalarDivision, ScalarValue};
use crate::{NewObject, Result, ResultWriter, ThisObject};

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

impl<R: ScalarArithmetic> ScalarValue<R> {
    /// Creates zero directly in the already selected native representation.
    pub fn additive_identity() -> Self {
        Self::from_validated(R::additive_identity())
    }
    /// Creates one directly, with no parser, allocation or numeric cast.
    pub fn multiplicative_identity() -> Self {
        Self::from_validated(R::multiplicative_identity())
    }
}
/// Every unary operation has the same conscious ownership choice as binary arithmetic.
macro_rules! unary {
    ($bound:ident,$method:ident,$kernel:ident,$ieee:ident,$documentation:literal) => {
        impl<R: $bound, P: NonFinitePolicy> ResultWriter<&ScalarValue<R, P>, NewObject> {
            #[doc=$documentation]
            #[inline]
            pub fn $method(self) -> Result<ScalarValue<R, P>> {
                let value = if P::PROPAGATE_NONFINITE {
                    self.source.value.$ieee()?
                } else {
                    super::kernel::$kernel(self.source.value)?
                };
                Ok(ScalarValue::from_validated(value))
            }
        }
        impl<R: $bound, P: NonFinitePolicy> ResultWriter<&mut ScalarValue<R, P>, ThisObject> {
            #[doc=$documentation]
            #[inline]
            pub fn $method(self) -> Result<()> {
                let value = if P::PROPAGATE_NONFINITE {
                    self.source.value.$ieee()?
                } else {
                    super::kernel::$kernel(self.source.value)?
                };
                self.source.value = value;
                Ok(())
            }
        }
        impl<R: $bound, P: NonFinitePolicy>
            ResultWriter<&ScalarValue<R, P>, &mut ScalarValue<R, P>>
        {
            #[doc=$documentation]
            #[inline]
            pub fn $method(self) -> Result<()> {
                let value = if P::PROPAGATE_NONFINITE {
                    self.source.value.$ieee()?
                } else {
                    super::kernel::$kernel(self.source.value)?
                };
                self.destination.value = value;
                Ok(())
            }
        }
        impl<R: $bound, P: NonFinitePolicy> ResultWriter<ScalarValue<R, P>, NewObject> {
            /// Consumes on success; an error returns the original scalar value.
            #[inline]
            pub fn $method(
                self,
            ) -> std::result::Result<ScalarValue<R, P>, crate::OperationFailure<ScalarValue<R, P>>>
            {
                ResultWriter {
                    source: &self.source,
                    destination: NewObject,
                }
                .$method()
                .map_err(|error| crate::OperationFailure::new(error, self.source))
            }
        }
    };
}
unary!(
    ScalarArithmetic,
    negation,
    negation,
    ieee_negation,
    "Computes the additive inverse without changing domain, representation or policy."
);
unary!(
    ScalarArithmetic,
    conjugation,
    conjugation,
    ieee_conjugation,
    "Conjugates the value; real and integer conjugation preserves the original value."
);
unary!(
    ScalarAbsoluteValue,
    absolute_value,
    absolute_value,
    ieee_absolute_value,
    "Computes same-domain absolute value; unrepresentable signed minima report overflow."
);
unary!(
    ScalarAbsoluteValue,
    squared_magnitude,
    same_domain_squared_magnitude,
    ieee_squared_magnitude,
    "Computes same-domain squared magnitude with checked result representability."
);
unary!(
    ScalarSquareRoot,
    square_root,
    square_root,
    ieee_square_root,
    "Computes the checked principal square root in the unchanged real or complex field."
);
