//! Private regression adapter for the checked scalar kernels.
use crate::scalar::{
    NonFinitePolicy, ScalarAbsoluteValue, ScalarArithmetic, ScalarSquareRoot, ScalarValue,
};
use crate::{NewObject, Result, ResultWriter, ThisObject};
impl<R: ScalarArithmetic> ScalarValue<R> {
    /// Creates zero directly in the already selected native representation.
    pub(crate) fn additive_identity() -> Self {
        Self::from_validated(R::additive_identity())
    }
    /// Creates one directly, with no parser, allocation or numeric cast.
    pub(crate) fn multiplicative_identity() -> Self {
        Self::from_validated(R::multiplicative_identity())
    }
}
/// Every unary operation has the same conscious ownership choice as binary arithmetic.
macro_rules! unary {
    ($bound:ident,$method:ident,$kernel:ident,$ieee:ident,$documentation:literal) => {
        impl<R: $bound, P: NonFinitePolicy> ResultWriter<&ScalarValue<R, P>, NewObject> {
            #[doc=$documentation]
            #[inline]
            pub(crate) fn $method(self) -> Result<ScalarValue<R, P>> {
                let value = if P::PROPAGATE_NONFINITE {
                    self.source.value.$ieee()?
                } else {
                    crate::scalar::kernel::$kernel(self.source.value)?
                };
                Ok(ScalarValue::from_validated(value))
            }
        }
        impl<R: $bound, P: NonFinitePolicy> ResultWriter<&mut ScalarValue<R, P>, ThisObject> {
            #[doc=$documentation]
            #[inline]
            pub(crate) fn $method(self) -> Result<()> {
                let value = if P::PROPAGATE_NONFINITE {
                    self.source.value.$ieee()?
                } else {
                    crate::scalar::kernel::$kernel(self.source.value)?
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
            pub(crate) fn $method(self) -> Result<()> {
                let value = if P::PROPAGATE_NONFINITE {
                    self.source.value.$ieee()?
                } else {
                    crate::scalar::kernel::$kernel(self.source.value)?
                };
                self.destination.value = value;
                Ok(())
            }
        }
        impl<R: $bound, P: NonFinitePolicy> ResultWriter<ScalarValue<R, P>, NewObject> {
            /// Consumes on success; an error returns the original scalar value.
            #[inline]
            pub(crate) fn $method(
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
