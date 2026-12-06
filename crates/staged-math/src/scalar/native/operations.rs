use crate::scalar::{
    BooleanLogic, IntegerArithmetic, NonFinitePolicy, ScalarArithmetic, ScalarDivision, ScalarValue,
};
use crate::{NewObject, Result, ResultWriter, ThisObject};

/// Implements each result destination without a runtime mode branch.
macro_rules! operation {
    ($capability:ident, $name:ident, $implementation:ident, $ieee:ident, $documentation:literal) => {
        impl<R: $capability, P: NonFinitePolicy> ResultWriter<&ScalarValue<R, P>, NewObject> {
            #[doc = $documentation]
            #[inline]
            pub(crate) fn $name(self, right: &ScalarValue<R, P>) -> Result<ScalarValue<R, P>> {
                let result = if P::PROPAGATE_NONFINITE {
                    self.source.value.$ieee(right.value)?
                } else {
                    crate::scalar::kernel::$implementation(self.source.value, right.value)?
                };
                Ok(ScalarValue::from_validated(result))
            }
        }
        impl<R: $capability, P: NonFinitePolicy> ResultWriter<ScalarValue<R, P>, NewObject> {
            #[doc=$documentation]
            #[inline]
            pub(crate) fn $name(
                self,
                right: &ScalarValue<R, P>,
            ) -> std::result::Result<ScalarValue<R, P>, crate::OperationFailure<ScalarValue<R, P>>>
            {
                ResultWriter {
                    source: &self.source,
                    destination: NewObject,
                }
                .$name(right)
                .map_err(|error| crate::OperationFailure::new(error, self.source))
            }
        }
        impl<R: $capability, P: NonFinitePolicy> ResultWriter<&mut ScalarValue<R, P>, ThisObject> {
            #[doc = $documentation]
            #[inline]
            pub(crate) fn $name(self, right: &ScalarValue<R, P>) -> Result<()> {
                let result = if P::PROPAGATE_NONFINITE {
                    self.source.value.$ieee(right.value)?
                } else {
                    crate::scalar::kernel::$implementation(self.source.value, right.value)?
                };
                self.source.value = result;
                Ok(())
            }
        }
        impl<R: $capability, P: NonFinitePolicy>
            ResultWriter<&ScalarValue<R, P>, &mut ScalarValue<R, P>>
        {
            #[doc = $documentation]
            #[inline]
            pub(crate) fn $name(self, right: &ScalarValue<R, P>) -> Result<()> {
                let result = if P::PROPAGATE_NONFINITE {
                    self.source.value.$ieee(right.value)?
                } else {
                    crate::scalar::kernel::$implementation(self.source.value, right.value)?
                };
                self.destination.value = result;
                Ok(())
            }
        }
    };
}
operation!(
    ScalarArithmetic,
    scalar_addition,
    addition,
    ieee_addition,
    "Adds scalar values using the selected result destination."
);
operation!(
    ScalarArithmetic,
    scalar_subtraction,
    subtraction,
    ieee_subtraction,
    "Subtracts scalar values using the selected result destination."
);
operation!(
    ScalarArithmetic,
    scalar_multiplication,
    multiplication,
    ieee_multiplication,
    "Multiplies scalar values using the selected result destination."
);
operation!(
    ScalarDivision,
    scalar_division,
    division,
    ieee_division,
    "Divides values in the unchanged real or complex domain."
);
operation!(
    IntegerArithmetic,
    floor_division,
    floor_division,
    floor_division,
    "Computes the integer quotient rounded toward negative infinity."
);
operation!(
    BooleanLogic,
    logical_conjunction,
    conjunction,
    conjunction,
    "Computes Boolean conjunction without treating truth values as integers."
);
operation!(
    BooleanLogic,
    logical_disjunction,
    disjunction,
    disjunction,
    "Computes Boolean disjunction without treating truth values as integers."
);
operation!(
    IntegerArithmetic,
    euclidean_division,
    euclidean_division,
    euclidean_division,
    "Computes the explicitly integral Euclidean quotient."
);
operation!(
    IntegerArithmetic,
    euclidean_remainder,
    euclidean_remainder,
    euclidean_remainder,
    "Computes the nonnegative Euclidean remainder."
);
