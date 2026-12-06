//! Private regression adapter for the checked scalar kernels.
use crate::scalar::{BooleanLogic, NonFinitePolicy, RealRounding, ScalarValue};
use crate::{NewObject, Result, ResultWriter, ThisObject};
macro_rules! unary {
    ($capability:ident,$name:ident,$implementation:ident,$ieee:ident,$description:literal) => {
        impl<R: $capability, P: NonFinitePolicy> ResultWriter<&ScalarValue<R, P>, NewObject> {
            #[doc=$description]
            pub(crate) fn $name(self) -> Result<ScalarValue<R, P>> {
                Ok(ScalarValue::from_validated(if P::PROPAGATE_NONFINITE {
                    self.source.value.$ieee()?
                } else {
                    self.source.value.$implementation()?
                }))
            }
        }
        impl<R: $capability, P: NonFinitePolicy> ResultWriter<ScalarValue<R, P>, NewObject> {
            #[doc=$description]
            pub(crate) fn $name(
                self,
            ) -> std::result::Result<ScalarValue<R, P>, crate::OperationFailure<ScalarValue<R, P>>>
            {
                ResultWriter {
                    source: &self.source,
                    destination: NewObject,
                }
                .$name()
                .map_err(|error| crate::OperationFailure::new(error, self.source))
            }
        }
        impl<R: $capability, P: NonFinitePolicy> ResultWriter<&mut ScalarValue<R, P>, ThisObject> {
            #[doc=$description]
            pub(crate) fn $name(self) -> Result<()> {
                let value = if P::PROPAGATE_NONFINITE {
                    self.source.value.$ieee()?
                } else {
                    self.source.value.$implementation()?
                };
                self.source.value = value;
                Ok(())
            }
        }
        impl<R: $capability, P: NonFinitePolicy>
            ResultWriter<&ScalarValue<R, P>, &mut ScalarValue<R, P>>
        {
            #[doc=$description]
            pub(crate) fn $name(self) -> Result<()> {
                let value = if P::PROPAGATE_NONFINITE {
                    self.source.value.$ieee()?
                } else {
                    self.source.value.$implementation()?
                };
                self.destination.value = value;
                Ok(())
            }
        }
    };
}
unary!(
    RealRounding,
    floor,
    floor,
    ieee_floor,
    "Rounds toward negative infinity, retaining the Real domain."
);
unary!(
    RealRounding,
    ceiling,
    ceiling,
    ieee_ceiling,
    "Rounds toward positive infinity, retaining the Real domain."
);
unary!(
    RealRounding,
    truncation,
    truncation,
    ieee_truncation,
    "Rounds toward zero, retaining the Real domain."
);
unary!(
    RealRounding,
    nearest_integer,
    nearest_integer,
    ieee_nearest_integer,
    "Rounds to the nearest integer value with ties to even, retaining Real."
);
unary!(
    BooleanLogic,
    logical_negation,
    negation,
    negation,
    "Computes the Boolean complement without numerical conversion."
);
