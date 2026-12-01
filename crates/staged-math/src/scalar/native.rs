use super::{Finite, NonFinitePolicy, Representation};
use crate::Result;

/// A validated scalar whose numerical representation is selected exactly once.
///
/// This is a transparent native value, with no graph, allocation or mode flag.
/// Copying it copies the value rather than creating an alias of mutable state.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalarValue<R: Representation, P: NonFinitePolicy = Finite> {
    /// The complete native payload; external code cannot invalidate it in place.
    pub(in crate::scalar) value: R,
    /// Compile-time policy, with no stored runtime mode.
    policy: std::marker::PhantomData<P>,
}

impl<R: Representation> ScalarValue<R> {
    /// Validates already typed input without converting its representation.
    pub fn try_from_native(value: R) -> Result<Self> {
        value.validate()?;
        Ok(Self::from_validated(value))
    }
    /// Selects an exceptional-value policy once when constructing a native object.
    pub fn try_from_native_with_policy<P: NonFinitePolicy>(
        value: R,
        _: P,
    ) -> Result<ScalarValue<R, P>> {
        if P::PROPAGATE_NONFINITE {
            value.validate_ieee()?;
        } else {
            value.validate()?;
        }
        Ok(ScalarValue::from_validated(value))
    }
}
impl<R: Representation, P: NonFinitePolicy> ScalarValue<R, P> {
    /// Retains a value already checked under the statically selected policy.
    #[inline(always)]
    pub(in crate::scalar) fn from_validated(value: R) -> Self {
        Self {
            value,
            policy: std::marker::PhantomData,
        }
    }
    /// Returns the native value unchanged, without a numerical cast.
    #[inline(always)]
    pub fn native_value(self) -> R {
        self.value
    }
}

impl<R: Representation, P: NonFinitePolicy, Destination> crate::WriteResultTo<Destination>
    for ScalarValue<R, P>
{
    type Writer = crate::ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        crate::ResultWriter {
            source: self,
            destination,
        }
    }
}
