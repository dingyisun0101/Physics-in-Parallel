use crate::Result;
use crate::scalar::{Finite, NonFinitePolicy, Representation};

/// A validated scalar whose numerical representation is selected exactly once.
///
/// This is an advanced native interoperability value. Ordinary mathematical
/// objects use `Scalar::declare()` (with the `deferred` feature), optionally
/// followed by `with_representation::<R>()`, initializer attachment and materialization.
/// Selecting a representation on that declaration does not select immediate execution.
///
/// This is a transparent native value, with no graph, allocation or mode flag.
/// Copying it copies the value rather than creating an alias of mutable state.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ScalarValue<R: Representation, P: NonFinitePolicy = Finite> {
    /// The complete native payload; external code cannot invalidate it in place.
    pub(in crate::scalar) value: R,
    /// Compile-time policy, with no stored runtime mode.
    policy: std::marker::PhantomData<P>,
}

impl<R: Representation> ScalarValue<R> {
    /// Validates already typed input without converting its representation.
    pub(crate) fn try_from_native(value: R) -> Result<Self> {
        value.validate()?;
        Ok(Self::from_validated(value))
    }
    /// Selects an exceptional-value policy once when constructing a native object.
    pub(crate) fn try_from_native_with_policy<P: NonFinitePolicy>(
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
    pub(crate) fn from_validated(value: R) -> Self {
        Self {
            value,
            policy: std::marker::PhantomData,
        }
    }
    /// Returns the native value unchanged, without a numerical cast.
    #[inline(always)]
    pub(crate) fn native_value(self) -> R {
        self.value
    }
}

/// Native constants already have their component precision selected by their type.
macro_rules! imaginary_unit {($($component:ty),*)=>{$(impl ScalarValue<crate::scalar::ComplexValue<$component>> {
    /// Constructs the positive imaginary unit directly in this native component precision.
    pub(crate) fn imaginary_unit()->Self {Self::from_validated(crate::scalar::ComplexValue::new(0.0,1.0))}
})*};}
imaginary_unit!(f32, f64);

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
