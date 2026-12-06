use crate::{
    initialization::{Initializer, InitializerKind, NativeValues},
    scalar::Representation,
};

/// Retains already typed input; this does not fill an independent ready object.
fn source_values<R: Representation>(values: Vec<R>) -> Initializer {
    Initializer {
        kind: InitializerKind::Native(NativeValues::new(values)),
    }
}

/// Retains one already typed scalar input without requiring a one-entry Vec.
/// Attach it to `Scalar::declare()` with `with_initializer`; the input retains its
/// existing bit patterns but does not select the object dtype, materialize or cast it.
fn source_value<R: Representation>(value: R) -> Initializer {
    source_values(vec![value])
}

impl<R: Representation> From<Vec<R>> for Initializer {
    fn from(values: Vec<R>) -> Self {
        source_values(values)
    }
}
impl<R: Representation> crate::initialization::InitializerRecipe<crate::scalar::Scalar> for R {
    fn define(self, axes: &[crate::domain::Axis]) -> crate::Result<crate::scalar::Scalar> {
        crate::initialization::InitializerRecipe::define(source_value(self), axes)
    }
}
impl<R: Representation> crate::initialization::InitializerRecipe<crate::scalar::Scalar> for Vec<R> {
    fn define(self, axes: &[crate::domain::Axis]) -> crate::Result<crate::scalar::Scalar> {
        crate::initialization::InitializerRecipe::define(source_values(self), axes)
    }
}

impl<R: Representation> From<R> for Initializer {
    fn from(value: R) -> Self {
        source_value(value)
    }
}

/// Fixed-width backend test data; ordinary public source recipes do not choose a width.
#[cfg(test)]
pub(crate) fn fixed_width_values<R: Representation>(values: Vec<R>) -> Initializer {
    Initializer::composed(move |axes| {
        source_values(values.clone())
            .into_definition(axes.to_vec().into())?
            .with_representation::<R>()
    })
}
/// Scalar fixture for tests whose ABI is part of their numerical oracle.
#[cfg(test)]
pub(crate) fn fixed_width_value<R: Representation>(value: R) -> Initializer {
    fixed_width_values(vec![value])
}
