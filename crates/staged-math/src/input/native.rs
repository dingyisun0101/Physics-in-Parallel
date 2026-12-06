use crate::{
    initialization::{Initializer, InitializerKind, NativeValues},
    scalar::Representation,
};

/// Retains already typed input; this does not fill an independent ready object.
pub fn native_values<R: Representation>(values: Vec<R>) -> Initializer {
    Initializer {
        kind: InitializerKind::Native(NativeValues::new(values)),
    }
}

/// Retains one already typed scalar input without requiring a one-entry Vec.
/// Attach it to `Scalar::declare()` with `with_initializer`; the input fixes its
/// existing dtype but does not materialize the object or implicitly cast it.
pub fn native_value<R: Representation>(value: R) -> Initializer {
    native_values(vec![value])
}
