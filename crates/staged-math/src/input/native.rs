use crate::{
    initialization::{Initializer, InitializerKind, NativeValues},
    scalar::Representation,
};

/// Retains already typed input; this does not fill an independent ready object.
pub fn native_values<R: Representation>(values: Vec<R>) -> Initializer<R::Domain> {
    Initializer {
        kind: InitializerKind::Native(NativeValues::new(values)),
    }
}

/// Retains one already typed scalar input without requiring a one-entry Vec.
pub fn native_value<R: Representation>(value: R) -> Initializer<R::Domain> {
    native_values(vec![value])
}
