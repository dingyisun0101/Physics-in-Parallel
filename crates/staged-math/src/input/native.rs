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
