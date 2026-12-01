use crate::{
    domain::Real,
    initialization::{Initializer, InitializerKind},
    scalar::Representation,
};
use std::sync::Arc;

/// Native input capability available for the implemented dense input paths.
pub trait NativeInput: Representation<Domain = Real> {
    /// Retains source values and representation without converting them.
    fn into_initializer(values: Vec<Self>) -> Initializer<Real>;
}
impl NativeInput for f32 {
    fn into_initializer(values: Vec<Self>) -> Initializer<Real> {
        Initializer {
            kind: InitializerKind::NativeF32(Arc::new(values)),
        }
    }
}
impl NativeInput for f64 {
    fn into_initializer(values: Vec<Self>) -> Initializer<Real> {
        Initializer {
            kind: InitializerKind::NativeF64(Arc::new(values)),
        }
    }
}

/// Retains already typed input; this does not fill an independent ready object.
pub fn native_values<R: NativeInput>(values: Vec<R>) -> Initializer<Real> {
    R::into_initializer(values)
}
