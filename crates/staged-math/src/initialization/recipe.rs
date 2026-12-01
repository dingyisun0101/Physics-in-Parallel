use crate::{domain::Domain, scalar::Scalar};
use std::marker::PhantomData;

/// Mathematical recipe for the initial values of an independent object.
#[derive(Clone, Debug)]
pub struct Initializer<D: Domain> {
    /// Numerical meaning, with no machine representation or filled array.
    pub(crate) kind: InitializerKind<D>,
}

/// Built-in initialization meanings lowered after representation binding.
#[derive(Clone, Debug)]
pub(crate) enum InitializerKind<D: Domain> {
    /// Additive identity of the selected mathematical domain.
    Zero(PhantomData<D>),
    /// Multiplicative identity of the selected mathematical domain.
    One(PhantomData<D>),
    /// One shared scalar definition supplies every entry.
    Constant(Scalar<D>),
    /// Already rounded single-precision input; source dtype must be retained.
    NativeF32(std::sync::Arc<Vec<f32>>),
    /// Already rounded double-precision input; source dtype must be retained.
    NativeF64(std::sync::Arc<Vec<f64>>),
}

impl<D: Domain> Initializer<D> {
    /// Checks known input cardinality without decoding or creating ready state.
    pub(crate) fn validate_length(&self, expected: usize) -> crate::Result<()> {
        let length = match &self.kind {
            InitializerKind::NativeF32(values) => Some(values.len()),
            InitializerKind::NativeF64(values) => Some(values.len()),
            _ => None,
        };
        if length.is_some_and(|length| length != expected) {
            return Err(crate::Error::new(
                crate::ErrorKind::Indices,
                "native input length does not match the object's logical index sets",
            ));
        }
        Ok(())
    }
}

/// Describes filling with the additive identity; no elements are filled now.
pub fn zeros<D: Domain>() -> Initializer<D> {
    Initializer {
        kind: InitializerKind::Zero(PhantomData),
    }
}
/// Describes filling with the multiplicative identity; no elements are filled now.
pub fn ones<D: Domain>() -> Initializer<D> {
    Initializer {
        kind: InitializerKind::One(PhantomData),
    }
}
/// Describes a constant initializer without binding or copying numerical values.
pub fn constant<D: Domain>(value: Scalar<D>) -> Initializer<D> {
    Initializer {
        kind: InitializerKind::Constant(value),
    }
}
