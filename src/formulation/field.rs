//! Field identity shared by model construction and typed observations.
use super::Real;
use core::marker::PhantomData;

/// A mathematical field. Preparation chooses its numeric representation.
#[derive(Debug)]
pub struct Field<D = Real> {
    pub(crate) key: Key,
    domain: PhantomData<D>,
}

/// Logical identity only; this contains no storage or device pointer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Key {
    pub(crate) owner: u64,
    pub(crate) identity: u64,
    pub(crate) index: usize,
}
impl<D> Field<D> {
    pub(super) fn new(key: Key) -> Self {
        Self {
            key,
            domain: PhantomData,
        }
    }
}
impl<D> Copy for Field<D> {}
impl<D> Clone for Field<D> {
    fn clone(&self) -> Self {
        *self
    }
}
