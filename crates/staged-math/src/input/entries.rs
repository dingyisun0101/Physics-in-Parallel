//! Typed mathematical coordinates without a logical-cardinality-sized input array.
use crate::{domain::Index, scalar::Representation};

/// Immutable indexed input. Coordinates follow the destination's declared axis
/// order; omitted coordinates carry the canonical positive-zero/false value.
#[derive(Clone, Debug)]
pub struct NativeEntries<R: Representation> {
    /// Values keep their already selected native representation.
    pub(crate) entries: Vec<(Vec<Index>, R)>,
}
/// Retains explicit entries for sparse initialization. Duplicate or invalid
/// coordinates are rejected when defining the mathematical object; numerical
/// validation and allocation occur during initialization.
pub fn native_entries<R: Representation>(entries: Vec<(Vec<Index>, R)>) -> NativeEntries<R> {
    NativeEntries { entries }
}
