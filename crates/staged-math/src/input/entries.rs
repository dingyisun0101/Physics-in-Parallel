//! Typed mathematical coordinates without a logical-cardinality-sized input array.
use crate::{domain::Index, scalar::Representation};

/// Immutable indexed input. Coordinates follow the destination's declared axis
/// order; omitted coordinates carry the canonical positive-zero/false value.
#[derive(Clone, Debug)]
pub(crate) struct NativeEntries<R: Representation> {
    /// Values keep their already selected native representation.
    pub(crate) entries: Vec<(Vec<Index>, R)>,
}
