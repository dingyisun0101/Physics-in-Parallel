#[cfg(feature = "tensor")]
use crate::domain::ResolvedSelection;
use crate::{domain::Axis, initialization::NativeValues};
use std::sync::Arc;
/// One mathematical instruction, with all index names already resolved.
#[derive(Clone)]
pub(super) struct Instruction {
    /// Stable global ordinal retained through component-local lowering.
    pub(super) object: usize,
    /// Mathematical kind selected outside numerical loops.
    pub(super) domain: super::resolve::DomainKind,
    /// Intersected object/operation constraints; aliases cannot weaken a requirement.
    pub(super) domains: crate::domain::DomainSet,
    /// Hard source or first-binding representation requirement.
    pub(super) required: Option<&'static str>,
    /// Explicit physical format; aliases must agree without constraining independent outputs.
    pub(super) required_storage: Option<crate::object::Storage>,
    /// Resolved independently from numerical precision before any filling.
    pub(super) storage: crate::object::Storage,
    /// Mathematical result signature, not byte layout.
    pub(super) axes: Arc<[Axis]>,
    /// Selected source or numerical meaning.
    pub(super) kind: InstructionKind,
    /// Declared or derived lifetime bounds, checked on every initialized object.
    pub(super) integer_bounds: Option<crate::scalar::IntegerBounds>,
    /// Internal partial-sum ranges participate in selection even for bounded results.
    pub(super) intermediate_integer_bounds: Option<crate::scalar::IntegerBounds>,
}

/// Small bound program; instruction dispatch is outside all numerical loops.
#[derive(Clone)]
pub(super) enum InstructionKind {
    /// Exact constant descriptor, converted only in initialization.
    Constant(Arc<str>),
    /// Immutable source values retain their already-selected representation.
    Native(NativeValues),
    /// Primitive metadata and global data dependencies; binding relationships are separate.
    Primitive(std::sync::Arc<dyn crate::object::Primitive>, Vec<usize>),
    /// Addition ties the operands' and result's representations.
    Addition(usize, usize),
    /// Copies one scalar into each destination entry.
    Broadcast(usize),
    /// Full logical-order reduction into an order-zero scalar.
    #[cfg(feature = "tensor")]
    Sum(usize),
    /// A metadata mapping aliases one preceding allocation within the launch.
    #[cfg(feature = "tensor")]
    View(usize, ResolvedSelection),
}
