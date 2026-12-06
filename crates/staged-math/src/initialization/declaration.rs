//! Closed declaration machinery shared by ordinary scalar and container roles.
use crate::{Result, domain::Axis};

/// Library roles supply their arity and one validated, unfilled input identity.
/// Initializer authors do not implement this private construction protocol.
pub(crate) trait Declarable: Sized {
    /// Validates the role's arity and mathematical axes without selecting values or dtype.
    fn declare_on_axes(axes: Vec<Axis>) -> Result<Self>;
}

/// Collects the signature once and delegates validation to the role's input constructor.
/// No builder, numerical buffer, execution mode or representation is retained.
pub(crate) fn declare<Object: Declarable>(axes: impl IntoIterator<Item = Axis>) -> Result<Object> {
    Object::declare_on_axes(axes.into_iter().collect())
}
