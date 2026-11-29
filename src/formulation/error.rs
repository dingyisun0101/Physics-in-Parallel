use crate::math::{ScalarCastError, TensorError};
use core::fmt;

/// Construction, binding, or observation failure before a numerical update.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelError {
    /// A field handle belongs to another mathematical model.
    ForeignField,
    /// A field handle does not exist in this prepared state.
    UnknownField,
    /// Field names must be nonempty and unique across domains.
    InvalidName(String),
    /// Simultaneous updates may write each field at most once.
    DuplicateWrite,
    /// Field expressions require identical logical shapes.
    ExpressionShape {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    /// An input has a different mathematical domain, e.g. a fractional count.
    InvalidDomain(&'static str),
    /// Shape, value-count or indexing validation failed.
    Tensor(TensorError),
    /// A setup number cannot be represented by the selected profile.
    Cast(ScalarCastError),
}

impl From<TensorError> for ModelError {
    fn from(value: TensorError) -> Self {
        Self::Tensor(value)
    }
}
impl From<ScalarCastError> for ModelError {
    fn from(value: ScalarCastError) -> Self {
        Self::Cast(value)
    }
}
impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ForeignField => f.write_str("field belongs to another model"),
            Self::UnknownField => f.write_str("unknown model field"),
            Self::InvalidName(name) => {
                write!(f, "field name must be nonempty and unique: {name:?}")
            }
            Self::DuplicateWrite => f.write_str("simultaneous update writes a field twice"),
            Self::ExpressionShape { expected, actual } => {
                write!(f, "expression shape {actual:?} does not match {expected:?}")
            }
            Self::InvalidDomain(domain) => {
                write!(f, "number does not belong to mathematical domain {domain}")
            }
            Self::Tensor(error) => error.fmt(f),
            Self::Cast(error) => error.fmt(f),
        }
    }
}
impl std::error::Error for ModelError {}
