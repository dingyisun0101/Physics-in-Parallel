//! Mathematical argument selection, independent of optional names and storage ordinals.
#[cfg(feature = "tensor")]
use super::Axis;
#[cfg(feature = "tensor")]
use crate::{Error, ErrorKind, Result};
use std::sync::Arc;

/// Selects an argument by its optional name or its one-based mathematical position.
/// An integer here selects an axis, not an element label or a native storage ordinal.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AxisSelector {
    /// An explicitly supplied, locally unique argument name.
    Name(Arc<str>),
    /// One-based argument position; zero and positions outside the signature error.
    Position(i128),
}

impl From<&str> for AxisSelector {
    fn from(name: &str) -> Self {
        Self::Name(Arc::from(name))
    }
}
impl From<String> for AxisSelector {
    fn from(name: String) -> Self {
        Self::Name(name.into())
    }
}
impl From<&String> for AxisSelector {
    fn from(name: &String) -> Self {
        Self::from(name.as_str())
    }
}
impl From<usize> for AxisSelector {
    fn from(position: usize) -> Self {
        Self::Position(position as i128)
    }
}
macro_rules! integer_position {
    ($($integer:ty),*) => {$(impl From<$integer> for AxisSelector {
        fn from(position: $integer) -> Self { Self::Position(i128::from(position)) }
    })*};
}
integer_position!(i8, i16, i32, i64, i128, u8, u16, u32, u64);
impl From<&AxisSelector> for AxisSelector {
    fn from(selector: &AxisSelector) -> Self {
        selector.clone()
    }
}

impl AxisSelector {
    /// Resolves metadata once, before numerical traversal.
    #[cfg(feature = "tensor")]
    pub(crate) fn resolve(&self, axes: &[Axis]) -> Result<usize> {
        match self {
            Self::Position(position) => position
                .checked_sub(1)
                .and_then(|index| usize::try_from(index).ok())
                .filter(|&index| index < axes.len())
                .ok_or_else(|| {
                    Error::new(
                        ErrorKind::Indices,
                        format!("argument position {position} is outside 1..={}", axes.len()),
                    )
                }),
            Self::Name(name) => axes
                .iter()
                .position(|axis| axis.name() == Some(name.as_ref()))
                .ok_or_else(|| {
                    Error::new(
                        ErrorKind::Indices,
                        format!("no argument has the name {name:?}"),
                    )
                }),
        }
    }
}
