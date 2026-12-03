use super::{Axis, IndexSet};
/// Decimal origins preserve all supported mathematical labels through JSON Value.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) enum IndexSetWire {
    Integers {
        first: String,
        length: usize,
    },
    ArithmeticProgression {
        first: String,
        step: String,
        length: usize,
    },
    Labels(std::sync::Arc<[std::sync::Arc<str>]>),
}
impl From<IndexSet> for IndexSetWire {
    fn from(indices: IndexSet) -> Self {
        match indices {
            IndexSet::ArithmeticProgression {
                first,
                step,
                length,
            } => Self::ArithmeticProgression {
                first: first.to_string(),
                step: step.to_string(),
                length,
            },
            IndexSet::Integers { first, length } => Self::Integers {
                first: first.to_string(),
                length,
            },
            IndexSet::Labels(labels) => Self::Labels(labels),
        }
    }
}
impl TryFrom<IndexSetWire> for IndexSet {
    type Error = crate::Error;
    fn try_from(wire: IndexSetWire) -> crate::Result<Self> {
        let indices = match wire {
            IndexSetWire::ArithmeticProgression {
                first,
                step,
                length,
            } => Self::ArithmeticProgression {
                first: first.parse::<i128>().map_err(|_| {
                    crate::Error::new(
                        crate::ErrorKind::Indices,
                        "encoded progression origin is not a supported decimal integer",
                    )
                })?,
                step: step.parse::<i128>().map_err(|_| {
                    crate::Error::new(
                        crate::ErrorKind::Indices,
                        "encoded progression step is not a supported decimal integer",
                    )
                })?,
                length,
            },
            IndexSetWire::Integers { first, length } => Self::Integers {
                first: first.parse::<i128>().map_err(|_| {
                    crate::Error::new(
                        crate::ErrorKind::Indices,
                        "encoded index origin is not a supported decimal integer",
                    )
                })?,
                length,
            },
            IndexSetWire::Labels(labels) => Self::Labels(labels),
        };
        indices.validate()?;
        Ok(indices)
    }
}
/// Wire axes pass through the same constructor as ordinary mathematical axes.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct AxisWire {
    name: Option<String>,
    indices: IndexSet,
}
impl From<Axis> for AxisWire {
    fn from(axis: Axis) -> Self {
        Self {
            name: axis.name().map(str::to_owned),
            indices: axis.index_set().clone(),
        }
    }
}
impl TryFrom<AxisWire> for Axis {
    type Error = crate::Error;
    fn try_from(wire: AxisWire) -> crate::Result<Self> {
        Self::new(wire.name.as_deref(), wire.indices)
    }
}
