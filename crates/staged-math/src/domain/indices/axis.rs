use crate::{Error, ErrorKind, Result};
use std::{ops::RangeInclusive, sync::Arc};

/// A mathematical element index, distinct from an axis ordinal or byte offset.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Index {
    /// An integral component or lattice-site label.
    Integer(i128),
    /// A named component or categorical label.
    Label(Arc<str>),
}

impl From<&str> for Index {
    fn from(value: &str) -> Self {
        Self::Label(Arc::from(value))
    }
}
/// Supports native integral metadata without casting numerical array values.
macro_rules! index_from {
    ($($kind:ty),*) => {$(impl From<$kind> for Index {
        fn from(value: $kind) -> Self { Self::Integer(i128::from(value)) }
    })*};
}
index_from!(i8, i16, i32, i64, i128, u8, u16, u32, u64);

/// Logical labels in their declared order, independently of physical layout.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(
        try_from = "super::serialization::IndexSetWire",
        into = "super::serialization::IndexSetWire"
    )
)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum IndexSet {
    /// A consecutive inclusive integer domain, or an explicit empty domain.
    Integers {
        /// First logical index; the default is one.
        first: i128,
        /// Number of logical elements; zero denotes an empty domain.
        length: usize,
    },
    /// An ordered arithmetic progression of unique integer labels, including descending order.
    ArithmeticProgression {
        /// First mathematical label.
        first: i128,
        /// Nonzero signed difference between successive labels.
        step: i128,
        /// Number of labels; zero explicitly denotes an empty domain.
        length: usize,
    },
    /// Unique named labels in declared component order.
    Labels(Arc<[Arc<str>]>),
}

impl IndexSet {
    /// Validates mathematical labels independently of an axis name or storage layout.
    pub(crate) fn validate(&self) -> Result<()> {
        match self {
            IndexSet::ArithmeticProgression {
                first,
                step,
                length,
            } => {
                if *step == 0 {
                    return Err(Error::new(
                        ErrorKind::Indices,
                        "integer index progression requires a nonzero step",
                    ));
                }
                if *length > 0 {
                    integer_progression_at(*first, *step, *length - 1)?;
                }
            }
            IndexSet::Integers { first, length } if *length > 0 => {
                first.checked_add((*length - 1) as i128).ok_or_else(|| {
                    Error::new(
                        ErrorKind::Indices,
                        "axis labels exceed the supported integer range",
                    )
                })?;
            }
            IndexSet::Labels(labels) => {
                let mut seen = std::collections::HashSet::new();
                if labels
                    .iter()
                    .any(|label| label.is_empty() || !seen.insert(label.as_ref()))
                {
                    return Err(Error::new(
                        ErrorKind::Indices,
                        "component labels must be nonempty and unique",
                    ));
                }
            }
            _ => {}
        }
        Ok(())
    }
    /// Returns cardinality rather than a maximum logical index.
    pub fn len(&self) -> usize {
        match self {
            Self::Integers { length, .. } | Self::ArithmeticProgression { length, .. } => *length,
            Self::Labels(labels) => labels.len(),
        }
    }
    /// Reports an explicitly empty mathematical domain.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Recovers an existing mathematical label from a private, checked ordinal.
    pub(crate) fn at_position(&self, position: usize) -> Result<Index> {
        if position >= self.len() {
            return Err(Error::new(
                ErrorKind::Indices,
                "internal ordinal is outside the declared index set",
            ));
        }
        match self {
            Self::ArithmeticProgression { first, step, .. } => {
                integer_progression_at(*first, *step, position).map(Index::Integer)
            }
            Self::Integers { first, .. } => first
                .checked_add(position as i128)
                .map(Index::Integer)
                .ok_or_else(|| Error::new(ErrorKind::Indices, "integer label overflow")),
            Self::Labels(labels) => Ok(Index::Label(Arc::clone(&labels[position]))),
        }
    }
    /// Converts an externally supplied logical label to a checked internal position.
    #[cfg(feature = "tensor")]
    pub(crate) fn position(&self, index: &Index) -> Result<usize> {
        let position = match (self, index) {
            (Self::ArithmeticProgression { first, step, .. }, Index::Integer(index)) => {
                if (*step > 0 && index < first) || (*step < 0 && index > first) || *step == 0 {
                    None
                } else {
                    let distance = index.abs_diff(*first);
                    let increment = step.unsigned_abs();
                    if distance.is_multiple_of(increment) {
                        usize::try_from(distance / increment).ok()
                    } else {
                        None
                    }
                }
            }
            (Self::Integers { first, .. }, Index::Integer(index)) => index
                .checked_sub(*first)
                .and_then(|offset| usize::try_from(offset).ok()),
            (Self::Labels(labels), Index::Label(index)) => {
                labels.iter().position(|label| label == index)
            }
            _ => None,
        };
        position
            .filter(|position| *position < self.len())
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::Indices,
                    format!("logical index {index:?} is outside {self:?}"),
                )
            })
    }
}

/// One mathematical argument, with an optional name, independent of storage stride.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(
        try_from = "super::serialization::AxisWire",
        into = "super::serialization::AxisWire"
    )
)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Axis {
    /// Locally unique selection name; not a physical space identifier.
    name: Option<Arc<str>>,
    /// Labels and their declared order.
    indices: IndexSet,
}

impl Axis {
    /// Defines ordered labels `first, first + step, ...` without allocating a label list.
    /// The step must be nonzero and every label must fit the mathematical i128 index range.
    pub fn with_index_progression(first: i128, step: i128, length: usize) -> Result<Self> {
        Self::new(
            None,
            IndexSet::ArithmeticProgression {
                first,
                step,
                length,
            },
        )
    }
    /// Defines default mathematical component indices one through length.
    pub fn with_length(length: usize) -> Result<Self> {
        Self::new(None, IndexSet::Integers { first: 1, length })
    }
    /// Defines an inclusive integer index set; reversed ranges are rejected.
    pub fn with_integer_indices<T: Copy + TryInto<i128>>(range: RangeInclusive<T>) -> Result<Self> {
        let first = (*range.start()).try_into().map_err(|_| {
            Error::new(
                ErrorKind::Indices,
                "index origin exceeds supported metadata range",
            )
        })?;
        let last = (*range.end()).try_into().map_err(|_| {
            Error::new(
                ErrorKind::Indices,
                "index endpoint exceeds supported metadata range",
            )
        })?;
        if last < first {
            return Err(Error::new(
                ErrorKind::Indices,
                "inclusive index range is reversed; use with_length(0) for an empty domain",
            ));
        }
        let length = last
            .checked_sub(first)
            .and_then(|distance| distance.checked_add(1))
            .and_then(|length| usize::try_from(length).ok())
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::Indices,
                    "index range is reversed or exceeds supported length",
                )
            })?;
        Self::new(None, IndexSet::Integers { first, length })
    }
    /// Defines unique component labels, preserving the caller's declared order.
    pub fn with_labels<S: AsRef<str>>(labels: impl IntoIterator<Item = S>) -> Result<Self> {
        let labels: Vec<Arc<str>> = labels
            .into_iter()
            .map(|label| Arc::from(label.as_ref()))
            .collect();
        Self::new(None, IndexSet::Labels(labels.into()))
    }
    /// Validates a locally named logical index slot.
    pub(crate) fn new(name: Option<&str>, mut indices: IndexSet) -> Result<Self> {
        if name.is_some_and(str::is_empty) {
            return Err(Error::new(ErrorKind::Indices, "axis name must be nonempty"));
        }
        indices.validate()?;
        if let IndexSet::ArithmeticProgression {
            first,
            step,
            length,
        } = indices
            && (step == 1 || length <= 1)
        {
            indices = IndexSet::Integers { first, length };
        }
        Ok(Self {
            name: name.map(Arc::from),
            indices,
        })
    }
    /// Copies this index set under a different local axis name; labels and order are unchanged.
    pub fn with_name(&self, name: &str) -> Result<Self> {
        Self::new(Some(name), self.indices.clone())
    }
    /// Removes an optional name without changing mathematical indices or order.
    pub fn without_name(&self) -> Self {
        Self {
            name: None,
            indices: self.indices.clone(),
        }
    }
    /// Preserves an optional name during internal structural transformations.
    #[cfg(feature = "tensor")]
    pub(crate) fn with_optional_name(&self, name: Option<&str>) -> Result<Self> {
        Self::new(name, self.indices.clone())
    }
    /// Borrows the optional selection name; names never trigger automatic alignment.
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }
    /// Borrows logical index labels in their declared order.
    pub fn index_set(&self) -> &IndexSet {
        &self.indices
    }
    /// Returns the dimension length, not its largest logical index.
    pub fn len(&self) -> usize {
        self.indices.len()
    }
    /// Reports an explicitly empty dimension.
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }
}

/// Monotone unsigned coordinates cover the complete signed index range. Unlike
/// signed multiply-then-add, this accepts valid progressions crossing i128::MIN
/// to i128::MAX even when their displacement alone exceeds i128::MAX.
pub(super) fn integer_progression_at(first: i128, step: i128, ordinal: usize) -> Result<i128> {
    let origin = (first as u128) ^ (1_u128 << 127);
    let distance = step.unsigned_abs().checked_mul(ordinal as u128);
    let position = distance.and_then(|distance| {
        if step < 0 {
            origin.checked_sub(distance)
        } else {
            origin.checked_add(distance)
        }
    });
    position
        .map(|position| (position ^ (1_u128 << 127)) as i128)
        .ok_or_else(|| {
            Error::new(
                ErrorKind::Indices,
                "integer index progression exceeds the supported label range",
            )
        })
}

/// Checks local names and representable total size before any numerical filling.
pub(crate) fn validate_axes(axes: &[Axis]) -> Result<usize> {
    let mut names = std::collections::HashSet::new();
    for axis in axes {
        if axis.name().is_some_and(|name| !names.insert(name)) {
            return Err(Error::new(
                ErrorKind::Indices,
                "axis names must resolve uniquely within an object",
            ));
        }
    }
    if axes.iter().any(Axis::is_empty) {
        return Ok(0);
    }
    axes.iter().try_fold(1_usize, |size, axis| {
        size.checked_mul(axis.len()).ok_or_else(|| {
            Error::new(
                ErrorKind::Indices,
                "tensor element count exceeds supported length",
            )
        })
    })
}

/// Compares mathematical labels by slot; selection names are not space identity.
pub(crate) fn compatible_axes(left: &[Axis], right: &[Axis]) -> Result<()> {
    if left.len() != right.len()
        || left
            .iter()
            .zip(right)
            .any(|(left, right)| left.index_set() != right.index_set())
    {
        return Err(Error::new(
            ErrorKind::Indices,
            "corresponding logical index sets and ordering must match",
        ));
    }
    Ok(())
}
