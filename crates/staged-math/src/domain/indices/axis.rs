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
    /// Unique named labels in declared component order.
    Labels(Arc<[Arc<str>]>),
}

impl IndexSet {
    /// Validates mathematical labels independently of an axis name or storage layout.
    pub(crate) fn validate(&self) -> Result<()> {
        match self {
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
            Self::Integers { length, .. } => *length,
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

/// One named mathematical index slot, independent of storage stride.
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
    name: Arc<str>,
    /// Labels and their declared order.
    indices: IndexSet,
}

impl Axis {
    /// Defines default mathematical component indices one through length.
    pub fn with_length(name: &str, length: usize) -> Result<Self> {
        Self::new(name, IndexSet::Integers { first: 1, length })
    }
    /// Defines an inclusive integer index set; reversed ranges are rejected.
    pub fn with_integer_indices<T: Copy + TryInto<i128>>(
        name: &str,
        range: RangeInclusive<T>,
    ) -> Result<Self> {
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
                "inclusive index range is reversed; use with_length(name, 0) for an empty domain",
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
        Self::new(name, IndexSet::Integers { first, length })
    }
    /// Defines unique component labels, preserving the caller's declared order.
    pub fn with_labels<S: AsRef<str>>(
        name: &str,
        labels: impl IntoIterator<Item = S>,
    ) -> Result<Self> {
        let labels: Vec<Arc<str>> = labels
            .into_iter()
            .map(|label| Arc::from(label.as_ref()))
            .collect();
        Self::new(name, IndexSet::Labels(labels.into()))
    }
    /// Validates a locally named logical index slot.
    pub(crate) fn new(name: &str, indices: IndexSet) -> Result<Self> {
        if name.is_empty() {
            return Err(Error::new(ErrorKind::Indices, "axis name must be nonempty"));
        }
        indices.validate()?;
        Ok(Self {
            name: Arc::from(name),
            indices,
        })
    }
    /// Copies this index set under a different local axis name; labels and order are unchanged.
    pub fn renamed(&self, name: &str) -> Result<Self> {
        Self::new(name, self.indices.clone())
    }
    /// Borrows the selection name; names never trigger automatic alignment.
    pub fn name(&self) -> &str {
        &self.name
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

/// Checks local names and representable total size before any numerical filling.
pub(crate) fn validate_axes(axes: &[Axis]) -> Result<usize> {
    let mut names = std::collections::HashSet::new();
    for axis in axes {
        if !names.insert(axis.name()) {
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
