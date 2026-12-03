//! Exact categorical state and local count-preserving replacement.
use crate::{Error, ErrorKind, Result};
use num_traits::PrimInt;

/// Invalid label, count layout or count arithmetic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LabelError {
    /// A histogram cannot declare an empty category domain.
    EmptyCategories,
    /// A category ID is negative or outside its declared range.
    LabelOutOfRange,
    /// A storage ordinal does not address this native field.
    SiteOutOfRange {
        /// Requested zero-based native slice ordinal.
        site: usize,
        /// Number of stored sites.
        sites: usize,
    },
    /// The count or its conserved lifetime bound does not fit.
    CountOverflow,
    /// A local count is negative or a debit exceeds its balance.
    CountUnderflow,
    /// Stored count differs from the independently computed histogram.
    CountMismatch {
        /// Category ID with the mismatching count.
        category: usize,
    },
}
impl core::fmt::Display for LabelError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EmptyCategories => f.write_str("a counted field needs at least one category"),
            Self::LabelOutOfRange => f.write_str("label is outside the category range"),
            Self::SiteOutOfRange { site, sites } => {
                write!(f, "site {site} is outside the field of {sites} sites")
            }
            Self::CountOverflow => f.write_str("category count exceeds its representation"),
            Self::CountUnderflow => f.write_str(
                "a category count is negative or the previous label has no unit to debit",
            ),
            Self::CountMismatch { category } => write!(
                f,
                "category {category} count differs from the field histogram"
            ),
        }
    }
}
impl std::error::Error for LabelError {}

/// A successful categorical change; equal labels return no change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LabelChange<L> {
    /// Label before the replacement.
    pub previous: L,
    /// Label after the replacement.
    pub current: L,
}

/// Replaces one label and transfers exactly one unit between category counts.
///
/// Validates local indices and arithmetic before mutation; errors leave both
/// arguments unchanged. The caller establishes global count/label consistency
/// once with `validate_label_counts`. No full-field scan or allocation occurs.
#[inline]
pub fn replace_label<L: PrimInt, C: PrimInt>(
    label: &mut L,
    replacement: L,
    counts: &mut [C],
) -> std::result::Result<Option<LabelChange<L>>, LabelError> {
    let previous = *label;
    let old = previous
        .to_usize()
        .filter(|&i| i < counts.len())
        .ok_or(LabelError::LabelOutOfRange)?;
    let new = replacement
        .to_usize()
        .filter(|&i| i < counts.len())
        .ok_or(LabelError::LabelOutOfRange)?;
    if counts[old] < C::one() || counts[new] < C::zero() {
        return Err(LabelError::CountUnderflow);
    }
    if old == new {
        return Ok(None);
    }
    let decrease = counts[old]
        .checked_sub(&C::one())
        .ok_or(LabelError::CountUnderflow)?;
    let increase = counts[new]
        .checked_add(&C::one())
        .ok_or(LabelError::CountOverflow)?;
    counts[new] = increase;
    counts[old] = decrease;
    *label = replacement;
    Ok(Some(LabelChange {
        previous,
        current: replacement,
    }))
}

/// Counts labels into a new exact histogram, rejecting unrepresentable counts.
pub fn label_counts<L: PrimInt, C: PrimInt>(
    labels: &[L],
    categories: usize,
) -> std::result::Result<Vec<C>, LabelError> {
    if categories == 0 {
        return Err(LabelError::EmptyCategories);
    }
    let mut counts = vec![C::zero(); categories];
    for &label in labels {
        let index = label
            .to_usize()
            .filter(|&i| i < categories)
            .ok_or(LabelError::LabelOutOfRange)?;
        counts[index] = counts[index]
            .checked_add(&C::one())
            .ok_or(LabelError::CountOverflow)?;
    }
    Ok(counts)
}

/// Validates an external field and exact histogram once at a storage boundary.
pub fn validate_label_counts<L: PrimInt, C: PrimInt>(
    labels: &[L],
    counts: &[C],
) -> std::result::Result<(), LabelError> {
    let observed: Vec<C> = label_counts(labels, counts.len())?;
    for (category, (expected, actual)) in counts.iter().zip(observed).enumerate() {
        if *expected != actual {
            return Err(LabelError::CountMismatch { category });
        }
    }
    Ok(())
}

/// Owned categorical field with an exact histogram, independent of geometry.
///
/// Labels and counts have independent integer representations. Negative category IDs or counts are invalid. Immutable access
/// preserves their consistency; changes use `replace`. No model is required.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeCountedLabels<L = usize, C = usize> {
    labels: Vec<L>,
    counts: Vec<C>,
}
impl NativeCountedLabels {
    /// Creates a counted field using the default site-label and count representation.
    pub fn new(labels: Vec<usize>, categories: usize) -> std::result::Result<Self, LabelError> {
        Self::from_labels(labels, categories)
    }
}
impl<L: PrimInt, C: PrimInt> NativeCountedLabels<L, C> {
    /// Creates a counted field from labels already in an explicit representation.
    pub fn from_labels(labels: Vec<L>, categories: usize) -> std::result::Result<Self, LabelError> {
        if C::from(labels.len()).is_none() {
            return Err(LabelError::CountOverflow);
        }
        if categories > 0 && L::from(categories - 1).is_none() {
            return Err(LabelError::LabelOutOfRange);
        }
        let counts = label_counts(&labels, categories)?;
        Ok(Self { labels, counts })
    }
    /// Labels in stable site order; raw slice positions are storage ordinals.
    pub fn labels(&self) -> &[L] {
        &self.labels
    }
    /// Exact counts in category order.
    pub fn counts(&self) -> &[C] {
        &self.counts
    }
    /// Consumes into explicitly chosen label/count representations, checking lifetime bounds.
    pub fn try_into_representation<M: PrimInt, N: PrimInt>(
        self,
    ) -> std::result::Result<NativeCountedLabels<M, N>, Box<crate::OperationFailure<Self>>> {
        self.try_clone_as()
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self)))
    }
    /// Clones into new representations without altering this object's binding.
    pub fn try_clone_as<M: PrimInt, N: PrimInt>(&self) -> Result<NativeCountedLabels<M, N>> {
        let population = self.labels.len();
        if N::from(population).is_none() || M::from(self.counts.len().saturating_sub(1)).is_none() {
            return Err(Error::new(
                ErrorKind::Representation,
                "category domain or conserved population does not fit the requested representation",
            ));
        }
        let convert = || {
            Error::new(
                ErrorKind::Representation,
                "categorical conversion cannot preserve the integer value",
            )
        };
        let labels = self
            .labels
            .iter()
            .map(|&value| M::from(value).ok_or_else(convert))
            .collect::<Result<Vec<_>>>()?;
        let counts = self
            .counts
            .iter()
            .map(|&value| N::from(value).ok_or_else(convert))
            .collect::<Result<Vec<_>>>()?;
        Ok(NativeCountedLabels { labels, counts })
    }
    /// Replaces one site atomically, returning None if the label is unchanged.
    #[inline]
    pub fn replace(
        &mut self,
        site: usize,
        replacement: L,
    ) -> std::result::Result<Option<LabelChange<L>>, LabelError> {
        let sites = self.labels.len();
        let label = self
            .labels
            .get_mut(site)
            .ok_or(LabelError::SiteOutOfRange { site, sites })?;
        replace_label(label, replacement, &mut self.counts)
    }
    /// Returns both owned buffers without copying.
    pub fn into_parts(self) -> (Vec<L>, Vec<C>) {
        (self.labels, self.counts)
    }
}
