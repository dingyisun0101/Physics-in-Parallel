//! Exact categorical state and local count-preserving replacement.
use super::Scalar;
use num_traits::{PrimInt, Unsigned};

/// Invalid label, count layout or count arithmetic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LabelError {
    EmptyCategories,
    LabelOutOfRange,
    SiteOutOfRange { site: usize, sites: usize },
    CountOverflow,
    CountUnderflow,
    CountMismatch { category: usize },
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
            Self::CountUnderflow => f.write_str("the previous label has a zero category count"),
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
pub fn replace_label<L: Scalar + PrimInt + Unsigned, C: Scalar + PrimInt + Unsigned>(
    label: &mut L,
    replacement: L,
    counts: &mut [C],
) -> Result<Option<LabelChange<L>>, LabelError> {
    let previous = *label;
    let old = previous
        .to_usize()
        .filter(|&i| i < counts.len())
        .ok_or(LabelError::LabelOutOfRange)?;
    let new = replacement
        .to_usize()
        .filter(|&i| i < counts.len())
        .ok_or(LabelError::LabelOutOfRange)?;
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
pub fn label_counts<L: Scalar + PrimInt + Unsigned, C: Scalar + PrimInt + Unsigned>(
    labels: &[L],
    categories: usize,
) -> Result<Vec<C>, LabelError> {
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
pub fn validate_label_counts<L: Scalar + PrimInt + Unsigned, C: Scalar + PrimInt + Unsigned>(
    labels: &[L],
    counts: &[C],
) -> Result<(), LabelError> {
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
/// Labels and counts have independent unsigned representations. Immutable access
/// preserves their consistency; changes use `replace`. No model is required.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CountedLabels<L = usize, C = usize> {
    labels: Vec<L>,
    counts: Vec<C>,
}
impl CountedLabels {
    /// Creates a counted field using the default site-label and count representation.
    pub fn new(labels: Vec<usize>, categories: usize) -> Result<Self, LabelError> {
        Self::from_labels(labels, categories)
    }
}
impl<L: Scalar + PrimInt + Unsigned, C: Scalar + PrimInt + Unsigned> CountedLabels<L, C> {
    /// Creates a counted field from labels already in an explicit representation.
    pub fn from_labels(labels: Vec<L>, categories: usize) -> Result<Self, LabelError> {
        let _: C = (labels.len() as u128)
            .try_cast()
            .map_err(|_| LabelError::CountOverflow)?;
        if categories > 0 {
            let _: L = ((categories - 1) as u128)
                .try_cast()
                .map_err(|_| LabelError::LabelOutOfRange)?;
        }
        let counts = label_counts(&labels, categories)?;
        Ok(Self { labels, counts })
    }
    /// Labels in stable site order.
    pub fn labels(&self) -> &[L] {
        &self.labels
    }
    /// Exact counts in category order.
    pub fn counts(&self) -> &[C] {
        &self.counts
    }
    /// Selects narrower or wider label/count representations outside numerical loops.
    /// Conversion is exact for integers and rejects values that do not fit.
    pub fn try_cast<M: Scalar + PrimInt + Unsigned, N: Scalar + PrimInt + Unsigned>(
        self,
    ) -> Result<CountedLabels<M, N>, super::ScalarCastError> {
        // A category can acquire the entire population during later updates.
        // Check that lifetime bound even when every current count fits.
        let population = self
            .counts
            .iter()
            .try_fold(0_u128, |sum, count| {
                sum.checked_add(count.to_u128().expect("unsigned scalar"))
            })
            .ok_or(super::ScalarCastError::RealPartOutOfRange {
                source: "population",
                target: core::any::type_name::<N>(),
            })?;
        let _: N = population.try_cast()?;
        let _: M = (self.counts.len().saturating_sub(1) as u128).try_cast()?;
        let labels = self
            .labels
            .into_iter()
            .map(|v| v.try_cast())
            .collect::<Result<_, _>>()?;
        let counts = self
            .counts
            .into_iter()
            .map(|v| v.try_cast())
            .collect::<Result<_, _>>()?;
        Ok(CountedLabels { labels, counts })
    }

    /// Clones the complete field into a new representation, validating its
    /// category domain and conserved population before allocating the copy.
    pub fn try_clone_as<M: Scalar + PrimInt + Unsigned, N: Scalar + PrimInt + Unsigned>(
        &self,
    ) -> Result<CountedLabels<M, N>, super::ScalarCastError> {
        let population = self
            .counts
            .iter()
            .try_fold(0_u128, |sum, count| {
                sum.checked_add(count.to_u128().expect("unsigned scalar"))
            })
            .ok_or(super::ScalarCastError::RealPartOutOfRange {
                source: "population",
                target: core::any::type_name::<N>(),
            })?;
        let _: N = population.try_cast()?;
        let _: M = (self.counts.len().saturating_sub(1) as u128).try_cast()?;
        let labels = self
            .labels
            .iter()
            .map(|&v| v.try_cast())
            .collect::<Result<_, _>>()?;
        let counts = self
            .counts
            .iter()
            .map(|&v| v.try_cast())
            .collect::<Result<_, _>>()?;
        Ok(CountedLabels { labels, counts })
    }
    /// Replaces one site atomically, returning None if the label is unchanged.
    #[inline]
    pub fn replace(
        &mut self,
        site: usize,
        replacement: L,
    ) -> Result<Option<LabelChange<L>>, LabelError> {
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
