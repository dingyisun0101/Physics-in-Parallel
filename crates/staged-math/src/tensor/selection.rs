use super::{Axis, Index, IndexSet};
use crate::{Error, ErrorKind, Result};
use std::{ops::RangeInclusive, sync::Arc};

/// An explicit composition of logical axis selections, never flat memory offsets.
#[derive(Clone, Debug, Default)]
pub struct Selection {
    /// Each named axis is selected at most once within this composition step.
    selectors: Vec<(String, Selector)>,
}

/// One explicit restriction of a mathematical argument.
#[derive(Clone, Debug)]
enum Selector {
    /// Keep the axis and an inclusive interval of its logical integer labels.
    Range(i128, i128),
    /// Explicitly fix and remove one argument.
    Fixed(Index),
}

/// Checked selected indices and their source-position ranges.
#[derive(Clone, Debug)]
pub(in crate::tensor) struct ResolvedSelection {
    /// Result axes retain their labels rather than being rebased.
    pub(in crate::tensor) axes: Arc<[Axis]>,
    /// Source ordinal ranges used only internally for conservative overlap proofs.
    pub(in crate::tensor) ranges: Vec<std::ops::Range<usize>>,
}

impl Selection {
    /// Starts with every axis retained in its original mathematical order.
    pub fn new() -> Self {
        Self::default()
    }
    /// Keeps a named axis and an inclusive range of its original integer labels.
    pub fn select_range<T: Copy + TryInto<i128>>(
        mut self,
        axis: &str,
        range: RangeInclusive<T>,
    ) -> Result<Self> {
        let first = (*range.start()).try_into().map_err(|_| {
            Error::new(
                ErrorKind::Indices,
                "selection origin exceeds supported index range",
            )
        })?;
        let last = (*range.end()).try_into().map_err(|_| {
            Error::new(
                ErrorKind::Indices,
                "selection endpoint exceeds supported index range",
            )
        })?;
        if last < first {
            return Err(Error::new(
                ErrorKind::Indices,
                "selection range is reversed",
            ));
        }
        self.insert(axis, Selector::Range(first, last))?;
        Ok(self)
    }
    /// Explicitly fixes one argument and removes that axis from the result.
    pub fn fix_index(mut self, axis: &str, index: impl Into<Index>) -> Result<Self> {
        self.insert(axis, Selector::Fixed(index.into()))?;
        Ok(self)
    }
    /// Rejects repeated selectors rather than hiding an earlier axis restriction.
    fn insert(&mut self, axis: &str, selection: Selector) -> Result<()> {
        if self.selectors.iter().any(|(name, _)| name == axis) {
            return Err(Error::new(
                ErrorKind::Indices,
                format!("axis {axis:?} selected more than once"),
            ));
        }
        self.selectors.push((axis.into(), selection));
        Ok(())
    }
    /// Resolves names and checked labels once, outside numerical element loops.
    pub(in crate::tensor) fn resolve(&self, axes: &[Axis]) -> Result<ResolvedSelection> {
        if self
            .selectors
            .iter()
            .any(|(name, _)| !axes.iter().any(|axis| axis.name() == name))
        {
            return Err(Error::new(
                ErrorKind::Indices,
                "selection names an unknown axis",
            ));
        }
        let mut selected_axes = Vec::new();
        let mut ranges = Vec::new();
        for axis in axes {
            let selector = self
                .selectors
                .iter()
                .find(|(name, _)| name == axis.name())
                .map(|(_, selector)| selector);
            match selector {
                None => {
                    selected_axes.push(axis.clone());
                    ranges.push(0..axis.len());
                }
                Some(Selector::Fixed(index)) => {
                    let position = axis.index_set().position(index)?;
                    ranges.push(position..position + 1);
                }
                Some(Selector::Range(first, last)) => {
                    let start = axis.index_set().position(&Index::Integer(*first))?;
                    let end = axis.index_set().position(&Index::Integer(*last))?;
                    selected_axes.push(Axis::new(
                        axis.name(),
                        IndexSet::Integers {
                            first: *first,
                            length: end - start + 1,
                        },
                    )?);
                    ranges.push(start..end + 1);
                }
            }
        }
        Ok(ResolvedSelection {
            axes: selected_axes.into(),
            ranges,
        })
    }
}

impl ResolvedSelection {
    /// Proves Cartesian regions disjoint without enumerating numerical elements.
    pub(in crate::tensor) fn disjoint(&self, other: &Self) -> bool {
        self.ranges.iter().any(|range| range.is_empty())
            || other.ranges.iter().any(|range| range.is_empty())
            || self
                .ranges
                .iter()
                .zip(&other.ranges)
                .any(|(left, right)| left.end <= right.start || right.end <= left.start)
    }
}
