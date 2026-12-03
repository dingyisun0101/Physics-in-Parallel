use super::{Axis, AxisSelector, Index, IndexSet, Positions};
use crate::{Error, ErrorKind, Result};
use std::{ops::RangeInclusive, sync::Arc};

/// An explicit composition of logical axis selections, never flat memory offsets.
#[derive(Clone, Debug, Default)]
pub struct Selection {
    /// Each named axis is selected at most once within this composition step.
    selectors: Vec<(AxisSelector, Selector)>,
}

/// One explicit restriction of a mathematical argument.
#[derive(Clone, Debug)]
enum Selector {
    /// Keep the axis and an inclusive interval of its logical integer labels.
    Range(i128, i128),
    /// Retain an explicitly ordered arithmetic progression of integer labels.
    Progression {
        first: i128,
        step: i128,
        length: usize,
    },
    /// Explicitly fix and remove one argument.
    Fixed(Index),
}

/// Checked selected indices and their injective source-position progressions.
#[derive(Clone, Debug)]
pub(crate) struct ResolvedSelection {
    /// Result axes retain their labels rather than being rebased.
    pub(crate) axes: Arc<[Axis]>,
    /// Private ordinal mappings support exact overlap and containment proofs.
    pub(crate) positions: Vec<Positions>,
    /// Explicit role mapping avoids deriving retained axes from optional names.
    pub(crate) retained: Vec<bool>,
}

impl Selection {
    /// Starts with every axis retained in its original mathematical order.
    pub fn new() -> Self {
        Self::default()
    }
    /// Selects `first, first + step, ...` in that order, preserving the original
    /// mathematical labels. Negative steps reverse traversal; zero steps error.
    /// Every nonempty selected label must belong to the source integer axis.
    pub fn select_progression(
        mut self,
        axis: impl Into<AxisSelector>,
        first: i128,
        step: i128,
        length: usize,
    ) -> Result<Self> {
        IndexSet::ArithmeticProgression {
            first,
            step,
            length,
        }
        .validate()?;
        self.insert(
            axis,
            Selector::Progression {
                first,
                step,
                length,
            },
        )?;
        Ok(self)
    }
    /// Keeps an inclusive label interval in the source axis's declared order.
    /// Both endpoints must occur on that integer axis; gaps retain its progression.
    pub fn select_range<T: Copy + TryInto<i128>>(
        mut self,
        axis: impl Into<AxisSelector>,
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
    pub fn fix_index(
        mut self,
        axis: impl Into<AxisSelector>,
        index: impl Into<Index>,
    ) -> Result<Self> {
        self.insert(axis, Selector::Fixed(index.into()))?;
        Ok(self)
    }
    /// Rejects repeated selectors rather than hiding an earlier axis restriction.
    fn insert(&mut self, axis: impl Into<AxisSelector>, selection: Selector) -> Result<()> {
        let axis = axis.into();
        if matches!(&axis, AxisSelector::Position(position) if *position <= 0)
            || matches!(&axis, AxisSelector::Name(name) if name.is_empty())
        {
            return Err(Error::new(
                ErrorKind::Indices,
                "argument names must be nonempty and argument positions begin at one",
            ));
        }
        if self.selectors.iter().any(|(name, _)| name == &axis) {
            return Err(Error::new(
                ErrorKind::Indices,
                format!("axis {axis:?} selected more than once"),
            ));
        }
        self.selectors.push((axis, selection));
        Ok(())
    }
    /// Resolves names and checked labels once, outside numerical element loops.
    pub(crate) fn resolve(&self, axes: &[Axis]) -> Result<ResolvedSelection> {
        let mut resolved = vec![None; axes.len()];
        for (argument, selector) in &self.selectors {
            let position = argument.resolve(axes)?;
            if resolved[position].replace(selector).is_some() {
                return Err(Error::new(
                    ErrorKind::Indices,
                    format!(
                        "argument {} selected more than once through a name or position",
                        position + 1
                    ),
                ));
            }
        }
        let mut selected_axes = Vec::new();
        let mut positions = Vec::new();
        let mut retained = Vec::with_capacity(axes.len());
        for (argument, axis) in axes.iter().enumerate() {
            let selector = resolved[argument];
            retained.push(!matches!(selector, Some(Selector::Fixed(_))));
            match selector {
                None => {
                    selected_axes.push(axis.clone());
                    positions.push(Positions::full(axis.len()));
                }
                Some(Selector::Fixed(index)) => {
                    let position = axis.index_set().position(index)?;
                    positions.push(Positions::between(position, position, 1));
                }
                Some(Selector::Range(first, last)) => {
                    let first_position = axis.index_set().position(&Index::Integer(*first))?;
                    let last_position = axis.index_set().position(&Index::Integer(*last))?;
                    let start = first_position.min(last_position);
                    let end = first_position.max(last_position);
                    let Index::Integer(label) = axis.index_set().at_position(start)? else {
                        unreachable!("integer range endpoints require an integer axis")
                    };
                    let step = integer_step(axis)?;
                    selected_axes.push(
                        Axis::with_index_progression(label, step, end - start + 1).and_then(
                            |declared_axis| declared_axis.with_optional_name(axis.name()),
                        )?,
                    );
                    positions.push(Positions::between(start, end, end - start + 1));
                }
                Some(Selector::Progression {
                    first,
                    step,
                    length,
                }) => {
                    let source_step = integer_step(axis)?;
                    selected_axes.push(
                        Axis::with_index_progression(*first, *step, *length).and_then(
                            |declared_axis| declared_axis.with_optional_name(axis.name()),
                        )?,
                    );
                    if *length == 0 {
                        positions.push(Positions::full(0));
                        continue;
                    }
                    let start = axis.index_set().position(&Index::Integer(*first))?;
                    let end_label =
                        super::axis::integer_progression_at(*first, *step, *length - 1)?;
                    let end = axis.index_set().position(&Index::Integer(end_label))?;
                    if *length > 1
                        && !step
                            .unsigned_abs()
                            .is_multiple_of(source_step.unsigned_abs())
                    {
                        return Err(Error::new(
                            ErrorKind::Indices,
                            "selected progression includes labels absent from the source axis",
                        ));
                    }
                    positions.push(Positions::between(start, end, *length));
                }
            }
        }
        Ok(ResolvedSelection {
            axes: selected_axes.into(),
            positions,
            retained,
        })
    }
}

impl ResolvedSelection {
    /// Proves Cartesian regions disjoint without enumerating numerical elements.
    pub(crate) fn disjoint(&self, other: &Self) -> bool {
        self.positions.iter().any(|range| range.length == 0)
            || other.positions.iter().any(|range| range.length == 0)
            || self
                .positions
                .iter()
                .zip(&other.positions)
                .any(|(left, right)| !left.overlaps(right))
    }
}

/// Rejects integer selectors on categorical axes, including empty selections.
fn integer_step(axis: &Axis) -> Result<i128> {
    match axis.index_set() {
        IndexSet::Integers { .. } => Ok(1),
        IndexSet::ArithmeticProgression { step, .. } => Ok(*step),
        IndexSet::Labels(_) => Err(Error::new(
            ErrorKind::Indices,
            "integer progression selection requires an integer index axis",
        )),
    }
}
