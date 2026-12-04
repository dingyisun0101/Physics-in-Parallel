//! Exact nonnegative integer order statistics; no hidden RNG or floating conversions.
use crate::{Error, ErrorKind, Result};
use num_traits::PrimInt;

/// Mutable Fenwick index in one fixed integer representation, including signed widths.
/// Native item identifiers are storage ordinals; weights and orders retain their own type.
/// Draw a native integer order with an explicit sampler, then call `select`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeWeightedIndex<C: PrimInt = usize> {
    weights: Vec<C>,
    tree: super::tree::FenwickTree<C>,
}
impl<C: PrimInt> NativeWeightedIndex<C> {
    /// Draws one native item ordinal from exact Integer mass and explicit indexed coordinates.
    /// Zero total is an error. Bounds fitting 64 bits retain the existing uniform-index RNG mapping.
    pub fn weighted_sampling(
        &self,
        random: &crate::algorithm::random::IndexedRng,
        coordinates: super::SamplingCoordinates,
    ) -> Result<usize> {
        let order = super::order::random_order(random, coordinates, self.total())?;
        self.select(order).ok_or_else(|| {
            Error::new(
                ErrorKind::Execution,
                "validated weighted order has no item in the sampling index",
            )
        })
    }
    /// Draws after excluding one native item's full weight, without mutating the cache.
    /// Unknown ordinals and zero remaining mass produce errors before drawing.
    pub fn weighted_sampling_excluding(
        &self,
        random: &crate::algorithm::random::IndexedRng,
        coordinates: super::SamplingCoordinates,
        excluded: usize,
    ) -> Result<usize> {
        self.check(excluded)?;
        let order =
            super::order::random_order(random, coordinates, self.total() - self.weights[excluded])?;
        self.select_excluding(order, excluded).ok_or_else(|| {
            Error::new(
                ErrorKind::Execution,
                "validated excluded weighted order has no item in the sampling index",
            )
        })
    }
    /// Builds in linear time; negative weights and overflowing totals fail before publication.
    pub fn new(weights: &[C]) -> Result<Self> {
        if weights.is_empty() {
            return Err(Error::new(
                ErrorKind::Domain,
                "weighted selection requires at least one item",
            ));
        }
        if weights.iter().any(|&value| value < C::zero()) {
            return Err(Error::new(
                ErrorKind::Domain,
                "selection weights must be nonnegative integers",
            ));
        }
        let tree = super::tree::FenwickTree::new(weights.len(), |ordinal| Ok(weights[ordinal]))?;
        Ok(Self {
            weights: weights.to_vec(),
            tree,
        })
    }
    /// Number of native item ordinals, including zero-weight entries.
    pub fn len(&self) -> usize {
        self.weights.len()
    }
    /// Always false for a valid constructed index.
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }
    /// Exact sum in the fixed weight representation.
    pub fn total(&self) -> C {
        self.tree.total()
    }
    /// Borrows current weights in native item order.
    pub fn weights(&self) -> &[C] {
        &self.weights
    }
    /// Reads one weight by an explicit native item ordinal.
    pub fn weight(&self, ordinal: usize) -> Option<C> {
        self.weights.get(ordinal).copied()
    }
    /// Replaces a weight transactionally; no representation change or allocation occurs.
    pub fn set_weight(&mut self, ordinal: usize, weight: C) -> Result<()> {
        self.check(ordinal)?;
        if weight < C::zero() {
            return Err(Error::new(
                ErrorKind::Domain,
                "selection weight cannot be negative",
            ));
        }
        let previous = self.weights[ordinal];
        self.tree.replace(ordinal, previous, weight)?;
        self.weights[ordinal] = weight;
        Ok(())
    }
    /// Transfers exact weight between native items, preserving total and all state on failure.
    /// Shared ancestors receive no transient debit or credit, even at the type's maximum.
    pub fn transfer_weight(&mut self, from: usize, to: usize, amount: C) -> Result<()> {
        self.check(from)?;
        self.check(to)?;
        if amount < C::zero() || amount > self.weights[from] {
            return Err(Error::new(
                ErrorKind::Domain,
                "weight transfer must be nonnegative and no larger than its source balance",
            ));
        }
        if from == to || amount == C::zero() {
            return Ok(());
        }
        let credit = self.weights[to].checked_add(&amount).ok_or_else(overflow)?;
        self.weights[from] = self.weights[from] - amount;
        self.weights[to] = credit;
        self.tree.transfer(from, to, amount);
        Ok(())
    }
    /// Selects a zero-based weighted order; invalid/negative orders and zero totals yield None.
    pub fn select(&self, order: C) -> Option<usize> {
        self.tree.select(order)
    }
    /// Selects after excluding an item's full weight, without mutating or rebuilding the tree.
    pub fn select_excluding(&self, order: C, excluded: usize) -> Option<usize> {
        let weight = self.weight(excluded)?;
        if order < C::zero() || order >= self.total() - weight {
            return None;
        }
        let prefix = self.tree.prefix(excluded);
        self.select(if order >= prefix {
            order + weight
        } else {
            order
        })
    }
    fn check(&self, ordinal: usize) -> Result<()> {
        if ordinal >= self.len() {
            Err(Error::new(
                ErrorKind::Indices,
                format!(
                    "native weighted item {ordinal} lies outside {} items",
                    self.len()
                ),
            ))
        } else {
            Ok(())
        }
    }
}
fn overflow() -> Error {
    Error::new(
        ErrorKind::Overflow,
        "exact weight sum exceeds its fixed integer representation",
    )
}
