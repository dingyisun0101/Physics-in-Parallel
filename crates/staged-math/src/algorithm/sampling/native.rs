//! Exact nonnegative integer order statistics; no hidden RNG or floating conversions.
use crate::{Error, ErrorKind, Result};
use num_traits::PrimInt;

/// Mutable Fenwick index in one fixed integer representation, including signed widths.
/// Native item identifiers are storage ordinals; weights and orders retain their own type.
/// Draw a native integer order with an explicit sampler, then call `select`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeWeightedIndex<C: PrimInt = usize> {
    weights: Vec<C>,
    tree: Vec<C>,
    total: C,
}
impl<C: PrimInt> NativeWeightedIndex<C> {
    /// Draws one native item ordinal from exact Integer mass and explicit indexed coordinates.
    /// Zero total is an error. Bounds fitting 64 bits retain the existing uniform-index RNG mapping.
    pub fn weighted_sampling(
        &self,
        random: &crate::algorithm::random::IndexedRng,
        coordinates: super::SamplingCoordinates,
    ) -> Result<usize> {
        let order = super::order::random_order(random, coordinates, self.total)?;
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
            super::order::random_order(random, coordinates, self.total - self.weights[excluded])?;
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
        let total = weights
            .iter()
            .try_fold(C::zero(), |sum, &weight| sum.checked_add(&weight))
            .ok_or_else(overflow)?;
        let length = weights.len().checked_add(1).ok_or_else(overflow)?;
        let mut tree = vec![C::zero(); length];
        for (ordinal, &weight) in weights.iter().enumerate() {
            let slot = ordinal + 1;
            tree[slot] = tree[slot].checked_add(&weight).ok_or_else(overflow)?;
            if let Some(parent) = slot
                .checked_add(low_bit(slot))
                .filter(|&parent| parent < tree.len())
            {
                tree[parent] = tree[parent].checked_add(&tree[slot]).ok_or_else(overflow)?;
            }
        }
        Ok(Self {
            weights: weights.to_vec(),
            tree,
            total,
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
        self.total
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
        if weight > previous {
            let amount = weight - previous;
            let total = self.total.checked_add(&amount).ok_or_else(overflow)?;
            let mut slot = ordinal + 1;
            while slot < self.tree.len() {
                self.tree[slot] = self.tree[slot] + amount;
                slot = next_slot(slot, self.tree.len());
            }
            self.total = total;
        } else {
            let amount = previous - weight;
            let mut slot = ordinal + 1;
            while slot < self.tree.len() {
                self.tree[slot] = self.tree[slot] - amount;
                slot = next_slot(slot, self.tree.len());
            }
            self.total = self.total - amount;
        }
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
        let (mut debit, mut credit) = (from + 1, to + 1);
        while debit != credit && (debit < self.tree.len() || credit < self.tree.len()) {
            if debit < credit {
                self.tree[debit] = self.tree[debit] - amount;
                debit = next_slot(debit, self.tree.len());
            } else {
                self.tree[credit] = self.tree[credit] + amount;
                credit = next_slot(credit, self.tree.len());
            }
        }
        Ok(())
    }
    /// Selects a zero-based weighted order; invalid/negative orders and zero totals yield None.
    pub fn select(&self, order: C) -> Option<usize> {
        if order < C::zero() || order >= self.total {
            return None;
        }
        let mut ordinal = 0usize;
        let mut accumulated = C::zero();
        let mut step = 1usize << (usize::BITS - 1 - self.len().leading_zeros());
        while step > 0 {
            let candidate = ordinal.checked_add(step)?;
            if candidate < self.tree.len() && accumulated + self.tree[candidate] <= order {
                ordinal = candidate;
                accumulated = accumulated + self.tree[candidate];
            }
            step >>= 1;
        }
        Some(ordinal)
    }
    /// Selects after excluding an item's full weight, without mutating or rebuilding the tree.
    pub fn select_excluding(&self, order: C, excluded: usize) -> Option<usize> {
        let weight = self.weight(excluded)?;
        if order < C::zero() || order >= self.total - weight {
            return None;
        }
        let mut slot = excluded;
        let mut prefix = C::zero();
        while slot > 0 {
            prefix = prefix + self.tree[slot];
            slot -= low_bit(slot);
        }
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
fn low_bit(value: usize) -> usize {
    value.isolate_lowest_one()
}
fn next_slot(value: usize, length: usize) -> usize {
    value.checked_add(low_bit(value)).unwrap_or(length)
}
