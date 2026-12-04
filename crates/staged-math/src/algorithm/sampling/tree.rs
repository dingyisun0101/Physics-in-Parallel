//! One typed Fenwick implementation serves native interoperation and wider mathematical summaries.
use crate::{Error, ErrorKind, Result};
use num_traits::PrimInt;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct FenwickTree<T: PrimInt> {
    tree: Vec<T>,
    total: T,
}
impl<T: PrimInt> FenwickTree<T> {
    /// Builds directly from a typed source accessor; no widened array is materialized.
    pub(super) fn new(length: usize, mut weight: impl FnMut(usize) -> Result<T>) -> Result<Self> {
        let slots = length.checked_add(1).ok_or_else(capacity)?;
        let mut tree = vec![T::zero(); slots];
        let mut total = T::zero();
        for ordinal in 0..length {
            let value = weight(ordinal)?;
            if value < T::zero() {
                return Err(Error::new(
                    ErrorKind::Domain,
                    "sampling weights must be nonnegative Integers",
                ));
            }
            total = total.checked_add(&value).ok_or_else(capacity)?;
            let slot = ordinal + 1;
            tree[slot] = tree[slot].checked_add(&value).ok_or_else(capacity)?;
            if let Some(parent) = slot
                .checked_add(low_bit(slot))
                .filter(|&parent| parent < slots)
            {
                tree[parent] = tree[parent].checked_add(&tree[slot]).ok_or_else(capacity)?;
            }
        }
        Ok(Self { tree, total })
    }
    pub(super) fn total(&self) -> T {
        self.total
    }
    /// Validated nonnegative weights bound every affected partial sum by the new total.
    pub(super) fn replace(&mut self, ordinal: usize, previous: T, value: T) -> Result<()> {
        if value > previous {
            let amount = value - previous;
            let total = self.total.checked_add(&amount).ok_or_else(capacity)?;
            let mut slot = ordinal + 1;
            while slot < self.tree.len() {
                self.tree[slot] = self.tree[slot] + amount;
                slot = next(slot, self.tree.len());
            }
            self.total = total;
        } else {
            let amount = previous - value;
            let mut slot = ordinal + 1;
            while slot < self.tree.len() {
                self.tree[slot] = self.tree[slot] - amount;
                slot = next(slot, self.tree.len());
            }
            self.total = self.total - amount;
        }
        Ok(())
    }
    /// Caller validates balances first. Shared ancestors never receive a transient credit.
    pub(super) fn transfer(&mut self, from: usize, to: usize, amount: T) {
        let (mut debit, mut credit) = (from + 1, to + 1);
        while debit != credit && (debit < self.tree.len() || credit < self.tree.len()) {
            if debit < credit {
                self.tree[debit] = self.tree[debit] - amount;
                debit = next(debit, self.tree.len());
            } else {
                self.tree[credit] = self.tree[credit] + amount;
                credit = next(credit, self.tree.len());
            }
        }
    }
    pub(super) fn prefix(&self, mut end: usize) -> T {
        let mut sum = T::zero();
        while end > 0 {
            sum = sum + self.tree[end];
            end -= low_bit(end);
        }
        sum
    }
    pub(super) fn select(&self, order: T) -> Option<usize> {
        if order < T::zero() || order >= self.total {
            return None;
        }
        let length = self.tree.len() - 1;
        let mut ordinal = 0_usize;
        let mut accumulated = T::zero();
        let mut step = 1_usize << (usize::BITS - 1 - length.leading_zeros());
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
}
fn low_bit(value: usize) -> usize {
    value.isolate_lowest_one()
}
fn next(value: usize, length: usize) -> usize {
    value.checked_add(low_bit(value)).unwrap_or(length)
}
pub(super) fn capacity() -> Error {
    Error::new(
        ErrorKind::Overflow,
        "sampling summary exceeds its fixed Integer capacity",
    )
}
