use crate::scalar::ScalarArithmetic;

/// Facts about this initialization's immutable values, never future mutable state.
#[derive(Clone, Copy)]
pub(super) struct Interval<R> {
    /// Every entry is at least this finite value.
    minimum: R,
    /// Every entry is at most this finite value.
    maximum: R,
}

impl<R: ScalarArithmetic + PartialOrd> Interval<R> {
    /// Borrows the endpoints of a proven enclosing interval.
    pub(super) fn endpoints(&self) -> (R, R) {
        (self.minimum, self.maximum)
    }
    /// A constant's range is known without examining its repeated entries.
    pub(super) fn singleton(value: R) -> Self {
        Self {
            minimum: value,
            maximum: value,
        }
    }

    /// Extends a range during the required validation of finite source values.
    pub(super) fn include(&mut self, value: R) {
        if value < self.minimum {
            self.minimum = value;
        }
        if value > self.maximum {
            self.maximum = value;
        }
    }

    /// Monotonic finite addition proves every sum representable from endpoints.
    /// Failure means the proof is inconclusive, not that actual data is invalid.
    pub(super) fn addition(self, right: Self) -> Option<Self> {
        Some(Self {
            minimum: self.minimum.addition(right.minimum).ok()?,
            maximum: self.maximum.addition(right.maximum).ok()?,
        })
    }
}
