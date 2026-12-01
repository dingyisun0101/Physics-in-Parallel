use crate::scalar::ScalarArithmetic;

/// Facts about this initialization's immutable values, never future mutable state.
#[derive(Clone, Copy)]
pub(crate) struct Interval<R> {
    /// Every entry is at least this finite value.
    minimum: R,
    /// Every entry is at most this finite value.
    maximum: R,
}

impl<R: ScalarArithmetic + PartialOrd> Interval<R> {
    /// Exact integer interval arithmetic bounds every partial sum. Floating
    /// sequential rounding requires a different proof and must not call this.
    #[cfg(feature = "tensor")]
    pub(super) fn integer_summation(mut self, length: usize, zero: R) -> Option<Self> {
        self.include(zero);
        let mut count = length;
        let mut result = Self::singleton(zero);
        while count != 0 {
            if count & 1 != 0 {
                result = result.addition(self)?;
            }
            count >>= 1;
            if count != 0 {
                self = self.addition(self)?;
            }
        }
        Some(result)
    }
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
