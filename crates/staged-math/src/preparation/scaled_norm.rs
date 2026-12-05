//! Bounded LASSQ blocks combine on a balanced tree without widening precision.
use super::metric::Component;
use crate::{Error, ErrorKind, Result};

/// Each local recurrence has a fixed rounding-depth bound. The binary merge adds
/// logarithmic depth, avoiding a long f32 sum stalling at its mantissa limit.
const BLOCK_LENGTH: usize = 256;
/// One nonnegative scaled sum of squares; a zero scale denotes an empty/zero sum.
#[derive(Clone, Copy)]
struct Block<R: Component> {
    /// Largest admitted magnitude in this partial sum.
    scale: R,
    /// Sum of squared magnitudes relative to scale.
    squares: R,
}
impl<R: Component> Block<R> {
    /// Canonical positive zero is neutral under both update and combination.
    fn empty() -> Self {
        Self {
            scale: R::zero(),
            squares: R::one(),
        }
    }
    /// The classic scaled recurrence keeps ratios at most one and local sums at
    /// most BLOCK_LENGTH. Magnitudes are finite and nonnegative by admission.
    fn push(&mut self, magnitude: R) {
        if magnitude == R::zero() {
            return;
        }
        if self.scale < magnitude {
            let ratio = self.scale.unchecked_ratio(magnitude);
            self.squares = R::one()
                .native_addition(self.squares.bounded_product(ratio).bounded_product(ratio));
            self.scale = magnitude;
        } else if magnitude == self.scale {
            self.squares = self.squares.native_addition(R::one());
        } else {
            let ratio = magnitude.unchecked_ratio(self.scale);
            self.squares = self.squares.native_addition(ratio.bounded_product(ratio));
        }
    }
    /// Combines two scaled sums with no large intermediate square. The complete
    /// entry count is bounded by native array cardinality, well inside f32 range.
    fn combine(self, other: Self) -> Self {
        if self.scale == R::zero() {
            return other;
        }
        if other.scale == R::zero() {
            return self;
        }
        if self.scale < other.scale {
            let ratio = self.scale.unchecked_ratio(other.scale);
            Self {
                scale: other.scale,
                squares: other
                    .squares
                    .native_addition(self.squares.bounded_product(ratio).bounded_product(ratio)),
            }
        } else {
            let ratio = other.scale.unchecked_ratio(self.scale);
            Self {
                scale: self.scale,
                squares: self
                    .squares
                    .native_addition(other.squares.bounded_product(ratio).bounded_product(ratio)),
            }
        }
    }
}
/// Fixed-size stack metadata for a finite admitted source. A level contains at
/// most one completed power-of-two group; no numerical scratch array is allocated.
pub(super) struct ScaledNorm<R: Component> {
    /// Current local recurrence, never exceeding BLOCK_LENGTH entries.
    block: Block<R>,
    /// Number of logical magnitudes in the current block, including zeros.
    count: usize,
    /// One partial per binary level; fixed metadata independent of source length.
    levels: [Option<Block<R>>; usize::BITS as usize + 1],
}
impl<R: Component> ScaledNorm<R> {
    /// Starts an independent accumulator in the source's native real component.
    pub(super) fn new() -> Self {
        Self {
            block: Block::empty(),
            count: 0,
            levels: [None; usize::BITS as usize + 1],
        }
    }
    /// Rejects an unrepresented magnitude before changing the accumulator.
    pub(super) fn push(&mut self, magnitude: R) -> Result<()> {
        magnitude.validate()?;
        if magnitude < R::zero() {
            return Err(Error::new(
                ErrorKind::Domain,
                "scaled norm requires nonnegative magnitudes",
            ));
        }
        self.block.push(magnitude);
        self.count += 1;
        if self.count == BLOCK_LENGTH {
            self.flush();
        }
        Ok(())
    }
    /// Carries complete blocks just like binary addition. A finite native owner
    /// needs fewer than usize::BITS carries, including its final partial block.
    fn flush(&mut self) {
        let mut block = std::mem::replace(&mut self.block, Block::empty());
        self.count = 0;
        let mut level = 0;
        while let Some(previous) = self.levels[level].take() {
            block = previous.combine(block);
            level += 1;
        }
        self.levels[level] = Some(block);
    }
    /// Finishes in native precision, reporting an unrepresentable full norm.
    /// An all-zero or empty input has exactly the canonical positive-zero norm.
    pub(super) fn finish(mut self) -> Result<R> {
        if self.count > 0 {
            self.flush();
        }
        let mut block = Block::empty();
        for partial in self.levels.into_iter().rev().flatten() {
            block = block.combine(partial);
        }
        block.scale.multiplication(block.squares.sqrt())
    }
}
/// Concrete bridges keep the numerical component trait private to preparation;
/// algorithms supply only an iterator of their already selected real component.
#[cfg(feature = "algorithms")]
pub(crate) fn norm_f32(values: impl Iterator<Item = f32>) -> Result<f32> {
    let mut norm = ScaledNorm::new();
    for value in values {
        norm.push(value)?;
    }
    norm.finish()
}
/// Binary64 counterpart; no widening of binary32 input is possible at this boundary.
#[cfg(feature = "algorithms")]
pub(crate) fn norm_f64(values: impl Iterator<Item = f64>) -> Result<f64> {
    let mut norm = ScaledNorm::new();
    for value in values {
        norm.push(value)?;
    }
    norm.finish()
}
