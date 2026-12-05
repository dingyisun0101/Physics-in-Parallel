//! Coalesced logical index traversal, independent of representation and backend.
use super::{element::Element, general::failure, output::OutputEntries};
use crate::{Error, ErrorKind, domain::Axis, object::BinaryArithmetic};
/// One argument contributes independent nonnegative source-address increments.
#[derive(Clone, Copy)]
struct Step {
    length: usize,
    left: usize,
    right: usize,
}
/// Only index-sized bookkeeping is retained. No Cartesian index table or numeric
/// data is created during preparation, and no output-times-term ordinal is needed.
pub(super) struct IndexPlan {
    free: Vec<Step>,
    terms: Vec<Step>,
    block: Step,
    blocks: usize,
}
impl IndexPlan {
    /// Input maps name free arguments followed by contracted arguments. Dense
    /// logical strides are computed separately for each actual input shape.
    pub(super) fn new(
        free: &[usize],
        terms: &[usize],
        left: &[usize],
        right: &[usize],
    ) -> crate::Result<Self> {
        if free.contains(&0) || terms.contains(&0) {
            return Ok(Self {
                free: Vec::new(),
                terms: Vec::new(),
                block: Step {
                    length: 1,
                    left: 0,
                    right: 0,
                },
                blocks: 0,
            });
        }
        let mut steps = free
            .iter()
            .chain(terms)
            .map(|&length| Step {
                length,
                left: 0,
                right: 0,
            })
            .collect::<Vec<_>>();
        for (input, is_left) in [(left, true), (right, false)] {
            let mut stride = 1usize;
            for &slot in input.iter().rev() {
                if is_left {
                    steps[slot].left = stride;
                } else {
                    steps[slot].right = stride;
                }
                stride = stride.checked_mul(steps[slot].length).ok_or_else(|| {
                    Error::new(
                        ErrorKind::Indices,
                        "input index strides exceed addressable metadata",
                    )
                })?;
            }
        }
        let mut contracted = steps.split_off(free.len());
        steps.retain(|step| step.length > 1);
        contracted.retain(|step| step.length > 1);
        let mut block = contracted.pop().unwrap_or(Step {
            length: 1,
            left: 0,
            right: 0,
        });
        while contracted.last().is_some_and(|step| {
            step.left == block.left * block.length && step.right == block.right * block.length
        }) {
            let step = contracted.pop().expect("last contracted argument");
            block.length = block.length.checked_mul(step.length).ok_or_else(|| {
                Error::new(ErrorKind::Indices, "contracted block length overflow")
            })?;
        }
        let blocks = contracted
            .iter()
            .try_fold(1usize, |n, step| n.checked_mul(step.length))
            .ok_or_else(|| Error::new(ErrorKind::Indices, "contracted index length overflow"))?;
        Ok(Self {
            free: steps,
            terms: contracted,
            block,
            blocks,
        })
    }
    /// Static short blocks expose the same ordered scalar expressions to LLVM;
    /// arbitrary cardinalities retain a strided inner loop with carry only outside.
    #[allow(
        clippy::too_many_arguments,
        reason = "one prepared contraction signature"
    )]
    pub(super) fn product<R: Element, O: OutputEntries<R>>(
        &self,
        left: impl Fn(usize) -> R,
        right: impl Fn(usize) -> R,
        outputs: usize,
        conjugate: bool,
        axes: &[Axis],
        output: &mut O,
    ) -> staged_compute::Result<()> {
        if self.block.length == 8 {
            self.products::<R, O, _, _, 8>(left, right, outputs, conjugate, axes, output)
        } else {
            self.products::<R, O, _, _, 0>(left, right, outputs, conjugate, axes, output)
        }
    }
    #[allow(
        clippy::too_many_arguments,
        reason = "one prepared contraction signature"
    )]
    fn products<
        R: Element,
        O: OutputEntries<R>,
        A: Fn(usize) -> R,
        B: Fn(usize) -> R,
        const K: usize,
    >(
        &self,
        left: A,
        right: B,
        outputs: usize,
        conjugate: bool,
        axes: &[Axis],
        output: &mut O,
    ) -> staged_compute::Result<()> {
        let zero = R::parse_literal("0").map_err(failure)?;
        let mut free = Cursor::new(&self.free);
        let mut terms = Cursor::new(&self.terms);
        for ordinal in 0..outputs {
            let base = (free.left, free.right);
            let sum = if R::VALIDATE_REAL_BATCH {
                let sum = self
                    .dot::<R, _, _, K, false>(&left, &right, base, conjugate, zero, &mut terms)
                    .map_err(failure)?;
                if sum.storage_is_finite() {
                    sum
                } else {
                    self.dot::<R, _, _, K, true>(&left, &right, base, conjugate, zero, &mut terms)
                        .map_err(|error| {
                            failure(super::diagnostic::at_local_entry::<R>(
                                error,
                                "contraction",
                                ordinal,
                                axes,
                            ))
                        })?
                }
            } else {
                self.dot::<R, _, _, K, true>(&left, &right, base, conjugate, zero, &mut terms)
                    .map_err(|error| {
                        failure(super::diagnostic::at_local_entry::<R>(
                            error,
                            "contraction",
                            ordinal,
                            axes,
                        ))
                    })?
            };
            output.push_checked(sum)?;
            free.advance();
        }
        Ok(())
    }
    /// Successful raw real dots imply finite products and prefixes. A failed dot
    /// replays the unchanged checked fold; complex/integer dots stay checked.
    #[allow(clippy::too_many_arguments, reason = "typed inner-loop parameters")]
    fn dot<
        R: Element,
        A: Fn(usize) -> R,
        B: Fn(usize) -> R,
        const K: usize,
        const CHECKED: bool,
    >(
        &self,
        left: &A,
        right: &B,
        base: (usize, usize),
        conjugate: bool,
        zero: R,
        terms: &mut Cursor<'_>,
    ) -> crate::Result<R> {
        let length = if K == 0 { self.block.length } else { K };
        let mut sum = zero;
        for _ in 0..self.blocks {
            for term in 0..length {
                let a = left(base.0 + terms.left + term * self.block.left);
                let b = right(base.1 + terms.right + term * self.block.right);
                if CHECKED {
                    let a = if conjugate { a.conjugation()? } else { a };
                    sum = sum.checked_addition(a.multiplication(b)?)?;
                } else {
                    sum = sum.native_addition(
                        a.real_binary_candidate::<{ BinaryArithmetic::Multiplication as u8 }>(b),
                    );
                }
            }
            terms.advance();
        }
        Ok(sum)
    }
    /// Unit-stride blocks use one checked slice per block. The fold remains
    /// strictly ordered, while the compiler can unroll common fixed block lengths.
    pub(super) fn dense_summation<R: Element, O: OutputEntries<R>>(
        &self,
        source: &[R],
        outputs: usize,
        axes: &[Axis],
        output: &mut O,
    ) -> staged_compute::Result<()> {
        if !R::SUM_CHECK_AT_END || self.block.left != 1 || self.terms.len() > 1 {
            return self.summation::<R, O>(|index| source[index], outputs, axes, output);
        }
        if self.block.length == 8 {
            self.dense_sums::<R, O, 8>(source, outputs, axes, output)
        } else {
            self.dense_sums::<R, O, 0>(source, outputs, axes, output)
        }
    }
    fn dense_sums<R: Element, O: OutputEntries<R>, const K: usize>(
        &self,
        source: &[R],
        outputs: usize,
        axes: &[Axis],
        output: &mut O,
    ) -> staged_compute::Result<()> {
        let zero = R::parse_literal("0").map_err(failure)?;
        let mut free = Cursor::new(&self.free);
        let stride = self.terms.first().map_or(0, |step| step.left);
        let length = if K == 0 { self.block.length } else { K };
        for _ in 0..outputs {
            let mut sum =
                unit_stride_summation::<R, K>(source, free.left, self.blocks, stride, length, zero);
            if !sum.storage_is_finite() {
                sum = zero;
                for block in 0..self.blocks {
                    let start = free.left + block * stride;
                    for (term, &value) in source[start..start + length].iter().enumerate() {
                        sum = sum.checked_addition(value).map_err(|error| {
                            failure(super::diagnostic::at_local_entry::<R>(
                                error,
                                "summation partial sum",
                                start + term,
                                axes,
                            ))
                        })?;
                    }
                }
            }
            output.push_checked(sum)?;
            free.advance();
        }
        Ok(())
    }
    /// Ordered reductions use the same coalesced addressing and replay exceptional
    /// field scales in output order, retaining the original source coordinate.
    pub(super) fn summation<R: Element, O: OutputEntries<R>>(
        &self,
        source: impl Fn(usize) -> R,
        outputs: usize,
        input_axes: &[Axis],
        output: &mut O,
    ) -> staged_compute::Result<()> {
        macro_rules! run {
            ($k:expr) => {
                if self.terms.len() <= 1 {
                    self.sums::<R, O, _, $k, true>(source, outputs, input_axes, output)
                } else {
                    self.sums::<R, O, _, $k, false>(source, outputs, input_axes, output)
                }
            };
        }
        if self.block.length == 8 {
            run!(8)
        } else {
            run!(0)
        }
    }
    fn sums<
        R: Element,
        O: OutputEntries<R>,
        S: Fn(usize) -> R,
        const K: usize,
        const LINEAR: bool,
    >(
        &self,
        source: S,
        outputs: usize,
        axes: &[Axis],
        output: &mut O,
    ) -> staged_compute::Result<()> {
        let zero = R::parse_literal("0").map_err(failure)?;
        let mut free = Cursor::new(&self.free);
        let mut terms = Cursor::new(if LINEAR { &[] } else { &self.terms });
        let outer_stride = self.terms.first().map_or(0, |step| step.left);
        let length = if K == 0 { self.block.length } else { K };
        for _ in 0..outputs {
            let mut sum = zero;
            for block in 0..self.blocks {
                for term in 0..length {
                    let index = free.left
                        + if LINEAR {
                            block * outer_stride
                        } else {
                            terms.left
                        }
                        + term * self.block.left;
                    let value = source(index);
                    sum = if R::SUM_CHECK_AT_END {
                        sum.native_addition(value)
                    } else {
                        sum.checked_addition(value).map_err(|error| {
                            failure(super::diagnostic::at_local_entry::<R>(
                                error,
                                "summation partial sum",
                                index,
                                axes,
                            ))
                        })?
                    };
                }
                if !LINEAR {
                    terms.advance();
                }
            }
            if R::SUM_CHECK_AT_END && !sum.storage_is_finite() {
                sum = zero;
                for block in 0..self.blocks {
                    for term in 0..length {
                        let index = free.left
                            + if LINEAR {
                                block * outer_stride
                            } else {
                                terms.left
                            }
                            + term * self.block.left;
                        sum = sum.checked_addition(source(index)).map_err(|error| {
                            failure(super::diagnostic::at_local_entry::<R>(
                                error,
                                "summation partial sum",
                                index,
                                axes,
                            ))
                        })?;
                    }
                    if !LINEAR {
                        terms.advance();
                    }
                }
            }
            output.push_checked(sum)?;
            free.advance();
        }
        Ok(())
    }
    /// Broadcasting copies exact entries; it performs no numerical operation.
    pub(super) fn broadcasting<R: Copy, O: OutputEntries<R>>(
        &self,
        source: impl Fn(usize) -> R,
        length: usize,
        output: &mut O,
    ) -> staged_compute::Result<()> {
        let mut free = Cursor::new(&self.free);
        for _ in 0..length {
            output.push_checked(source(free.left))?;
            free.advance();
        }
        Ok(())
    }
}
/// Carry coordinates are bounded by argument count, not by numeric cardinality.
struct Cursor<'a> {
    steps: &'a [Step],
    coordinates: Vec<usize>,
    left: usize,
    right: usize,
}
impl<'a> Cursor<'a> {
    fn new(steps: &'a [Step]) -> Self {
        Self {
            steps,
            coordinates: vec![0; steps.len()],
            left: 0,
            right: 0,
        }
    }
    /// The last advance wraps exactly to zero for reuse on the next free index.
    #[inline]
    fn advance(&mut self) {
        for (step, coordinate) in self.steps.iter().zip(&mut self.coordinates).rev() {
            if *coordinate + 1 < step.length {
                *coordinate += 1;
                self.left += step.left;
                self.right += step.right;
                return;
            }
            *coordinate = 0;
            self.left -= (step.length - 1) * step.left;
            self.right -= (step.length - 1) * step.right;
        }
    }
}

/// Keep the accumulator in a small isolated loop rather than spilling it across
/// the general output/error machinery. No regrouping or vector reduction occurs.
#[inline(never)]
fn unit_stride_summation<R: Element, const K: usize>(
    source: &[R],
    base: usize,
    blocks: usize,
    stride: usize,
    length: usize,
    mut sum: R,
) -> R {
    let length = if K == 0 { length } else { K };
    for block in 0..blocks {
        let start = base + block * stride;
        for &value in &source[start..start + length] {
            sum = sum.native_addition(value);
        }
    }
    sum
}
