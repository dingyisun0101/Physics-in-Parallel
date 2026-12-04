//! Summary dispatch occurs once per request; every Fenwick traversal remains monomorphized.
use super::{SamplingCoordinates, tree::FenwickTree};
use crate::{Error, ErrorKind, Result, algorithm::random::IndexedRng, scalar::IntegerBounds};
use num_traits::PrimInt;

pub(super) trait MassIndex: Send + Sync {
    fn total(&self) -> u128;
    fn representation(&self) -> &'static str;
    fn clone_index(&self) -> Box<dyn MassIndex>;
    fn select(
        &self,
        random: &IndexedRng,
        coordinates: SamplingCoordinates,
        excluded: Option<(usize, u128)>,
    ) -> Result<usize>;
    fn replace(&mut self, ordinal: usize, previous: u128, value: u128) -> Result<()>;
    fn transfer(&mut self, from: usize, to: usize, amount: u128) -> Result<()>;
}
impl<T: PrimInt + Send + Sync + 'static> MassIndex for FenwickTree<T> {
    fn total(&self) -> u128 {
        self.total().to_u128().expect("nonnegative Integer summary")
    }
    fn representation(&self) -> &'static str {
        std::any::type_name::<T>()
    }
    fn clone_index(&self) -> Box<dyn MassIndex> {
        Box::new(self.clone())
    }
    fn select(
        &self,
        random: &IndexedRng,
        coordinates: SamplingCoordinates,
        excluded: Option<(usize, u128)>,
    ) -> Result<usize> {
        let removed = excluded.map_or(0, |(_, weight)| weight);
        let total = MassIndex::total(self)
            .checked_sub(removed)
            .ok_or_else(super::tree::capacity)?;
        if total == 0 {
            return Err(Error::new(
                ErrorKind::Domain,
                "weighted sampling requires strictly positive remaining Integer mass",
            ));
        }
        let mut order: T = T::from(random.integer_below(
            coordinates.iteration,
            coordinates.stream,
            coordinates.item,
            coordinates.component,
            total,
        )?)
        .ok_or_else(super::tree::capacity)?;
        if let Some((ordinal, weight)) = excluded
            && order >= self.prefix(ordinal)
        {
            order = order
                .checked_add(&T::from(weight).ok_or_else(super::tree::capacity)?)
                .ok_or_else(super::tree::capacity)?;
        }
        self.select(order).ok_or_else(|| {
            Error::new(
                ErrorKind::Execution,
                "validated weighted order has no mathematical item",
            )
        })
    }
    fn replace(&mut self, ordinal: usize, previous: u128, value: u128) -> Result<()> {
        self.replace(
            ordinal,
            T::from(previous).ok_or_else(super::tree::capacity)?,
            T::from(value).ok_or_else(super::tree::capacity)?,
        )
    }
    fn transfer(&mut self, from: usize, to: usize, amount: u128) -> Result<()> {
        self.transfer(from, to, T::from(amount).ok_or_else(super::tree::capacity)?);
        Ok(())
    }
}
/// Fixed summary capacity is selected from a lifetime proof, not initial numerical values.
pub(super) fn build<C: PrimInt>(
    weights: &[C],
    bounds: IntegerBounds,
) -> Result<Box<dyn MassIndex>> {
    macro_rules! dispatch { ($($summary:ty),*) => {$({
        if bounds.representation_name() == std::any::type_name::<$summary>() {
            return Ok(Box::new(FenwickTree::<$summary>::new(weights.len(),|ordinal| {
                <$summary as num_traits::NumCast>::from(weights[ordinal]).ok_or_else(super::tree::capacity)
            })?));
        }
    })*}; }
    dispatch!(u8, u16, u32, u64, u128);
    Err(Error::new(
        ErrorKind::Representation,
        "sampling summaries require a nonnegative Integer lifetime bound",
    ))
}
pub(super) fn width(bounds: IntegerBounds) -> usize {
    match bounds.representation_name() {
        "u8" => std::mem::size_of::<u8>(),
        "u16" => std::mem::size_of::<u16>(),
        "u32" => std::mem::size_of::<u32>(),
        "u64" => std::mem::size_of::<u64>(),
        "u128" => std::mem::size_of::<u128>(),
        _ => unreachable!("nonnegative summary bounds"),
    }
}
