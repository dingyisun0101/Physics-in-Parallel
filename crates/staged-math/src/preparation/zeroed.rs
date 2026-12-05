//! Fallible zero-filled native allocation for the closed zero-valid registry.
//! Callers reserve the complete payload through compute before allocating it.
use crate::scalar::{ComplexValue, Representation};
use staged_compute::Phase;
use std::{
    alloc::{Layout, alloc_zeroed},
    any::TypeId,
};

/// Only primitive integers, IEEE components, Boolean false and the two-component
/// complex aggregates below have an established all-zero validity proof.
fn registered<R: Representation>() -> bool {
    macro_rules! kinds {($($r:ty),*)=>{false $(|| TypeId::of::<R>()==TypeId::of::<$r>())*};}
    kinds!(
        i8,
        i16,
        i32,
        i64,
        i128,
        isize,
        u8,
        u16,
        u32,
        u64,
        u128,
        usize,
        f32,
        f64,
        bool,
        ComplexValue<f32>,
        ComplexValue<f64>
    )
}
/// Returns initialized canonical +0/false entries or an allocation error.
/// Future representations are refused until their zero-bit validity is reviewed.
/// The resulting ordinary Vec retains exact native layout, ownership and drop.
pub(super) fn values<R: Representation>(length: usize) -> staged_compute::Result<Vec<R>> {
    if !registered::<R>() {
        return Err(staged_compute::Error::new(
            Phase::Backend,
            "native zero allocation requires a registered zero-valid representation",
        ));
    }
    if length == 0 {
        return Ok(Vec::new());
    }
    let layout = Layout::array::<R>(length)
        .map_err(|error| staged_compute::Error::caused_by(Phase::Resource, error))?;
    // SAFETY: registered() admits only non-ZST primitive/complex types for which
    // every all-zero byte pattern is a valid initialized value. Layout::array
    // checks size, alignment and the isize allocation bound. alloc_zeroed uses
    // Rust's global allocator, exactly the allocator used by the returned Vec.
    let pointer = unsafe { alloc_zeroed(layout) };
    if pointer.is_null() {
        return Err(staged_compute::Error::new(
            Phase::Resource,
            "zero-filled native payload allocation failed",
        ));
    }
    // SAFETY: the non-null unique allocation contains exactly `length` initialized
    // R entries, has matching size/alignment, and is transferred once. No reference
    // or competing owner exists; Vec deallocates with the same global layout.
    Ok(unsafe { Vec::from_raw_parts(pointer.cast::<R>(), length, length) })
}
