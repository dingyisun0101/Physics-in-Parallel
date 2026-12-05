//! Logical addressing shared by kernels; all descriptor words are prevalidated.
use cubecl::prelude::*;
/// Resolves a logical ordinal into its owner's physical element coordinate.
#[cube]
pub(crate) fn position(mapping: &[u32], ordinal: usize) -> usize {
    let mut address = mapping[0] as usize + ordinal;
    if mapping.len() != 1 {
        let mut remaining = ordinal;
        address = mapping[0] as usize;
        let mut axis = mapping[1] as usize;
        while axis > 0 {
            axis -= 1;
            let slot = 2 + axis * 3;
            let coordinate = remaining % mapping[slot] as usize;
            remaining /= mapping[slot] as usize;
            let displacement = coordinate * mapping[slot + 1] as usize;
            if mapping[slot + 2] == 0 {
                address += displacement;
            } else {
                address -= displacement;
            }
        }
    }
    address
}

/// Resolves free and folded coordinates separately, so their Cartesian product
/// never needs to fit a device index. Every stride was checked on the host.
#[cube]
pub(super) fn argument(
    mapping: &[u32],
    ordinal: usize,
    term: usize,
    #[comptime] free: usize,
) -> usize {
    let mut remaining = term;
    let mut address = mapping[0] as usize;
    let mut axis = mapping[1] as usize;
    while axis > 0 {
        axis -= 1;
        if axis + 1 == comptime!(free) {
            remaining = ordinal;
        }
        let slot = 2 + axis * 3;
        let coordinate = remaining % mapping[slot] as usize;
        remaining /= mapping[slot] as usize;
        let displacement = coordinate * mapping[slot + 1] as usize;
        if mapping[slot + 2] == 0 {
            address += displacement;
        } else {
            address -= displacement;
        }
    }
    address
}
