//! One owner for exact bounded indexed Integer generation and rejection-coordinate limits.
use crate::{Error, ErrorKind, Result};

/// Lemire multiply/reject for 64-bit bounds preserves IndexedRng::uniform_index's existing sequence.
/// Wider bounds use two successive words and reject the short residue prefix before remainder.
/// Both reductions are unbiased given uniform input words. Pseudorandom-word quality is a separate contract.
/// Reference: D. Lemire, Fast Random Integer Generation in an Interval, ACM TOMS 45(1), 2019,
/// doi:10.1145/3230636. The wider remainder rule uses a multiple-of-bound accepted range.
pub(super) fn below(
    upper: u128,
    first_draw: u64,
    mut word: impl FnMut(u64) -> u64,
) -> Result<u128> {
    if upper == 0 {
        return Err(Error::new(
            ErrorKind::Domain,
            "an Integer sampling interval must be nonempty",
        ));
    }
    let mut draw = first_draw;
    if let Ok(upper) = u64::try_from(upper) {
        let threshold = upper.wrapping_neg() % upper;
        loop {
            let product = u128::from(word(draw)) * u128::from(upper);
            if (product as u64) >= threshold {
                return Ok(product >> u64::BITS);
            }
            draw = draw.checked_add(1).ok_or_else(exhausted)?;
        }
    }
    let threshold = upper.wrapping_neg() % upper;
    loop {
        let second = draw.checked_add(1).ok_or_else(exhausted)?;
        let value = (u128::from(word(draw)) << u64::BITS) | u128::from(word(second));
        if value >= threshold {
            return Ok(value % upper);
        }
        draw = second.checked_add(1).ok_or_else(exhausted)?;
    }
}
fn exhausted() -> Error {
    Error::new(
        ErrorKind::Overflow,
        "indexed Integer sampling exhausted its draw-coordinate capacity",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wide_rejection_removes_the_short_residue_prefix_and_never_wraps_draw_coordinates() {
        let upper = (1_u128 << (u128::BITS - 1)) + 1;
        let mut visited = Vec::new();
        let order = below(upper, 0, |draw| {
            visited.push(draw);
            if draw < 2 { 0 } else { u64::MAX }
        })
        .unwrap();
        assert_eq!(order, (1_u128 << (u128::BITS - 1)) - 2);
        assert_eq!(visited, [0, 1, 2, 3]);
        assert_eq!(
            below(upper, u64::MAX - 1, |_| 0).err().unwrap().kind(),
            ErrorKind::Overflow
        );
        assert_eq!(
            below(upper, u64::MAX, |_| u64::MAX).err().unwrap().kind(),
            ErrorKind::Overflow
        );
        assert_eq!(below(0, 0, |_| 0).err().unwrap().kind(), ErrorKind::Domain);
    }
}
