/// Injective arithmetic progression of private storage positions. Direction is
/// explicit so addressing never casts a potentially large unsigned address to isize.
#[derive(Clone, Debug)]
pub(crate) struct Positions {
    pub(crate) first: usize,
    pub(crate) step: usize,
    pub(crate) reversed: bool,
    pub(crate) length: usize,
}
impl Positions {
    /// Complete ordered positions, including a canonical empty mapping.
    pub(crate) fn full(length: usize) -> Self {
        Self {
            first: 0,
            step: 1,
            reversed: false,
            length,
        }
    }
    /// Validated endpoints establish representable intermediate positions by monotonicity.
    #[cfg(feature = "tensor")]
    pub(crate) fn between(first: usize, last: usize, length: usize) -> Self {
        if length <= 1 {
            return Self {
                first,
                step: 1,
                reversed: false,
                length,
            };
        }
        Self {
            first,
            step: first.abs_diff(last) / (length - 1),
            reversed: last < first,
            length,
        }
    }
    /// Resolves one previously validated logical ordinal into its original position.
    pub(crate) fn at(&self, ordinal: usize) -> usize {
        let distance = ordinal * self.step;
        if self.reversed {
            self.first - distance
        } else {
            self.first + distance
        }
    }
    /// Composes injective selections without traversing numerical values.
    #[cfg(feature = "tensor")]
    pub(crate) fn selected(&self, selection: &Self) -> Self {
        if selection.length == 0 {
            return Self::full(0);
        }
        Self::between(
            self.at(selection.first),
            self.at(selection.at(selection.length - 1)),
            selection.length,
        )
    }
    /// Exact set membership, independently of the declared traversal direction.
    pub(crate) fn contains_position(&self, position: usize) -> bool {
        if self.length == 0 {
            return false;
        }
        let end = self.at(self.length - 1);
        let low = self.first.min(end);
        let high = self.first.max(end);
        low <= position && position <= high && (position - low).is_multiple_of(self.step)
    }
    /// Exact containment of two regular position sets; endpoints alone are insufficient.
    pub(crate) fn contains(&self, other: &Self) -> bool {
        other.length == 0
            || (self.contains_position(other.first)
                && self.contains_position(other.at(other.length - 1))
                && (other.length <= 1 || other.step.is_multiple_of(self.step)))
    }
    /// Bounded Chinese remainder intersection avoids enumerating large selections.
    pub(crate) fn overlaps(&self, other: &Self) -> bool {
        if self.length == 0 || other.length == 0 {
            return false;
        }
        if self.length == 1 {
            return other.contains_position(self.first);
        }
        if other.length == 1 {
            return self.contains_position(other.first);
        }
        let last = self.at(self.length - 1);
        let other_last = other.at(other.length - 1);
        let left = self.first.min(last);
        let right = other.first.min(other_last);
        let lower = left.max(right) as u128;
        let upper = self.first.max(last).min(other.first.max(other_last)) as u128;
        if lower > upper {
            return false;
        }
        let divisor = gcd(self.step, other.step);
        let difference = right as i128 - left as i128;
        if difference.rem_euclid(divisor as i128) != 0 {
            return false;
        }
        let modulus = other.step / divisor;
        let multiplier = if modulus == 1 {
            0
        } else {
            let inverse = inverse_modulo((self.step / divisor) % modulus, modulus);
            ((difference / divisor as i128).rem_euclid(modulus as i128) as u128 * inverse as u128)
                % modulus as u128
        };
        let period = (self.step / divisor) as u128 * other.step as u128;
        let mut first = (left as u128 + self.step as u128 * multiplier) % period;
        if first < lower {
            first += (lower - first).div_ceil(period) * period;
        }
        first <= upper
    }
}
/// Euclidean greatest common divisor on positive position increments.
fn gcd(mut left: usize, mut right: usize) -> usize {
    while right != 0 {
        (left, right) = (right, left % right);
    }
    left
}
/// Extended Euclid uses i128 only for bounded address metadata, never numerical payloads.
fn inverse_modulo(value: usize, modulus: usize) -> usize {
    let (mut previous, mut current) = (modulus as i128, value as i128);
    let (mut previous_coefficient, mut coefficient) = (0_i128, 1_i128);
    while current != 0 {
        let quotient = previous / current;
        (previous, current) = (current, previous - quotient * current);
        (previous_coefficient, coefficient) =
            (coefficient, previous_coefficient - quotient * coefficient);
    }
    previous_coefficient.rem_euclid(modulus as i128) as usize
}

#[cfg(all(test, feature = "tensor"))]
mod tests {
    use super::Positions;
    #[test]
    fn progression_proofs_match_independent_explicit_sets() {
        let mut progressions = vec![Positions::full(0)];
        for first in 0_usize..12 {
            for last in 0_usize..12 {
                for length in 1..=6 {
                    if (length == 1 && first == last)
                        || (length > 1 && first != last && first.abs_diff(last) % (length - 1) == 0)
                    {
                        progressions.push(Positions::between(first, last, length));
                    }
                }
            }
        }
        for left in &progressions {
            let left_values = (0..left.length)
                .map(|index| left.at(index))
                .collect::<Vec<_>>();
            for right in &progressions {
                let right_values = (0..right.length)
                    .map(|index| right.at(index))
                    .collect::<Vec<_>>();
                assert_eq!(
                    left.overlaps(right),
                    left_values.iter().any(|value| right_values.contains(value)),
                    "{left:?} {right:?}"
                );
                assert_eq!(
                    left.contains(right),
                    right_values.iter().all(|value| left_values.contains(value)),
                    "{left:?} {right:?}"
                );
            }
        }
    }
    #[test]
    fn progression_proofs_handle_full_address_endpoints() {
        let maximum = usize::MAX;
        let sparse = Positions::between(0, maximum - 1, 2);
        let reverse = Positions::between(maximum - 1, 0, 2);
        let other = Positions::between(1, maximum, 2);
        assert!(sparse.overlaps(&reverse));
        assert!(sparse.contains(&reverse));
        assert!(!sparse.overlaps(&other));
        assert!(Positions::full(maximum).contains(&sparse));
        assert!(!Positions::full(maximum).contains(&other));
    }
}
