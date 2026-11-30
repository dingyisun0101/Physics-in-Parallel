use std::ops::Range;

/// Sorted nonoverlapping valid intervals; no per-element tracking is performed.
#[derive(Default)]
pub(super) struct Ranges(Vec<Range<usize>>);

impl Ranges {
    pub(super) fn full(bytes: usize) -> Self {
        let mut ranges = Self::default();
        ranges.add(0..bytes);
        ranges
    }
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub(super) fn covers(&self, range: Range<usize>) -> bool {
        self.missing(range).is_empty()
    }
    pub(super) fn missing(&self, range: Range<usize>) -> Vec<Range<usize>> {
        let mut cursor = range.start;
        let mut missing = Vec::new();
        for valid in &self.0 {
            if valid.end <= cursor {
                continue;
            }
            if valid.start >= range.end {
                break;
            }
            if cursor < valid.start {
                missing.push(cursor..valid.start.min(range.end));
            }
            cursor = cursor.max(valid.end).min(range.end);
        }
        if cursor < range.end {
            missing.push(cursor..range.end);
        }
        missing
    }
    pub(super) fn intersection(&self, range: Range<usize>) -> Vec<Range<usize>> {
        self.0
            .iter()
            .filter_map(|valid| {
                let overlap = valid.start.max(range.start)..valid.end.min(range.end);
                (overlap.start < overlap.end).then_some(overlap)
            })
            .collect()
    }
    pub(super) fn add(&mut self, mut range: Range<usize>) {
        if range.is_empty() {
            return;
        }
        self.0.retain(|valid| {
            if valid.end < range.start || valid.start > range.end {
                true
            } else {
                range.start = range.start.min(valid.start);
                range.end = range.end.max(valid.end);
                false
            }
        });
        self.0.push(range);
        self.0.sort_unstable_by_key(|range| range.start);
    }
    pub(super) fn remove(&mut self, range: Range<usize>) {
        self.0 = self
            .0
            .iter()
            .flat_map(|valid| {
                let mut remaining = Vec::new();
                if valid.end <= range.start || valid.start >= range.end {
                    remaining.push(valid.clone());
                } else {
                    if valid.start < range.start {
                        remaining.push(valid.start..range.start);
                    }
                    if valid.end > range.end {
                        remaining.push(range.end..valid.end);
                    }
                }
                remaining
            })
            .collect();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn intervals_match_independent_byte_validity_after_split_and_merge() {
        for size in 0..9 {
            for removed_start in 0..=size {
                for removed_end in removed_start..=size {
                    for restored_start in 0..=size {
                        for restored_end in restored_start..=size {
                            let mut ranges = Ranges::full(size);
                            ranges.remove(removed_start..removed_end);
                            ranges.add(restored_start..restored_end);
                            let expected = (0..size)
                                .map(|index| {
                                    !(removed_start..removed_end).contains(&index)
                                        || (restored_start..restored_end).contains(&index)
                                })
                                .collect::<Vec<_>>();
                            for (index, valid) in expected.iter().enumerate() {
                                assert_eq!(ranges.covers(index..index + 1), *valid);
                            }
                            let missing = ranges.missing(0..size);
                            for (index, valid) in expected.iter().enumerate() {
                                assert_eq!(
                                    missing.iter().any(|range| range.contains(&index)),
                                    !valid
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
