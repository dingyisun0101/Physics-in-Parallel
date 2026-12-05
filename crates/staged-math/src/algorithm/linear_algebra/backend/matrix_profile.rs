//! Immutable matrix facts qualify efficient kernels without changing source storage.
use super::Field;
use crate::preparation::runtime::ReadValues;
/// Structural bits describe mathematical zeros, including either signed zero.
pub(super) const LOWER: u8 = 1;
pub(super) const UPPER: u8 = 2;
pub(super) const NONZERO_DIAGONAL: u8 = 4;
/// Banded kernels must remove at least this fraction of dense coefficient visits.
const MINIMUM_WORK_REDUCTION: usize = 4;
/// Derived index metadata contains no copied numerical matrix or dtype choice.
#[derive(Clone, Copy)]
pub(super) struct MatrixProfile {
    /// Triangularity and a nonzero diagonal are independent mathematical claims.
    pub(super) flags: u8,
    /// Largest row-position minus column-position of an actual nonzero entry.
    pub(super) lower_bandwidth: usize,
    /// Largest column-position minus row-position of an actual nonzero entry.
    pub(super) upper_bandwidth: usize,
}
impl MatrixProfile {
    /// A conservative operation-count comparison selects only clearly narrow bands.
    pub(super) fn narrow(self, rows: usize) -> bool {
        self.lower_bandwidth
            .saturating_add(self.upper_bandwidth)
            .saturating_add(1)
            .checked_mul(MINIMUM_WORK_REDUCTION)
            .is_some_and(|work| work <= rows)
    }
}
/// Complete-owner readers may reuse facts; selected aliases calculate local facts
/// but cannot seed an owning matrix's cache. Writers invalidate publication.
pub(super) fn profile<R: Field>(source: &ReadValues<'_, R>, rows: usize) -> MatrixProfile {
    if let (Some(flags), Some((lower_bandwidth, upper_bandwidth))) =
        (source.matrix_structure_bits(), source.matrix_bandwidth())
    {
        return MatrixProfile {
            flags,
            lower_bandwidth,
            upper_bandwidth,
        };
    }
    let zero = R::from_real(R::dimension(0));
    let mut flags = LOWER | UPPER | NONZERO_DIAGONAL;
    let mut lower_bandwidth = 0;
    let mut upper_bandwidth = 0;
    let mut diagonal = 0;
    let mut visit = |row: usize, column: usize, value: R| {
        if value != zero {
            if row < column {
                flags &= !LOWER;
                upper_bandwidth = upper_bandwidth.max(column - row);
            } else if row > column {
                flags &= !UPPER;
                lower_bandwidth = lower_bandwidth.max(row - column);
            } else {
                diagonal += 1;
            }
        }
    };
    #[cfg(feature = "sparse")]
    if let Some(entries) = source.sparse_full() {
        for &(index, value) in entries {
            visit(index / rows, index % rows, value);
        }
        if diagonal != rows {
            flags &= !NONZERO_DIAGONAL;
        }
        source.remember_matrix_structure(flags, lower_bandwidth, upper_bandwidth);
        return MatrixProfile {
            flags,
            lower_bandwidth,
            upper_bandwidth,
        };
    }
    if let Some(values) = source.contiguous() {
        for (row, values) in values.chunks_exact(rows.max(1)).enumerate() {
            for (column, &value) in values.iter().enumerate() {
                visit(row, column, value);
            }
        }
    } else {
        for row in 0..rows {
            for column in 0..rows {
                visit(row, column, source.get(row * rows + column));
            }
        }
    }
    if diagonal != rows {
        flags &= !NONZERO_DIAGONAL;
    }
    source.remember_matrix_structure(flags, lower_bandwidth, upper_bandwidth);
    MatrixProfile {
        flags,
        lower_bandwidth,
        upper_bandwidth,
    }
}
