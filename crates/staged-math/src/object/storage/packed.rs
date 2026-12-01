//! One canonical support and address contract for independent compact matrix entries.
use super::Storage;
use crate::{Error, ErrorKind, Result, domain::Axis};

/// Fixed owner dimensions; aliases map logical positions into this original support.
#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) struct PackedLayout {
    storage: Storage,
    rows: usize,
    columns: usize,
    stored: usize,
}
impl PackedLayout {
    /// Validates the owner once; selected and permuted aliases retain this descriptor.
    pub(crate) fn new(storage: Storage, axes: &[Axis]) -> Result<Self> {
        crate::domain::validate_axes(axes)?;
        if !storage.is_packed() || axes.len() != 2 {
            return Err(Error::new(
                ErrorKind::Indices,
                "compact matrix storage requires a two-axis owner; explicitly convert to dense or sparse storage for a different result shape",
            ));
        }
        if (storage == Storage::Diagonal || storage.is_reflected())
            && axes[0].index_set() != axes[1].index_set()
        {
            return Err(Error::new(
                ErrorKind::Indices,
                "diagonal or reflected matrix row and column index sets must agree",
            ));
        }
        let mut layout = Self {
            storage,
            rows: axes[0].len(),
            columns: axes[1].len(),
            stored: 0,
        };
        layout.stored = if storage == Storage::Diagonal {
            layout.rows
        } else {
            layout.prefix(layout.rows)
        };
        Ok(layout)
    }
    /// Exact canonical cardinality, including stored zero entries.
    pub(crate) fn stored_len(self) -> usize {
        self.stored
    }
    /// One witness represents the entire constant background during lifetime validation.
    #[cfg(feature = "cpu")]
    pub(crate) fn first_background(self) -> Option<usize> {
        if self.stored == self.logical_len() {
            return None;
        }
        Some(match self.storage {
            Storage::Diagonal | Storage::LowerTriangular => 1,
            Storage::UpperTriangular => self.columns,
            Storage::StrictUpperTriangular | Storage::StrictLowerTriangular => 0,
            Storage::Antisymmetric => 0,
            Storage::Symmetric => return None,
            _ => unreachable!("validated compact matrix support"),
        })
    }
    /// Full mathematical cardinality, already checked by axis validation.
    pub(crate) fn logical_len(self) -> usize {
        self.rows * self.columns
    }
    /// Counts canonical entries before a logical prefix without enumerating its zeros.
    pub(crate) fn prefix_len(self, position: usize) -> usize {
        if position == self.logical_len() {
            return self.stored;
        }
        let row = position / self.columns;
        let column = position % self.columns;
        if self.storage == Storage::Diagonal {
            return row + usize::from(column > row);
        }
        let (first, end) = self.row_support(row);
        self.prefix(row) + column.saturating_sub(first).min(end - first)
    }
    /// Returns the canonical address, or the implicit zero outside the support.
    #[inline]
    pub(crate) fn address(self, position: usize) -> Option<usize> {
        let row = position / self.columns;
        let column = position % self.columns;
        if self.storage == Storage::Diagonal {
            return (row == column).then_some(row);
        }
        let (first, end) = self.row_support(row);
        (first <= column && column < end).then(|| self.prefix(row) + column - first)
    }
    /// Visits canonical entries without scanning the implicit background.
    pub(crate) fn positions(self) -> impl Iterator<Item = usize> {
        let rows = if self.stored == 0 {
            0
        } else {
            match self.storage {
                Storage::UpperTriangular | Storage::Symmetric => self.rows.min(self.columns),
                Storage::StrictUpperTriangular | Storage::Antisymmetric => {
                    self.rows.min(self.columns.saturating_sub(1))
                }
                _ => self.rows,
            }
        };
        (0..rows).flat_map(move |row| {
            let (first, end) = self.row_support(row);
            (first..end).map(move |column| row * self.columns + column)
        })
    }
    /// Bounds for one row's stored columns, using ordinal positions, not numeric labels.
    fn row_support(self, row: usize) -> (usize, usize) {
        match self.storage {
            Storage::Diagonal => (row, row + 1),
            Storage::UpperTriangular | Storage::Symmetric => (row.min(self.columns), self.columns),
            Storage::StrictUpperTriangular | Storage::Antisymmetric => {
                ((row + 1).min(self.columns), self.columns)
            }
            Storage::LowerTriangular => (0, (row + 1).min(self.columns)),
            Storage::StrictLowerTriangular => (0, row.min(self.columns)),
            _ => unreachable!("validated compact matrix storage"),
        }
    }
    /// Closed row-prefix formulas avoid an O(rows) offset table or per-entry searching.
    fn prefix(self, row: usize) -> usize {
        let row = row as u128;
        let columns = self.columns as u128;
        let count = match self.storage {
            Storage::UpperTriangular | Storage::Symmetric => {
                let active = row.min(columns);
                active * columns - active * active.saturating_sub(1) / 2
            }
            Storage::StrictUpperTriangular | Storage::Antisymmetric => {
                let active = row.min(columns.saturating_sub(1));
                active * columns.saturating_sub(1) - active * active.saturating_sub(1) / 2
            }
            Storage::LowerTriangular => {
                let active = row.min(columns);
                active * (active + 1) / 2 + (row - active) * columns
            }
            Storage::StrictLowerTriangular => {
                let active = row.min(columns);
                active * active.saturating_sub(1) / 2 + (row - active) * columns
            }
            _ => unreachable!("triangular prefix"),
        };
        // The support is a subset of the previously checked logical cardinality.
        count as usize
    }
    /// Original logical position of a transposed pair, independent of label magnitudes.
    pub(crate) fn transpose_position(self, position: usize) -> usize {
        (position % self.columns) * self.columns + position / self.columns
    }
    /// Lower reflected entries share the upper canonical address; diagonals remain distinct.
    pub(crate) fn reflected_position(self, position: usize) -> Option<usize> {
        (self.storage.is_reflected() && position / self.columns > position % self.columns)
            .then(|| self.transpose_position(position))
    }
    /// Distinguishes reflection from constant background during bound checks and reads.
    pub(crate) fn storage(self) -> Storage {
        self.storage
    }
}
