//! Native stored-entry inspection exposes mathematical indices, never allocation offsets.
use super::{Index, TensorObservation};
use crate::{Error, ErrorKind, Result, scalar::Representation};

/// One independently collected native entry and its indices in declared argument order.
#[derive(Clone, Debug)]
pub struct StoredEntry<R: Representation> {
    /// Mathematical coordinates, rather than flattened storage positions.
    indices: Vec<Index>,
    /// Exact native value, including signed-zero components.
    value: R,
}
impl<R: Representation> StoredEntry<R> {
    /// Borrows one mathematical index per axis, in the observation's declared order.
    pub fn indices(&self) -> &[Index] {
        &self.indices
    }
    /// Returns the exact observed value without a numerical conversion.
    pub fn native_value(&self) -> R {
        self.value
    }
}

impl TensorObservation {
    /// Counts dense entries, explicit sparse entries or selected compact canonical entries.
    /// This is not a count of mathematically nonzero values; signed zero may be stored.
    pub fn stored_entry_count(&self) -> usize {
        self.values.stored_entry_count()
    }

    /// Visits stored entries in logical order, using one reusable coordinate buffer.
    /// Dense and compact canonical zeros are included; implicit backgrounds are omitted. The native
    /// representation must match before the first callback. A callback error stops
    /// traversal; earlier callback side effects are not rolled back. No dense sparse
    /// cache, resident mutation or representation conversion is performed.
    pub fn for_each_stored_entry<R: Representation>(
        &self,
        mut visitor: impl FnMut(&[Index], R) -> Result<()>,
    ) -> Result<()> {
        let mut indices = Vec::with_capacity(self.axes().len());
        self.values
            .for_each_stored_entry::<R>(|mut ordinal, value| {
                indices.clear();
                for axis in self.axes().iter().rev() {
                    indices.push(axis.index_set().at_position(ordinal % axis.len())?);
                    ordinal /= axis.len();
                }
                indices.reverse();
                visitor(&indices, value)
            })
    }

    /// Collects independent stored-entry records; use the visitor to avoid this allocation.
    /// Sparse observations remain compressed and their dense cache is untouched.
    pub fn stored_entries<R: Representation>(&self) -> Result<Vec<StoredEntry<R>>> {
        self.values.check_representation::<R>()?;
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(self.stored_entry_count())
            .map_err(|error| {
                Error::new(
                    ErrorKind::Execution,
                    format!("entry collection allocation failed: {error}"),
                )
            })?;
        self.for_each_stored_entry::<R>(|indices, value| {
            entries.push(StoredEntry {
                indices: indices.to_vec(),
                value,
            });
            Ok(())
        })?;
        Ok(entries)
    }
}
