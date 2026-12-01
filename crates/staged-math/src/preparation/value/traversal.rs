//! Representation-checked observation traversal never creates a dense sparse cache.
use super::NativeSnapshot;
use crate::{Error, ErrorKind, Result, scalar::Representation};

impl NativeSnapshot {
    /// Rejects a mismatched native request before allocating collected output records.
    pub(crate) fn check_representation<R: Representation>(&self) -> Result<()> {
        #[cfg(feature = "sparse")]
        if self.sparse_entries::<R>()?.is_some() {
            return Ok(());
        }
        self.native_values::<R>().map(|_| ())
    }

    /// Counts actual stored values, including dense zeros and explicit sparse signed zeros.
    pub(crate) fn stored_entry_count(&self) -> usize {
        self.stored_entries
    }

    /// Dispatches the native observation once, before the visitor's first side effect.
    /// Sparse entries are already sorted in this observation's logical order.
    pub(crate) fn for_each_stored_entry<R: Representation>(
        &self,
        mut visitor: impl FnMut(usize, R) -> Result<()>,
    ) -> Result<()> {
        #[cfg(feature = "sparse")]
        if let Some((entries, _)) = self.sparse_entries::<R>()? {
            for &(ordinal, value) in entries {
                visitor(ordinal, value)?;
            }
            return Ok(());
        }
        for (ordinal, &value) in self.native_values::<R>()?.iter().enumerate() {
            visitor(ordinal, value)?;
        }
        Ok(())
    }

    /// Reads one logical value without expanding sparse observations or changing their caches.
    pub(crate) fn native_value_at<R: Representation>(&self, ordinal: usize) -> Result<R> {
        #[cfg(feature = "sparse")]
        if let Some((entries, length)) = self.sparse_entries::<R>()? {
            if ordinal >= length {
                return Err(Error::new(
                    ErrorKind::Indices,
                    "observation index is out of bounds",
                ));
            }
            return Ok(entries
                .binary_search_by_key(&ordinal, |entry| entry.0)
                .map_or_else(|_| R::storage_default(), |position| entries[position].1));
        }
        self.native_values::<R>()?
            .get(ordinal)
            .copied()
            .ok_or_else(|| Error::new(ErrorKind::Indices, "observation index is out of bounds"))
    }
}
