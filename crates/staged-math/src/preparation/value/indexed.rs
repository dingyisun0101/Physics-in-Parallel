//! Independent indexed observations can encode directly; a full native slice is
//! materialized only when its consumer explicitly requests native_values.
use crate::{Error, ErrorKind, Result, scalar::Representation};
use std::sync::OnceLock;

/// Owned logical-order entries, with an optional independent dense observation cache.
pub(super) struct IndexedSnapshot<R: Representation> {
    pub(super) entries: Vec<(usize, R)>,
    pub(super) length: usize,
    dense: OnceLock<Result<Vec<R>>>,
}
impl<R: Representation> IndexedSnapshot<R> {
    #[cfg(feature = "cpu")]
    pub(super) fn new(entries: Vec<(usize, R)>, length: usize) -> Self {
        Self {
            entries,
            length,
            dense: OnceLock::new(),
        }
    }
    /// Expands only at an explicit host slice access, preserving exact native bits.
    fn expand_entries(entries: &[(usize, R)], length: usize) -> Result<Vec<R>> {
        let mut values = Vec::new();
        values.try_reserve_exact(length).map_err(|error| {
            Error::new(
                ErrorKind::Execution,
                format!("native observation allocation failed: {error}"),
            )
        })?;
        values.resize(length, R::storage_default());
        for (index, value) in entries {
            values[*index] = *value;
        }
        Ok(values)
    }
    pub(super) fn values(&self) -> Result<&[R]> {
        self.dense
            .get_or_init(|| Self::expand_entries(&self.entries, self.length))
            .as_ref()
            .map(Vec::as_slice)
            .map_err(Clone::clone)
    }
    pub(super) fn into_values(self) -> Result<Vec<R>> {
        match self.dense.into_inner() {
            Some(values) => values,
            None => Self::expand_entries(&self.entries, self.length),
        }
    }
}
