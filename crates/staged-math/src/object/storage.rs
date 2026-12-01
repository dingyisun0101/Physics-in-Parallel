/// Physical tensor storage selected before initialization, independently of numerical precision.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Storage {
    /// Stores every logical entry in a regular native allocation.
    #[default]
    Dense,
    /// Stores deviations from the canonical positive-zero/false background.
    #[cfg(feature = "sparse")]
    Sparse,
}
impl Storage {
    /// Stable storage name used by binding reports.
    pub fn name(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            #[cfg(feature = "sparse")]
            Self::Sparse => "sparse",
        }
    }
}
/// Independent result storage policy; dtype equality never forces storage equality.
#[derive(Clone, Copy, Debug)]
pub(crate) enum StorageRule {
    /// Intrinsic format selected by this result role or an explicit conversion.
    Fixed(Storage),
    /// Preserve one receiver format independently of operand dtype equality.
    Input(usize),
}
impl StorageRule {
    /// Resolves one operation after all source formats are fixed.
    pub(crate) fn resolve(self, inputs: &[Storage]) -> crate::Result<Storage> {
        match self {
            Self::Fixed(storage) => Ok(storage),
            Self::Input(index) => inputs.get(index).copied().ok_or_else(|| {
                crate::Error::new(
                    crate::ErrorKind::Indices,
                    "storage relationship names a missing operand",
                )
            }),
        }
    }
}
