#[cfg(feature = "tensor")]
mod packed;
#[cfg(feature = "tensor")]
pub(crate) use packed::PackedLayout;

/// Physical tensor storage selected before initialization, independently of numerical precision.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Storage {
    /// Stores every logical entry in a regular native allocation.
    #[default]
    Dense,
    /// Stores deviations from the canonical positive-zero/false background.
    #[cfg(feature = "sparse")]
    Sparse,
    /// Stores the diagonal; all other entries are canonical positive zero or false.
    #[cfg(feature = "tensor")]
    Diagonal,
    /// Stores entries on and above the diagonal, in row-then-column order.
    #[cfg(feature = "tensor")]
    UpperTriangular,
    /// Stores entries strictly above the diagonal; the diagonal is implicit zero.
    #[cfg(feature = "tensor")]
    StrictUpperTriangular,
    /// Stores entries on and below the diagonal, in row-then-column order.
    #[cfg(feature = "tensor")]
    LowerTriangular,
    /// Stores entries strictly below the diagonal; the diagonal is implicit zero.
    #[cfg(feature = "tensor")]
    StrictLowerTriangular,
    /// Stores the upper triangle and reflects equal values without conjugation.
    #[cfg(feature = "tensor")]
    Symmetric,
    /// Stores the strict upper triangle; reflection is its checked additive inverse.
    #[cfg(feature = "tensor")]
    Antisymmetric,
}
impl Storage {
    /// Stable storage name used by binding reports.
    pub fn name(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            #[cfg(feature = "sparse")]
            Self::Sparse => "sparse",
            #[cfg(feature = "tensor")]
            Self::Diagonal => "diagonal",
            #[cfg(feature = "tensor")]
            Self::UpperTriangular => "upper triangular",
            #[cfg(feature = "tensor")]
            Self::StrictUpperTriangular => "strict upper triangular",
            #[cfg(feature = "tensor")]
            Self::LowerTriangular => "lower triangular",
            #[cfg(feature = "tensor")]
            Self::StrictLowerTriangular => "strict lower triangular",
            #[cfg(feature = "tensor")]
            Self::Symmetric => "symmetric",
            #[cfg(feature = "tensor")]
            Self::Antisymmetric => "antisymmetric",
        }
    }
    /// Distinguishes compact matrix formats before selecting a typed kernel.
    #[cfg(feature = "tensor")]
    pub(crate) fn is_packed(self) -> bool {
        match self {
            Self::Dense => false,
            #[cfg(feature = "sparse")]
            Self::Sparse => false,
            Self::Diagonal
            | Self::UpperTriangular
            | Self::StrictUpperTriangular
            | Self::LowerTriangular
            | Self::StrictLowerTriangular
            | Self::Symmetric
            | Self::Antisymmetric => true,
        }
    }
    /// Reflected formats share physical entries across a transposed pair of indices.
    #[cfg(feature = "tensor")]
    pub(crate) fn is_reflected(self) -> bool {
        matches!(self, Self::Symmetric | Self::Antisymmetric)
    }
}
/// Independent result storage policy; dtype equality never forces storage equality.
#[derive(Clone, Copy, Debug)]
pub(crate) enum StorageRule {
    /// Intrinsic format selected by this result role or an explicit conversion.
    Fixed(Storage),
    /// Preserve one receiver format independently of operand dtype equality.
    Input(usize),
    /// Preserve general tensor storage; matrix-specific support does not describe new free arguments.
    #[cfg(feature = "tensor")]
    InputWithoutMatrixStructure(usize),
}
impl StorageRule {
    /// Resolves one operation after all source formats are fixed.
    pub(crate) fn resolve(self, inputs: &[Storage], output_order: usize) -> crate::Result<Storage> {
        let storage = match self {
            Self::Fixed(storage) => Ok(storage),
            #[cfg(feature = "tensor")]
            Self::InputWithoutMatrixStructure(index) => {
                inputs.get(index).copied().ok_or_else(|| {
                    crate::Error::new(
                        crate::ErrorKind::Indices,
                        "storage relationship names a missing operand",
                    )
                })
            }
            Self::Input(index) => inputs.get(index).copied().ok_or_else(|| {
                crate::Error::new(
                    crate::ErrorKind::Indices,
                    "storage relationship names a missing operand",
                )
            }),
        }?;
        #[cfg(feature = "tensor")]
        if storage.is_packed()
            && (matches!(self, Self::Input(_)) && output_order != 2
                || matches!(self, Self::InputWithoutMatrixStructure(_)))
        {
            // A new scalar/vector/higher-order result has no matrix-specific support.
            // The source alias keeps its original owner's format and representation.
            return Ok(Storage::Dense);
        }
        #[cfg(not(feature = "tensor"))]
        let _ = output_order;
        Ok(storage)
    }
}
