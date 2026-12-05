//! Native canonical values and immutable support remain independent of output construction.
use crate::{
    object::{PackedLayout, Storage},
    scalar::Representation,
};

/// Typed contiguous canonical entries and the immutable original-owner support.
pub(in crate::preparation) struct PackedData<R> {
    /// Contiguous canonical entries, including exact signed zeros.
    pub(super) values: Vec<R>,
    /// Immutable mapping between logical positions and canonical addresses.
    pub(super) support: PackedLayout,
    /// A constructor-only proof that every canonical entry is positive zero or
    /// false. Any successful write invalidates it conservatively before commit.
    #[cfg(feature = "cpu")]
    pub(super) all_default: bool,
    #[cfg(feature = "cpu")]
    pub(super) facts: crate::preparation::native_data::NumericalFacts,
}
impl<R: Representation> PackedData<R> {
    /// Read-guard access to owner-local facts; writes invalidate them at commit.
    #[cfg(all(feature = "cpu", feature = "algorithms"))]
    pub(in crate::preparation) fn numerical_facts(
        &self,
    ) -> &crate::preparation::native_data::NumericalFacts {
        &self.facts
    }

    /// Other preparation modules may inspect the fixed support but cannot replace it.
    #[cfg(feature = "cpu")]
    pub(in crate::preparation) fn support(&self) -> PackedLayout {
        self.support
    }
    /// A read lease exposes canonical values without granting owner mutation.
    #[cfg(feature = "cpu")]
    pub(in crate::preparation) fn canonical_values(&self) -> &[R] {
        &self.values
    }
    /// Reads the original owner's logical ordinal without materializing background zeros.
    pub(in crate::preparation) fn get(&self, position: usize) -> R {
        if let Some(reflected) = self.support.reflected_position(position) {
            let value = self.values[self
                .support
                .address(reflected)
                .expect("reflected canonical support")];
            return if self.support.storage() == Storage::Antisymmetric {
                value
                    .storage_inverse()
                    .expect("validated reflected additive inverse")
            } else {
                value
            };
        }
        self.support
            .address(position)
            .map_or_else(R::storage_default, |address| self.values[address])
    }
}
