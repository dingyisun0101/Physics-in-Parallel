//! Compact recipes compose ordinary one-axis definitions without filling implicit entries.
use crate::{
    Result,
    domain::{Axis, Domain},
    object::{ObjectDefinition, PackedLayout, Storage},
};

/// A recipe for the independent entries of a compact matrix, in row-then-column order.
///
/// The nested recipe receives one one-based axis named `entry`. Its length is the
/// exact number of stored entries, including stored zeros. Its numerical domain
/// and precision follow ordinary deferred binding. The resulting matrix selects
/// the supplied storage; no logical dense array is constructed.
#[derive(Clone, Debug)]
pub struct CanonicalEntries<Recipe> {
    /// Fixed canonical support selected independently of numerical precision.
    storage: Storage,
    /// Deferred mathematical meaning for the one-axis canonical sequence.
    recipe: Recipe,
}

/// Describes only the independent entries of a compact matrix.
///
/// Pass an ordinary initializer or a composed `InitializerRecipe<Tensor<D>>`.
/// Dense and sparse storage are rejected when defining the matrix. The recipe
/// runs on the `entry` axis, rather than the matrix's row and column labels.
pub fn canonical_entries<Recipe>(storage: Storage, recipe: Recipe) -> CanonicalEntries<Recipe> {
    CanonicalEntries { storage, recipe }
}

impl<Recipe> CanonicalEntries<Recipe> {
    /// Higher mathematical layers adapt their own recipe interfaces without upward imports.
    pub(crate) fn definition<D: Domain>(
        self,
        axes: &[Axis],
        define: impl FnOnce(Recipe, &[Axis]) -> Result<ObjectDefinition<D>>,
    ) -> Result<ObjectDefinition<D>> {
        let support = PackedLayout::new(self.storage, axes)?;
        let entries = define(
            self.recipe,
            &[Axis::with_length(support.stored_len())
                .and_then(|declared_axis| declared_axis.with_name("entry"))?],
        )?;
        ObjectDefinition::primitive(
            axes.to_vec().into(),
            vec![crate::preparation::CapturedObject::new(entries)],
            crate::preparation::CanonicalEntries(self.storage),
        )
    }
}
