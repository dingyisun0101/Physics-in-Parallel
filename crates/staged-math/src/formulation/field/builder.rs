//! Lattice and component signatures precede recipes and numerical state.
use super::*;
use crate::domain::Axis;

/// An unfinished field signature, independent of numerical representation.
pub struct FieldBuilder<D: Domain> {
    topology: CartesianLattice,
    components: Vec<Axis>,
    domain: std::marker::PhantomData<D>,
}
impl<D: Domain> FieldBuilder<D> {
    pub(super) fn new(topology: CartesianLattice) -> Self {
        Self {
            topology,
            components: Vec::new(),
            domain: std::marker::PhantomData,
        }
    }
    /// Declares trailing vector/tensor component arguments at each lattice site.
    pub fn with_component_axes(mut self, axes: impl IntoIterator<Item = Axis>) -> Self {
        self.components.extend(axes);
        self
    }
    fn axes(&self) -> Vec<Axis> {
        self.topology
            .axes()
            .iter()
            .cloned()
            .chain(self.components.iter().cloned())
            .collect()
    }
    /// Attaches an early deferred recipe; no field values are filled.
    pub fn with_initializer(self, recipe: impl InitializerRecipe<Tensor<D>>) -> Result<Field<D>> {
        let values = Tensor::on_axes(self.axes()).with_initializer(recipe)?;
        Field::from_tensor(self.topology, &values)
    }
    /// Declares a field whose numerical source will be supplied at task startup.
    pub fn declare(self) -> Result<Field<D>> {
        let values = Tensor::on_axes(self.axes()).declare()?;
        Field::from_tensor(self.topology, &values)
    }
}
