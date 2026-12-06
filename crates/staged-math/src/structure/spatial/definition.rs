//! Spatial inputs join one ordinary component binding before any numerical filling.
use super::{SpatialReal, kernel};
use crate::{
    Error, ErrorKind, Result,
    domain::{Axis, Index},
    execution::{ExecutionContext, ObjectCollection, PreparedObjectCollection, object::Sealed},
    object::InferredDefinition,
    preparation::{CapturedObject, ResidentObjects},
    scalar::Scalar,
    tensor::{Tensor, TensorObservation, Vector},
};
use std::sync::Arc;

/// Deferred nonperiodic spatial cell index over positions shaped [point, component].
/// Cell candidates are not distance-filtered and do not implement a physical boundary law.
#[derive(Clone)]
pub struct SpatialIndex {
    /// Original position identity remains available for one-time initialization through this role.
    positions_source: Tensor,
    positions: Tensor,
    minimum: Vector,
    maximum: Vector,
    cell_width: Scalar,
}
/// Resolved joint input binding; points and geometry remain unfilled.
pub struct PreparedSpatialIndex {
    source: PreparedObjectCollection,
    selectors: Vec<(usize, crate::preparation::ObjectRequirements)>,
    axes: Arc<[Axis]>,
}
/// Immutable admitted index and its authoritative numerical inputs, bound once.
pub struct SpatialIndexState {
    pub(super) source: staged_compute::Instance<ResidentObjects>,
    pub(super) slots: Vec<usize>,
    pub(super) index: staged_compute::Instance<kernel::IndexValue>,
    metadata: kernel::Metadata,
}
impl SpatialIndex {
    /// Declares point/component axes and geometry before supplying position values.
    pub fn declare(
        point_axis: Axis,
        component_axis: Axis,
        minimum: &Vector,
        maximum: &Vector,
        cell_width: impl crate::scalar::ScalarOperand,
    ) -> Result<Self> {
        let positions = Tensor::declare([point_axis, component_axis])?;
        Self::new(&positions, minimum, maximum, cell_width)
    }
    /// Attaches positions while preserving the composite geometry/representation constraints.
    pub fn with_initializer(
        &mut self,
        recipe: impl crate::initialization::InitializerRecipe<Tensor>,
    ) -> Result<()> {
        crate::execution::ensure_unmaterialized(self)?;
        self.positions_source.with_initializer(recipe)
    }
    /// Declares points and finite rectangular bounds; no precision or cell memberships are chosen.
    pub fn new(
        positions: &Tensor,
        minimum: &Vector,
        maximum: &Vector,
        cell_width: impl crate::scalar::ScalarOperand,
    ) -> Result<Self> {
        let cell_width = crate::scalar::scalar_operand(cell_width)?;
        if positions.axes().len() != 2 || positions.axes()[1].is_empty() {
            return Err(Error::new(
                ErrorKind::Indices,
                "spatial positions require ordered point and nonempty component axes",
            ));
        }
        crate::domain::compatible_axes(std::slice::from_ref(&positions.axes()[1]), minimum.axes())?;
        crate::domain::compatible_axes(std::slice::from_ref(&positions.axes()[1]), maximum.axes())?;
        let inputs = vec![
            CapturedObject::new(positions.definition.clone()),
            CapturedObject::new(minimum.as_tensor().definition.clone()),
            CapturedObject::new(maximum.as_tensor().definition.clone()),
            CapturedObject::new(cell_width.definition.clone()),
        ];
        let positions_source = positions.clone();
        let positions = Tensor::from_definition(InferredDefinition::primitive(
            positions.axes().to_vec().into(),
            inputs,
            crate::preparation::CompositeBinding,
        )?)
        .with_domain::<crate::domain::Real>()?;
        Ok(Self {
            positions_source,
            positions,
            minimum: minimum.clone(),
            maximum: maximum.clone(),
            cell_width: cell_width.clone(),
        })
    }
    /// Adds a single first-binding requirement across points and geometry; native inputs never cast.
    pub fn with_representation<R: SpatialReal>(mut self) -> Result<Self> {
        crate::execution::ensure_unmaterialized(&self)?;
        self.positions = self.positions.with_representation::<R>()?;
        Ok(self)
    }
    /// Borrows declared point labels before any coordinates are filled.
    pub fn point_axis(&self) -> &Axis {
        &self.positions.axes()[0]
    }
    /// Borrows ordered coordinate components; labels need not be integral ordinals.
    pub fn component_axis(&self) -> &Axis {
        &self.positions.axes()[1]
    }
    /// Resolves all aliases/requirements once; the composite binding imposes CPU capability and equal precision.
    pub fn prepare(&self, context: &ExecutionContext) -> Result<PreparedSpatialIndex> {
        let source = ObjectCollection::new()
            .include(&self.positions)
            .include(&self.minimum)
            .include(&self.maximum)
            .include(&self.cell_width)
            .prepare(context)?;
        let selectors = vec![
            (
                self.positions.object_key(),
                self.positions.object_requirements(),
            ),
            (
                self.minimum.object_key(),
                self.minimum.object_requirements(),
            ),
            (
                self.maximum.object_key(),
                self.maximum.object_requirements(),
            ),
            (
                self.cell_width.object_key(),
                self.cell_width.object_requirements(),
            ),
        ];
        Ok(PreparedSpatialIndex {
            source,
            selectors,
            axes: self.positions.axes().to_vec().into(),
        })
    }
    /// Initializes independently and compiles the admitted index from those same inputs exactly once.
    pub fn instantiate(&self, context: &ExecutionContext) -> Result<SpatialIndexState> {
        self.prepare(context)?.instantiate()
    }
}
impl PreparedSpatialIndex {
    /// Reports actual per-component precision and CPU placement before numerical initialization.
    pub fn binding_report(&self) -> &crate::execution::BindingReport {
        self.source.binding_report()
    }
    /// Creates independent points/cache owners on each launch, without restarting an existing owner.
    pub fn instantiate(&self) -> Result<SpatialIndexState> {
        let (source, slots) = self
            .source
            .instantiate()?
            .into_selected_roots(&self.selectors)?;
        let index = kernel::compile(&source, &slots, Arc::clone(&self.axes))?;
        let metadata = index.metadata();
        Ok(SpatialIndexState {
            source,
            slots,
            index,
            metadata,
        })
    }
}
impl SpatialIndexState {
    /// Borrows fixed mathematical point labels.
    pub fn point_axis(&self) -> &Axis {
        &self.metadata.axes[0]
    }
    /// Borrows fixed mathematical component labels.
    pub fn component_axis(&self) -> &Axis {
        &self.metadata.axes[1]
    }
    /// Reports the one fixed coordinate representation.
    pub fn representation_name(&self) -> &'static str {
        self.metadata.representation
    }
    /// Observes unique candidate pairs using the original mathematical point labels.
    /// The result is independent host metadata; physical distance filtering remains explicit.
    pub fn observe_candidate_pairs(&self) -> Result<Vec<[Index; 2]>> {
        kernel::observe_pairs(&self.index)
    }
    /// Observes authoritative positions without retaining a second host mirror.
    pub fn observe_positions(&self) -> Result<TensorObservation> {
        kernel::observe_positions(&self.source, self.slots[0])
    }
    /// Explicitly clones all numerical inputs into a new precision and rebuilds memberships there.
    pub fn try_clone_as<R: SpatialReal>(&self) -> Result<Self> {
        let source = crate::preparation::convert_roots::<R>(&self.source, &self.slots)?;
        let slots = vec![0, 1, 2, 3];
        let index = kernel::compile(&source, &slots, self.index.metadata().axes)?;
        let metadata = index.metadata();
        Ok(Self {
            source,
            slots,
            index,
            metadata,
        })
    }
    /// Consumes on success; a conversion/geometry failure returns the unchanged original owner.
    pub fn try_into_representation<R: SpatialReal>(
        self,
    ) -> std::result::Result<Self, Box<crate::OperationFailure<Self>>> {
        self.try_clone_as::<R>()
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self)))
    }
}

impl crate::ResultWriter<&SpatialIndexState, crate::NewObject> {
    /// Copies inputs and the derived cell index independently, retaining their fixed precision.
    pub fn independent_copy(self) -> Result<SpatialIndexState> {
        match self.source.representation_name() {
            "f32" => self.source.try_clone_as::<f32>(),
            "f64" => self.source.try_clone_as::<f64>(),
            _ => Err(crate::Error::new(
                crate::ErrorKind::Representation,
                "spatial index has an unregistered Real representation",
            )),
        }
    }
}

crate::execution::materializable_role!(
    SpatialIndex,
    SpatialIndexState,
    |self| &self.positions.definition,
    |state| Ok(state.observe_positions()?.into_native())
);

impl SpatialIndex {
    /// Observes candidate pairs from this materialized index.
    pub fn observe_candidate_pairs(&self) -> Result<Vec<[Index; 2]>> {
        crate::execution::with_object_state(self, SpatialIndexState::observe_candidate_pairs)
    }
    /// Observes initialized positions without rebuilding the index.
    pub fn observe_positions(&self) -> Result<TensorObservation> {
        Ok(
            <Tensor as crate::execution::object::NumericalObservation>::from_observation(
                crate::execution::observe_object(self)?,
            ),
        )
    }
}
