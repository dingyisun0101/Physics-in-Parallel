//! Mathematical definitions retain recipes; each launch owns a separate fixed-representation cache.
use super::{
    SamplingCoordinates,
    cache::{CacheMetadata, CacheValue},
    primitive::{DistributionPrimitive, SamplingPrimitive},
};
use crate::{
    Error, ErrorKind, NewObject, Result, ResultWriter, WriteResultTo,
    algorithm::random::IndexedRng,
    domain::{Axis, Index, Integer},
    execution::{ExecutionContext, object::Sealed},
    object::InferredDefinition,
    preparation::{InferredPreparedObject, execution_error},
    scalar::{IntegerBounds, Representation, Scalar},
    tensor::Vector,
};

/// Deferred exact Integer distribution. Source weights are captured once per independent initialization.
#[derive(Clone, Debug)]
pub struct WeightedDistribution {
    weights: Vector,
    pub(super) definition: InferredDefinition,
    total_bounds: Option<IntegerBounds>,
}
/// Reusable fixed binding and total-capacity proof; preparing neither fills weights nor builds a cache.
pub struct PreparedWeightedDistribution {
    snapshot: InferredPreparedObject,
    total_bounds: Option<IntegerBounds>,
}
impl WeightedDistribution {
    /// Declares mathematical items before supplying exact Integer weights.
    pub fn declare(items: Axis) -> Result<Self> {
        Self::from_weights(&Vector::declare(items)?)
    }
    /// Attaches one deferred weight recipe; existing sampling expressions keep the same dependency.
    pub fn with_initializer(
        &mut self,
        recipe: impl crate::initialization::InitializerRecipe<Vector>,
    ) -> Result<()> {
        crate::execution::ensure_unmaterialized(self)?;
        self.weights.with_initializer(recipe)
    }
    pub(super) fn total_bound_requirement(&self) -> Option<IntegerBounds> {
        self.total_bounds
    }
    /// Captures a nonempty mathematical item set and an Integer weight recipe without filling it.
    pub fn from_weights(weights: &Vector) -> Result<Self> {
        if weights.as_tensor().axes()[0].is_empty() {
            return Err(Error::new(
                ErrorKind::Domain,
                "a weighted distribution requires a nonempty mathematical item set",
            ));
        }
        let weights = weights.clone().with_domain::<Integer>()?;
        let definition = Self::snapshot_definition(&weights, None)?;
        Ok(Self {
            weights,
            definition,
            total_bounds: None,
        })
    }
    fn snapshot_definition(
        weights: &Vector,
        total_bounds: Option<IntegerBounds>,
    ) -> Result<InferredDefinition> {
        InferredDefinition::primitive(
            weights.as_tensor().axes().to_vec().into(),
            vec![weights.capture()],
            DistributionPrimitive { total_bounds },
        )
    }
    /// Fixes an additional total-weight lifetime requirement without changing the input weight binding.
    /// This can prove a tighter summary capacity or resolve a full-width sum that otherwise exceeds u128.
    pub fn with_total_bounds(mut self, bounds: IntegerBounds) -> Result<Self> {
        crate::execution::ensure_unmaterialized(&self)?;
        if bounds.includes_negative_values() {
            return Err(Error::new(
                ErrorKind::Domain,
                "total weight lifetime bounds must be nonnegative",
            ));
        }
        self.definition = Self::snapshot_definition(&self.weights, Some(bounds))?;
        self.total_bounds = Some(bounds);
        Ok(self)
    }
    /// Adds a hard first-binding weight requirement; it never casts the supplied weights.
    pub fn with_representation<R: Representation>(mut self) -> Result<Self> {
        crate::execution::ensure_unmaterialized(&self)?;
        self.weights = self.weights.with_representation::<R>()?;
        self.definition = Self::snapshot_definition(&self.weights, self.total_bounds)?;
        Ok(self)
    }
    /// Borrows the ordered mathematical items and optional display name without drawing.
    pub fn item_axis(&self) -> &Axis {
        &self.weights.as_tensor().axes()[0]
    }
    /// Proves fixed weight/summary capacities and resolves dependencies before initialization.
    pub fn prepare(&self, context: &ExecutionContext) -> Result<PreparedWeightedDistribution> {
        Ok(PreparedWeightedDistribution {
            snapshot: self.definition.prepare(context)?,
            total_bounds: self.total_bounds,
        })
    }
    /// Fills and indexes one independently owned weight snapshot.
    pub fn instantiate(
        &self,
        context: &ExecutionContext,
    ) -> Result<super::WeightedDistributionState> {
        self.prepare(context)?.instantiate()
    }
    fn sampling(
        &self,
        random: &IndexedRng,
        coordinates: SamplingCoordinates,
        excluded: Option<&Index>,
    ) -> Result<super::SampledIndex> {
        let excluded = excluded
            .map(|index| self.item_axis().index_set().position(index))
            .transpose()?;
        let ordinal = Scalar::from_definition(InferredDefinition::primitive(
            [].into(),
            vec![crate::preparation::CapturedObject::new(
                self.definition.clone(),
            )],
            SamplingPrimitive {
                random: *random,
                coordinates,
                excluded,
            },
        )?);
        super::SampledIndex::from_ordinal(ordinal, self.item_axis().clone())
    }
}
impl PreparedWeightedDistribution {
    /// Explains the selected input bindings; summary capacity remains an internal algorithm binding.
    pub fn binding_report(&self) -> &crate::execution::BindingReport {
        &self.snapshot.report
    }
    /// Initializes independent weights and cache; source writes after this point cannot alter this owner.
    pub fn instantiate(&self) -> Result<super::WeightedDistributionState> {
        let snapshot = self.snapshot.instantiate()?;
        let metadata = CacheMetadata {
            weights: self.snapshot.metadata.clone(),
            total_bounds: super::primitive::total_bounds(
                &self.snapshot.metadata,
                self.total_bounds,
            )?,
            requested_total_bounds: self.total_bounds,
        };
        let instance = snapshot
            .derive(metadata, |_, value| {
                Ok(value.storage.run_snapshot::<CacheValue>()?.clone())
            })
            .map_err(execution_error)?;
        Ok(super::WeightedDistributionState::from_instance(instance))
    }
}
impl<Destination> WriteResultTo<Destination> for WeightedDistribution {
    type Writer = ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        ResultWriter {
            source: self,
            destination,
        }
    }
}
impl ResultWriter<&WeightedDistribution, NewObject> {
    /// Defines an independent numerical vector containing this snapshot's authoritative weights.
    pub fn weight_vector(self) -> Result<Vector> {
        Vector::from_tensor(&crate::tensor::Tensor::from_definition(
            InferredDefinition::primitive(
                self.source.definition.axes().to_vec().into(),
                vec![crate::preparation::CapturedObject::new(
                    self.source.definition.clone(),
                )],
                super::primitive::WeightsPrimitive,
            )?,
        ))
    }
    /// Defines an independent distribution with one explicitly selected Integer weight representation.
    pub fn conversion<R: crate::scalar::IntegerArithmetic>(self) -> Result<WeightedDistribution> {
        let total = self.source.total_bounds;
        let weights = self.weight_vector()?;
        let result = WeightedDistribution::from_weights(&Vector::from_tensor(
            &weights
                .as_tensor()
                .write_result_to(NewObject)
                .conversion::<R>()?,
        )?)?;
        match total {
            Some(bounds) => result.with_total_bounds(bounds),
            None => Ok(result),
        }
    }
    /// Requires exact numerical round trips before rebuilding a separately bound distribution.
    pub fn exact_conversion<R: crate::scalar::IntegerArithmetic>(
        self,
    ) -> Result<WeightedDistribution> {
        let total = self.source.total_bounds;
        let weights = self.weight_vector()?;
        let result = WeightedDistribution::from_weights(&Vector::from_tensor(
            &weights
                .as_tensor()
                .write_result_to(NewObject)
                .exact_conversion::<R>()?,
        )?)?;
        match total {
            Some(bounds) => result.with_total_bounds(bounds),
            None => Ok(result),
        }
    }
    /// Defines one mathematical item-index result using explicit indexed random coordinates.
    pub fn weighted_sampling(
        self,
        random: &IndexedRng,
        coordinates: SamplingCoordinates,
    ) -> Result<super::SampledIndex> {
        self.source.sampling(random, coordinates, None)
    }
    /// Defines a draw excluding one item's full mass without changing the distribution.
    pub fn weighted_sampling_excluding(
        self,
        random: &IndexedRng,
        coordinates: SamplingCoordinates,
        excluded: impl Into<Index>,
    ) -> Result<super::SampledIndex> {
        self.source
            .sampling(random, coordinates, Some(&excluded.into()))
    }
}
impl ResultWriter<WeightedDistribution, NewObject> {
    /// Consumes a recipe on success; invalid sampling requests return the complete source definition.
    pub fn weighted_sampling(
        self,
        random: &IndexedRng,
        coordinates: SamplingCoordinates,
    ) -> std::result::Result<super::SampledIndex, Box<crate::OperationFailure<WeightedDistribution>>>
    {
        self.source
            .sampling(random, coordinates, None)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
    /// Consumes on success; a failed item exclusion returns the unchanged distribution recipe.
    pub fn weighted_sampling_excluding(
        self,
        random: &IndexedRng,
        coordinates: SamplingCoordinates,
        excluded: impl Into<Index>,
    ) -> std::result::Result<super::SampledIndex, Box<crate::OperationFailure<WeightedDistribution>>>
    {
        self.source
            .sampling(random, coordinates, Some(&excluded.into()))
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}

crate::execution::materializable_role!(
    WeightedDistribution,
    super::WeightedDistributionState,
    |self| &self.definition,
    |state| state.observe_weights_native()
);

impl WeightedDistribution {
    /// Observes this object after successful in-place materialization.
    pub fn observe(&self) -> crate::Result<super::DistributionObservation> {
        crate::execution::object::Sealed::observation_from(
            self,
            crate::execution::observe_object(self)?,
        )
    }
}
