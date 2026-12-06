//! Ready distribution edits use exclusive compute admission and checked logarithmic cache changes.
use super::{
    DistributionSummary, SamplingCoordinates,
    cache::{CacheMetadata, CacheValue, Change},
};
use crate::{
    Error, ErrorKind, NewObject, Result, ResultWriter, ThisObject, WriteResultTo,
    algorithm::random::IndexedRng,
    domain::{Axis, Index},
    preparation::execution_error,
    scalar::ScalarState,
};

/// An independent initialized distribution; source-vector writes never update this snapshot.
/// The fixed weight representation, total bounds and item set cannot be rebound in place.
pub struct WeightedDistributionState {
    pub(super) instance: staged_compute::Instance<CacheValue>,
    metadata: CacheMetadata,
}
impl WeightedDistributionState {
    /// Observes the actual cached weights for the shared mathematical-object boundary.
    pub(super) fn observe_weights_native(
        &self,
    ) -> Result<crate::preparation::value::NativeObservation> {
        self.instance
            .observe_with(WeightsObservation)
            .map_err(execution_error)
    }
    /// Creates an independent owner with the same weight representation and lifetime requirements.
    pub fn try_clone(&self) -> Result<Self> {
        self.independent_copy()
    }
    /// Explicitly converts into a new Integer weight owner; its summary capacity remains fixed by total bounds.
    pub fn try_clone_as<R: crate::scalar::IntegerArithmetic>(&self) -> Result<Self> {
        self.converted::<R>(false)
    }
    /// Converts only when every weight survives an exact round trip.
    pub fn try_clone_exact_as<R: crate::scalar::IntegerArithmetic>(&self) -> Result<Self> {
        self.converted::<R>(true)
    }
    /// Consumes on success; conversion failure returns the complete original owner.
    pub fn try_into_representation<R: crate::scalar::IntegerArithmetic>(
        self,
    ) -> std::result::Result<Self, Box<crate::OperationFailure<Self>>> {
        self.try_clone_as::<R>()
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self)))
    }
    fn converted<R: crate::scalar::IntegerArithmetic>(&self, exact: bool) -> Result<Self> {
        let mut metadata = self.metadata.clone();
        metadata.weights.representation = std::any::type_name::<R>();
        metadata.weights.integer_bounds = None;
        metadata.total_bounds =
            super::primitive::total_bounds(&metadata.weights, metadata.requested_total_bounds)?;
        let expected = metadata.clone();
        Ok(Self::from_instance(
            self.instance
                .derive(metadata, |context, cache| {
                    cache.converted::<R>(context, &expected, exact)
                })
                .map_err(execution_error)?,
        ))
    }
    pub(super) fn from_instance(instance: staged_compute::Instance<CacheValue>) -> Self {
        let metadata = instance.metadata();
        Self { instance, metadata }
    }
    /// Borrows the mathematical item indices and optional display name.
    pub fn item_axis(&self) -> &Axis {
        &self.metadata.weights.axes[0]
    }
    /// Borrows the admitted backend environment; the numerical API exposes no backend implementation types.
    pub fn execution_context(&self) -> &crate::execution::ExecutionContext {
        self.instance.execution_context()
    }
    /// Reads exact discrete diagnostics without observing or copying the weight vector.
    pub fn observe(&self) -> Result<DistributionSummary> {
        self.instance.observe().map_err(execution_error)
    }
    /// Reports the fixed lifetime requirement governing total mass and summary capacity.
    pub fn total_bounds(&self) -> &crate::scalar::IntegerBounds {
        &self.metadata.total_bounds
    }
    fn ordinal(&self, index: &Index) -> Result<usize> {
        self.item_axis().index_set().position(index)
    }
    fn edit(&mut self, change: Change, amount: &ScalarState) -> Result<()> {
        if amount.representation_name() != self.metadata.weights.representation {
            return Err(Error::new(
                ErrorKind::Representation,
                "weight change scalar differs from the fixed weight representation; convert explicitly",
            ));
        }
        self.instance
            .edit_using(amount.instance()?, |context, cache, amount| {
                cache.edit(context, change, amount)
            })
            .map_err(execution_error)
    }
    fn independent_copy(&self) -> Result<Self> {
        Ok(Self::from_instance(
            self.instance
                .derive(self.metadata.clone(), |context, cache| {
                    cache.independent_copy(context)
                })
                .map_err(execution_error)?,
        ))
    }
    fn assign_result(&mut self, result: &Self) -> Result<()> {
        crate::domain::compatible_axes(&self.metadata.weights.axes, &result.metadata.weights.axes)?;
        if self.metadata.weights.representation != result.metadata.weights.representation {
            return Err(Error::new(
                ErrorKind::Representation,
                "distribution destination has a different weight representation; convert explicitly",
            ));
        }
        self.instance
            .edit_using(&result.instance, |context, destination, source| {
                let replacement = source.copy_into_binding(context, &destination.metadata)?;
                *destination = replacement;
                Ok(())
            })
            .map_err(execution_error)
    }
    fn sample(
        &self,
        random: &IndexedRng,
        coordinates: SamplingCoordinates,
        excluded: Option<&Index>,
    ) -> Result<Index> {
        let excluded = excluded.map(|item| self.ordinal(item)).transpose()?;
        struct Request<'a> {
            random: &'a IndexedRng,
            coordinates: SamplingCoordinates,
            excluded: Option<usize>,
        }
        impl staged_compute::Observation<CacheValue> for Request<'_> {
            type Output = usize;
            fn observe(
                &self,
                context: &staged_compute::KernelContext<'_>,
                cache: &CacheValue,
            ) -> staged_compute::Result<usize> {
                cache.sample(context, self.random, self.coordinates, self.excluded)
            }
        }
        let ordinal = self
            .instance
            .observe_with(Request {
                random,
                coordinates,
                excluded,
            })
            .map_err(execution_error)?;
        self.item_axis().index_set().at_position(ordinal)
    }
}

/// Readback does not replace or reinitialize the authoritative sampling cache.
struct WeightsObservation;
impl staged_compute::Observation<CacheValue> for WeightsObservation {
    type Output = crate::preparation::value::NativeObservation;
    fn observe(
        &self,
        context: &staged_compute::KernelContext<'_>,
        cache: &CacheValue,
    ) -> staged_compute::Result<Self::Output> {
        use staged_compute::Value;
        let metadata = cache.metadata().weights;
        let weights = cache.weights(context, &metadata)?;
        Ok(crate::preparation::value::NativeObservation {
            metadata,
            values: weights.snapshot(context)?,
        })
    }
}
impl<Destination> WriteResultTo<Destination> for WeightedDistributionState {
    type Writer = ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        ResultWriter {
            source: self,
            destination,
        }
    }
}
impl ResultWriter<&WeightedDistributionState, NewObject> {
    /// Copies current authoritative weights into an independently mutable vector with the same storage binding.
    pub fn weight_vector(self) -> Result<crate::tensor::VectorState> {
        use staged_compute::Value;
        let metadata = self.source.metadata.weights.clone();
        let expected = metadata.clone();
        let instance = self
            .source
            .instance
            .derive(metadata, |context, cache| {
                Ok(crate::preparation::value::ResidentValue {
                    metadata: expected,
                    storage: cache.weights(context, &cache.metadata().weights)?,
                })
            })
            .map_err(execution_error)?;
        crate::tensor::VectorState::from_tensor_state(crate::tensor::TensorState::from_instance(
            instance,
        ))
    }
    /// Draws one mathematical item index using exact mass and explicit indexed coordinates.
    pub fn weighted_sampling(
        self,
        random: &IndexedRng,
        coordinates: SamplingCoordinates,
    ) -> Result<Index> {
        self.source.sample(random, coordinates, None)
    }
    /// Excludes one item's full mass from this draw without modifying the cache.
    pub fn weighted_sampling_excluding(
        self,
        random: &IndexedRng,
        coordinates: SamplingCoordinates,
        excluded: impl Into<Index>,
    ) -> Result<Index> {
        self.source
            .sample(random, coordinates, Some(&excluded.into()))
    }
    /// Copies this fixed binding into independent storage, then replaces one checked weight.
    pub fn weight_replacement(
        self,
        item: impl Into<Index>,
        weight: &ScalarState,
    ) -> Result<WeightedDistributionState> {
        let ordinal = self.source.ordinal(&item.into())?;
        let mut result = self.source.independent_copy()?;
        result.edit(Change::Replacement(ordinal), weight)?;
        Ok(result)
    }
    /// Copies into an independent owner, then transfers exact weight while preserving total mass.
    pub fn weight_transfer(
        self,
        from: impl Into<Index>,
        to: impl Into<Index>,
        amount: &ScalarState,
    ) -> Result<WeightedDistributionState> {
        let from = self.source.ordinal(&from.into())?;
        let to = self.source.ordinal(&to.into())?;
        let mut result = self.source.independent_copy()?;
        result.edit(Change::Transfer { from, to }, amount)?;
        Ok(result)
    }
}
impl ResultWriter<&mut WeightedDistributionState, ThisObject> {
    /// Replaces one weight without rebinding; every admissibility/capacity check precedes mutation.
    pub fn weight_replacement(self, item: impl Into<Index>, weight: &ScalarState) -> Result<()> {
        let ordinal = self.source.ordinal(&item.into())?;
        self.source.edit(Change::Replacement(ordinal), weight)
    }
    /// Transfers weight in logarithmic time; failed balance, bounds or capacity checks preserve state.
    pub fn weight_transfer(
        self,
        from: impl Into<Index>,
        to: impl Into<Index>,
        amount: &ScalarState,
    ) -> Result<()> {
        let from = self.source.ordinal(&from.into())?;
        let to = self.source.ordinal(&to.into())?;
        self.source.edit(Change::Transfer { from, to }, amount)
    }
}
impl ResultWriter<WeightedDistributionState, NewObject> {
    /// Consumes the distribution on success; a failed draw returns the complete unchanged owner.
    pub fn weighted_sampling(
        self,
        random: &IndexedRng,
        coordinates: SamplingCoordinates,
    ) -> std::result::Result<Index, Box<crate::OperationFailure<WeightedDistributionState>>> {
        self.source
            .sample(random, coordinates, None)
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
    /// Consumes on success; exclusion failure preserves the full source owner.
    pub fn weighted_sampling_excluding(
        self,
        random: &IndexedRng,
        coordinates: SamplingCoordinates,
        excluded: impl Into<Index>,
    ) -> std::result::Result<Index, Box<crate::OperationFailure<WeightedDistributionState>>> {
        self.source
            .sample(random, coordinates, Some(&excluded.into()))
            .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
    /// Consumes on success; failed replacement returns the complete unchanged numerical owner.
    pub fn weight_replacement(
        mut self,
        item: impl Into<Index>,
        weight: &ScalarState,
    ) -> std::result::Result<
        WeightedDistributionState,
        Box<crate::OperationFailure<WeightedDistributionState>>,
    > {
        match (ResultWriter {
            source: &mut self.source,
            destination: ThisObject,
        })
        .weight_replacement(item, weight)
        {
            Ok(()) => Ok(self.source),
            Err(error) => Err(Box::new(crate::OperationFailure::new(error, self.source))),
        }
    }
    /// Consumes on success; failed transfer returns the complete unchanged numerical owner.
    pub fn weight_transfer(
        mut self,
        from: impl Into<Index>,
        to: impl Into<Index>,
        amount: &ScalarState,
    ) -> std::result::Result<
        WeightedDistributionState,
        Box<crate::OperationFailure<WeightedDistributionState>>,
    > {
        match (ResultWriter {
            source: &mut self.source,
            destination: ThisObject,
        })
        .weight_transfer(from, to, amount)
        {
            Ok(()) => Ok(self.source),
            Err(error) => Err(Box::new(crate::OperationFailure::new(error, self.source))),
        }
    }
}
impl ResultWriter<&WeightedDistributionState, &mut WeightedDistributionState> {
    /// Writes an independently computed replacement into a supplied fixed binding; failure preserves it.
    pub fn weight_replacement(self, item: impl Into<Index>, weight: &ScalarState) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .weight_replacement(item, weight)?;
        self.destination.assign_result(&result)
    }
    /// Writes a conserved transfer result into a supplied fixed binding after all destination checks.
    pub fn weight_transfer(
        self,
        from: impl Into<Index>,
        to: impl Into<Index>,
        amount: &ScalarState,
    ) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .weight_transfer(from, to, amount)?;
        self.destination.assign_result(&result)
    }
}
