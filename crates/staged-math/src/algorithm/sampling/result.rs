//! Structural sample observations preserve their possible mathematical indices without a public dtype.
use crate::{
    Error, ErrorKind, Result,
    domain::{Axis, Index},
    execution::{
        ExecutionContext, MathematicalObject,
        object::{NumericalObservation, Sealed},
    },
    preparation::{CapturedObject, ObjectRequirements, value::NativeObservation},
    scalar::{IntegerBounds, PreparedScalar, Scalar, ScalarState},
};

/// Deferred selection of one mathematical item index, including a categorical label.
/// Its internal ordinal carrier is private; users do not select a numerical representation.
#[derive(Clone, Debug)]
pub struct SampledIndex {
    ordinal: Scalar,
    items: Axis,
}
/// Resolved sampling result; no random value or numerical owner exists before initialization.
pub struct PreparedSampledIndex {
    ordinal: PreparedScalar,
    items: Axis,
}
/// One independently initialized mathematical index selection.
/// Observation returns the original item label rather than a native storage ordinal.
pub struct SampledIndexState {
    ordinal: ScalarState,
    items: Axis,
}

/// Checks the private carrier and reconstructs a mathematical index using the definition's context.
fn selected_index(observed: crate::scalar::ScalarObservation, items: &Axis) -> Result<Index> {
    macro_rules! dispatch {($($ordinal:ty),*)=>{$(if observed.representation_name()==std::any::type_name::<$ordinal>() {
        let ordinal=usize::try_from(observed.native_value::<$ordinal>()?).map_err(|_|Error::new(ErrorKind::Overflow,"sampled item ordinal exceeds this platform's index capacity"))?;
        return items.index_set().at_position(ordinal);
    })*};}
    dispatch!(u8, u16, u32, u64, u128, usize);
    Err(Error::new(
        ErrorKind::Representation,
        "a structural sampled index requires an unsigned ordinal binding",
    ))
}
impl SampledIndex {
    /// Closed algorithm boundary: a structural selection has a fixed carrier and a proven finite index range.
    pub(super) fn from_ordinal(ordinal: Scalar, items: Axis) -> Result<Self> {
        let last = items.len().checked_sub(1).ok_or_else(|| {
            Error::new(
                ErrorKind::Domain,
                "sampling requires a nonempty mathematical item set",
            )
        })?;
        Ok(Self {
            ordinal: ordinal
                .with_integer_bounds(IntegerBounds::inclusive(0_u128..=last as u128)?)?,
            items,
        })
    }
    /// Borrows the possible item indices and optional display name without drawing a sample.
    pub fn item_axis(&self) -> &Axis {
        &self.items
    }
    /// Resolves sampling dependencies through the ordinary compute preparation contract.
    pub fn prepare(&self, context: &ExecutionContext) -> Result<PreparedSampledIndex> {
        Ok(PreparedSampledIndex {
            ordinal: self.ordinal.prepare(context)?,
            items: self.items.clone(),
        })
    }
    /// Initializes one independent indexed draw and its numerical dependencies.
    pub fn instantiate(&self, context: &ExecutionContext) -> Result<SampledIndexState> {
        self.prepare(context)?.instantiate()
    }
}
impl PreparedSampledIndex {
    /// Explains admitted dependency bindings; the ordinal carrier is an internal implementation detail.
    pub fn binding_report(&self) -> &crate::execution::BindingReport {
        self.ordinal.binding_report()
    }
    /// Initializes an independent result; repeated equal indexed requests deliberately replay their draw.
    pub fn instantiate(&self) -> Result<SampledIndexState> {
        Ok(SampledIndexState {
            ordinal: self.ordinal.instantiate()?,
            items: self.items.clone(),
        })
    }
}
impl SampledIndexState {
    /// Borrows the mathematical item set independently of the selected value.
    pub fn item_axis(&self) -> &Axis {
        &self.items
    }
    /// Observes one mathematical index or label, validating the private ordinal before lookup.
    pub fn observe(&self) -> Result<Index> {
        selected_index(self.ordinal.observe()?, &self.items)
    }
}
impl Sealed for SampledIndex {
    fn capture(&self) -> CapturedObject {
        self.ordinal.capture()
    }
    fn object_key(&self) -> usize {
        self.ordinal.object_key()
    }
    fn object_requirements(&self) -> ObjectRequirements {
        self.ordinal.object_requirements()
    }
    fn observation_from(&self, observed: NativeObservation) -> Result<Index> {
        selected_index(
            <Scalar as NumericalObservation>::from_observation(observed),
            &self.items,
        )
    }
}
impl MathematicalObject for SampledIndex {
    type Observation = Index;
}

crate::execution::materializable_role!(
    SampledIndex,
    SampledIndexState,
    |self| &self.ordinal.definition,
    |state| Ok(state.ordinal.observe()?.into_native())
);

impl SampledIndex {
    /// Observes this object after successful in-place materialization.
    pub fn observe(&self) -> crate::Result<crate::domain::Index> {
        crate::execution::object::Sealed::observation_from(
            self,
            crate::execution::observe_object(self)?,
        )
    }
}
