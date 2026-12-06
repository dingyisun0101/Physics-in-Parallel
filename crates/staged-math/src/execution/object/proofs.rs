//! A nonnumerical observation exercises the actual collection/retained contracts without publishing a partial algorithm API.
use super::{MathematicalObject, NumericalObservation, Sealed};
use crate::{
    Error, ErrorKind, Result, ThisObject, WriteResultTo,
    domain::{Axis, Index},
    execution::{ExecutionContext, ObjectCollection, UpdatePlan},
    input,
    preparation::{CapturedObject, ObjectRequirements, value::NativeObservation},
    scalar::{IntegerBounds, Scalar},
};

/// Proof-only structural definition: its ordinal is numerical but its observed meaning depends on this item set.
struct IndexSource {
    ordinal: Scalar,
    items: Axis,
}
impl IndexSource {
    fn new(ordinal: Scalar, items: Axis) -> Result<Self> {
        let maximum = items.len().checked_sub(1).ok_or_else(|| {
            Error::new(
                ErrorKind::Domain,
                "an index source needs a nonempty item set",
            )
        })?;
        let maximum = u64::try_from(maximum).map_err(|_| {
            Error::new(
                ErrorKind::Overflow,
                "proof item set exceeds ordinal capacity",
            )
        })?;
        Ok(Self {
            ordinal: ordinal
                .with_representation::<u64>()?
                .with_integer_bounds(IntegerBounds::inclusive(0_u64..=maximum)?)?,
            items,
        })
    }
}
impl Sealed for IndexSource {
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
        let ordinal =
            <Scalar as NumericalObservation>::from_observation(observed).native_value::<u64>()?;
        let ordinal = usize::try_from(ordinal).map_err(|_| {
            Error::new(
                ErrorKind::Overflow,
                "observed index exceeds ordinal capacity",
            )
        })?;
        self.items.index_set().at_position(ordinal)
    }
}
impl MathematicalObject for IndexSource {
    type Observation = Index;
}

#[test]
fn contextual_observations_distinguish_identical_ordinals_in_independent_item_sets() {
    let context = ExecutionContext::cpu().unwrap();
    let ordinal = Scalar::from_initializer(input::fixed_width_value(1_u64)).unwrap();
    let named = IndexSource::new(
        ordinal.clone(),
        Axis::with_labels(["left", "right"]).unwrap(),
    )
    .unwrap();
    let signed = IndexSource::new(ordinal, Axis::with_integer_indices(-2..=-1).unwrap()).unwrap();
    let collection = ObjectCollection::new()
        .include(&named)
        .include(&signed)
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(collection.observe(&named).unwrap(), Index::from("right"));
    assert_eq!(collection.observe(&signed).unwrap(), Index::from(-1));
    drop(collection);
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn retained_observations_keep_structural_context_and_numeric_update_adapters() {
    let context = ExecutionContext::cpu().unwrap();
    let mut counter = Scalar::from_initializer(input::fixed_width_value(0_u64))
        .unwrap()
        .with_integer_bounds(IntegerBounds::inclusive(0_u64..=2).unwrap())
        .unwrap();
    let selection = IndexSource::new(
        counter.clone(),
        Axis::with_labels(["first", "second", "third"]).unwrap(),
    )
    .unwrap();
    let update = (&mut counter)
        .write_result_to(ThisObject)
        .scalar_addition(&crate::integer!(1))
        .unwrap();
    let program = ObjectCollection::new()
        .include(&selection)
        .with_transition(UpdatePlan::ordered((update,)));
    let mut state = program
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(state.observe(&selection).unwrap(), Index::from("first"));
    state.execute().unwrap();
    assert_eq!(state.observe(&selection).unwrap(), Index::from("second"));
    state.execute().unwrap();
    assert_eq!(state.observe(&selection).unwrap(), Index::from("third"));
    assert!(state.execute().is_err());
    assert!(state.is_failed());
    drop(state);
    assert_eq!(context.resident_bytes(), 0);
}
