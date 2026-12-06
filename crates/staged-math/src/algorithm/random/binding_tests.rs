//! Distribution-level tests stay above the scalar/tensor binding layers.
use super::{IndexedBernoulli, IndexedRng, RandomCoordinates, ResolvedRng, RngMethod};
use crate::{
    ErrorKind,
    domain::Axis,
    execution::ExecutionContext,
    initialization::InitializerRecipe,
    scalar::{IntegerBounds, Scalar},
    tensor::Tensor,
};

#[test]
fn polymorphic_bernoulli_couples_field_precision_without_coercing_other_domains() {
    let context = ExecutionContext::cpu().unwrap();
    let probability = Scalar::from_initializer(crate::input::fixed_width_value(0.5_f64))
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    let random = IndexedRng::new(ResolvedRng::new(781, RngMethod::IndexedSplitMix64)).unwrap();
    let recipe =
        IndexedBernoulli::new(random, RandomCoordinates::new(0, 91)).probability(probability);
    let definition: Tensor = recipe.define(&[Axis::with_length(8).unwrap()]).unwrap();
    assert_eq!(
        definition
            .definition
            .prepare(&context)
            .unwrap()
            .metadata
            .representation,
        "f64"
    );
    let boolean = definition
        .definition
        .clone()
        .with_representation::<bool>()
        .unwrap()
        .prepare(&context)
        .unwrap();
    assert_eq!(boolean.metadata.representation, "bool");
    assert!(boolean.metadata.integer_bounds.is_none());
    let integer = definition
        .definition
        .clone()
        .with_representation::<i8>()
        .unwrap()
        .prepare(&context)
        .unwrap();
    assert_eq!(integer.metadata.representation, "i8");
    assert_eq!(
        integer.metadata.integer_bounds,
        Some(IntegerBounds::inclusive(0..=1).unwrap())
    );
    let conflict = definition.definition.with_representation::<f32>().unwrap();
    assert_eq!(
        conflict.prepare(&context).err().unwrap().kind(),
        ErrorKind::Representation
    );
    assert_eq!(context.resident_bytes(), 0);
}
