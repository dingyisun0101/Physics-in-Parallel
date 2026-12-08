//! Real consumer grammar uses one import, including required extension traits.
use staged_math::prelude::*;

#[test]
fn native_capabilities_work_without_optional_layers_or_method_ambiguity() -> Result<()> {
    assert_eq!(3_i16.addition(4_i16)?.multiplication(2_i16)?, 14);
    assert_eq!(9_f32.square_root()?, 3.0);
    assert_eq!(f32::convert_explicitly(7_u8)?, 7.0);
    assert_eq!(
        ComplexValue::new(2_f32, 3.0).conjugation()?,
        ComplexValue::new(2.0, -3.0),
    );
    Ok(())
}

#[cfg(feature = "scalar-cpu")]
#[test]
fn scalar_execution_needs_only_the_prelude_and_no_tensor_feature() -> Result<()> {
    let mut initial_temperature = Scalar::declare()?;
    let mut final_temperature = (&initial_temperature)
        .scalar_addition(real!(2))
        .write_result_to(NewObject)?;
    initial_temperature.with_initializer(real!(3))?;
    final_temperature.materialize(&ExecutionContext::cpu()?)?;
    assert_eq!(final_temperature.observe()?.native_value::<f32>()?, 5.0);
    Ok(())
}

#[cfg(feature = "cpu")]
#[test]
fn tensor_operations_keep_native_scalar_methods_unambiguous() -> Result<()> {
    let components = Axis::with_labels(["x", "y"])?.with_name("component")?;
    let mut displacement = Vector::declare(components)?;
    let mut doubled = (&displacement)
        .scalar_multiplication(real!(2))
        .write_result_to(NewObject)?;
    displacement.with_initializer(real!([3, 4]))?;
    doubled.materialize(&ExecutionContext::cpu()?)?;
    assert_eq!(doubled.observe()?.native_values::<f32>()?, &[6.0, 8.0]);
    assert_eq!(25_f32.square_root()?, 5.0);
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn canonical_streams_use_the_qualified_prelude_namespace() -> Result<()> {
    let execution_context = ExecutionContext::cpu()?;
    let mut source = Scalar::declare()?.with_integer_bounds(IntegerBounds::inclusive(0..=7)?)?;
    source.with_initializer(integer!(7))?;
    source.materialize(&execution_context)?;

    let mut bytes = Vec::new();
    source
        .prepare_serialization_to(serialization::writer(&mut bytes))?
        .execute()?;
    let mut restored = Scalar::declare()?;
    restored.with_initializer(Scalar::prepare_deserialization_from(
        serialization::reader(std::io::Cursor::new(bytes)),
    )?)?;
    restored.materialize(&execution_context)?;
    assert_eq!(restored.observe()?.native_value::<u8>()?, 7);
    Ok(())
}

#[cfg(all(
    feature = "algorithms",
    feature = "formulations",
    feature = "transforms"
))]
#[test]
fn scientific_recipes_compose_with_one_import_and_the_common_result() -> Result<()> {
    let sites = Axis::with_integer_indices(-1..=1)?.with_name("site")?;
    let mut field = Field::declare(CartesianLattice::declare([sites.clone()], [false])?, [])?;
    field.with_initializer(real!([1, 2, 3]))?;

    let mut weights = WeightedDistribution::declare(sites)?;
    weights.with_initializer(integer!([2, 1, 1]))?;
    let random = IndexedRng::new(ResolvedRng::new(7182, RngMethod::IndexedSplitMix64))?;
    let selected = (&weights)
        .weighted_sampling(
            &random,
            SamplingCoordinates {
                iteration: 0,
                stream: random::domain("prelude.scientific.selection.v1"),
                item: 0,
                component: 0,
            },
        )
        .write_result_to(NewObject)?;

    let spectrum = field
        .values()
        .discrete_fourier_transform(
            "site",
            Axis::with_integer_indices(0..=1)?.with_name("mode")?,
            FourierNormalization::Inverse,
        )
        .write_result_to(NewObject.codomain::<Complex>())?;
    let mut state = State::declare().include(&spectrum).include(&selected);
    state.materialize(&ExecutionContext::cpu()?)?;
    assert_eq!(
        state
            .observe(&spectrum)?
            .native_values::<ComplexValue<f32>>()?
            .len(),
        2
    );
    assert!(matches!(state.observe(&selected)?, Index::Integer(-1..=1)));
    Ok(())
}
