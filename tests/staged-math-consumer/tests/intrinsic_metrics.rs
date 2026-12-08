#![cfg(feature = "cpu")]
//! Intrinsic Real destinations preserve the checked precision and ownership routes.
use staged_math::prelude::*;

#[test]
fn inferred_metrics_match_explicit_routes_in_each_component_precision() -> Result<()> {
    macro_rules! check {
        ($number:ty) => {{
            let execution_context = ExecutionContext::cpu()?;
            let components = Axis::with_labels(["x", "y"])?.with_name("component")?;
            let mut vector = Vector::declare(components.clone())?
                .with_representation::<ComplexValue<$number>>()?;
            vector.with_initializer(vec![
                ComplexValue::new(3 as $number, 4 as $number),
                ComplexValue::new(0 as $number, 0 as $number),
            ])?;
            let inferred = (&vector).euclidean_norm().write_result_to(NewObject)?;
            let explicit = (&vector)
                .euclidean_norm()
                .write_result_to(NewObject.codomain::<Real>())?;
            let squared = (&vector)
                .squared_euclidean_norm()
                .write_result_to(NewObject)?;
            let largest = (&vector)
                .maximum_absolute_magnitude()
                .write_result_to(NewObject)?;
            let mut state = State::declare()
                .include(&inferred)
                .include(&explicit)
                .include(&squared)
                .include(&largest);
            state.materialize(&execution_context)?;
            let inferred_value = state.observe(&inferred)?.native_value::<$number>()?;
            let explicit_value = state.observe(&explicit)?.native_value::<$number>()?;
            assert_eq!(inferred_value.to_bits(), explicit_value.to_bits());
            assert_eq!(inferred_value, 5 as $number);
            assert_eq!(
                state.observe(&squared)?.native_value::<$number>()?,
                25 as $number
            );
            assert_eq!(
                state.observe(&largest)?.native_value::<$number>()?,
                5 as $number
            );

            let ready = vector.prepare(&execution_context)?.instantiate()?;
            let norm = (&ready).euclidean_norm().write_result_to(NewObject)?;
            assert_eq!(
                norm.observe()?.native_value::<$number>()?.to_bits(),
                inferred_value.to_bits()
            );
            let owned_norm = ready.squared_euclidean_norm().write_result_to(NewObject)?;
            assert_eq!(
                owned_norm.observe()?.native_value::<$number>()?,
                25 as $number
            );

            let mut matrix = Matrix::declare(Axis::with_length(1)?, components)?
                .with_representation::<$number>()?;
            matrix.with_initializer(vec![3 as $number, 4 as $number])?;
            let mut frobenius = matrix.frobenius_norm().write_result_to(NewObject)?;
            frobenius.materialize(&execution_context)?;
            assert_eq!(
                frobenius.observe()?.native_value::<$number>()?,
                5 as $number
            );
        }};
    }
    check!(f32);
    check!(f64);
    Ok(())
}

#[test]
fn inferred_axis_norms_preserve_indices_and_reject_zero_normalization() -> Result<()> {
    let execution_context = ExecutionContext::cpu()?;
    let sites = Axis::with_integer_indices(-1..=0)?.with_name("site")?;
    let components = Axis::with_labels(["x", "y"])?.with_name("component")?;
    let mut values = Tensor::declare([sites, components])?;
    values.with_initializer(real!([[3, 4], [0, 0]]))?;
    let mut norms = (&values)
        .axis_euclidean_norms("component")
        .write_result_to(NewObject)?;
    norms.materialize(&execution_context)?;
    let observation = norms.observe()?;
    assert_eq!(observation.native_values::<f32>()?, &[5.0, 0.0]);
    assert_eq!(
        observation.axes()[0].index_set(),
        Axis::with_integer_indices(-1..=0)?.index_set()
    );

    let mut invalid = (&values)
        .axis_euclidean_normalization("component")
        .write_result_to(NewObject)?;
    assert_eq!(
        invalid.materialize(&execution_context).unwrap_err().kind(),
        ErrorKind::Domain
    );
    assert!(invalid.observe().is_err());
    Ok(())
}
