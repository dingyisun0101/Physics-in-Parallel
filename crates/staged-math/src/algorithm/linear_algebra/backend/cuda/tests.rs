//! Native providers must preserve reusable factor ownership and scaled residual checks.
use super::*;
use crate::{
    domain::Axis,
    input,
    preparation::{device, value::ResidentValue},
};
use staged_compute::{ExecutionContext, ExecutionMode};
use std::sync::Arc;
#[test]
#[ignore = "requires explicit partitioned real CUDA qualification"]
fn reusable_cholesky_and_triangular_solves_use_native_precisions() {
    let context = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    macro_rules! check {
        ($r:ty) => {{
            let axes: Arc<[Axis]> =
                Arc::from([Axis::with_length(2).unwrap(), Axis::with_length(2).unwrap()]);
            let source = input::fixed_width_values(vec![4 as $r, 1., 1., 3.])
                .into_definition(Arc::clone(&axes))
                .unwrap();
            let source = source
                .prepare(&context)
                .unwrap()
                .compute
                .initialize()
                .unwrap();
            let metadata = source.metadata();
            let factor_metadata = super::super::native::FactorMetadata {
                source: metadata.clone(),
                method: super::super::native::Method::Cholesky,
                maximum_iterations: 1000,
            };
            let gpu = prepare(&metadata, std::slice::from_ref(&metadata), factor_metadata)
                .unwrap()
                .unwrap();
            let factors = source
                .derive(metadata.clone(), move |scope, source| {
                    Ok(ResidentValue {
                        metadata: source.metadata.clone(),
                        storage: gpu.run(scope, &[source])?,
                    })
                })
                .unwrap();
            let right = input::fixed_width_values(vec![1 as $r, 2., 2., 1.])
                .into_definition(axes.clone())
                .unwrap();
            let right = right
                .prepare(&context)
                .unwrap()
                .compute
                .initialize()
                .unwrap();
            for _ in 0..2 {
                let output = metadata.clone();
                let result = factors
                    .derive_with(&right, output.clone(), move |scope, factors, right| {
                        let factors = factors
                            .storage
                            .run_snapshot::<super::super::native::FactorValue>()?;
                        assert_eq!(staged_compute::Value::buffers(factors).len(), 2);
                        let result =
                            super::super::native::solve(scope, factors, right, &output, false)?;
                        device::native_buffer::<$r>(&result.storage)?;
                        Ok(result)
                    })
                    .unwrap();
                let observed = result.observe().unwrap();
                for (&a, b) in observed.values.native_values::<$r>().unwrap().iter().zip([
                    1 as $r / 11.,
                    5 as $r / 11.,
                    7 as $r / 11.,
                    2 as $r / 11.,
                ]) {
                    assert!((a - b).abs() <= 256 as $r * <$r>::EPSILON, "{a} vs {b}");
                }
            }
            #[cfg(feature = "sparse")]
            {
                // Empty solutions must honor an explicitly sparse destination,
                // including the early zero-column branch of a reusable solve.
                let rhs = input::fixed_width_values(Vec::<$r>::new())
                    .into_definition(Arc::from([
                        Axis::with_length(2).unwrap(),
                        Axis::with_length(0).unwrap(),
                    ]))
                    .unwrap()
                    .prepare(&context)
                    .unwrap()
                    .compute
                    .initialize()
                    .unwrap();
                let mut output = rhs.metadata();
                output.storage = crate::object::Storage::Sparse;
                let result = factors
                    .derive_with(&rhs, output.clone(), move |scope, factors, rhs| {
                        let factors = factors
                            .storage
                            .run_snapshot::<super::super::native::FactorValue>()?;
                        let result =
                            super::super::native::solve(scope, factors, rhs, &output, false)?;
                        assert!(
                            result.storage.read::<$r>(scope)?.sparse_full().is_some(),
                            "an empty result still owns its requested storage format"
                        );
                        Ok(result)
                    })
                    .unwrap();
                assert!(
                    result
                        .observe()
                        .unwrap()
                        .values
                        .native_values::<$r>()
                        .unwrap()
                        .is_empty()
                );
            }
            let triangle = input::fixed_width_values(vec![2 as $r, 0., 1., 3.])
                .into_definition(axes.clone())
                .unwrap()
                .into_inferred();
            let rhs = input::fixed_width_values(vec![1 as $r, 2.])
                .into_definition(Arc::from([axes[0].clone()]))
                .unwrap()
                .into_inferred();
            let result = crate::object::InferredDefinition::primitive(
                Arc::from([axes[0].clone()]),
                vec![
                    crate::preparation::CapturedObject::new(triangle),
                    crate::preparation::CapturedObject::new(rhs),
                ],
                super::super::triangular::TriangularSolve { upper: false },
            )
            .unwrap();
            let result = device::test_initialize(result, &context).unwrap();
            assert_eq!(
                result
                    .observe()
                    .unwrap()
                    .values
                    .native_values::<$r>()
                    .unwrap(),
                &[0.5, 0.5]
            );
            drop(result);
            drop(right);
            drop(factors);
            drop(source);
        }};
    }
    check!(f32);
    check!(f64);
    assert_eq!(context.resident_bytes(), 0);
}
#[test]
#[ignore = "requires explicit partitioned real CUDA qualification"]
fn complex_cholesky_components_and_solutions_preserve_native_layouts() {
    use crate::scalar::ComplexValue as Complex;
    let context = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    macro_rules! check {
        ($r:ty) => {{
            let axes: Arc<[Axis]> =
                Arc::from([Axis::with_length(2).unwrap(), Axis::with_length(2).unwrap()]);
            let source = input::fixed_width_values(vec![
                Complex::new(4 as $r, 0 as $r),
                Complex::new(1 as $r, 1 as $r),
                Complex::new(1 as $r, -1 as $r),
                Complex::new(3 as $r, 0 as $r),
            ])
            .into_definition(axes.clone())
            .unwrap();
            let source = source
                .prepare(&context)
                .unwrap()
                .compute
                .initialize()
                .unwrap();
            let metadata = source.metadata();
            let factor_metadata = super::super::native::FactorMetadata {
                source: metadata.clone(),
                method: super::super::native::Method::Cholesky,
                maximum_iterations: 1000,
            };
            let gpu = prepare(&metadata, std::slice::from_ref(&metadata), factor_metadata)
                .unwrap()
                .unwrap();
            let factors = source
                .derive(metadata.clone(), move |scope, source| {
                    Ok(ResidentValue {
                        metadata: source.metadata.clone(),
                        storage: gpu.run(scope, &[source])?,
                    })
                })
                .unwrap();
            let expected = metadata.clone();
            let lower = factors
                .derive(metadata.clone(), move |scope, factors| {
                    let factor = factors
                        .storage
                        .run_snapshot::<super::super::native::FactorValue>()?;
                    let storage = factor.payload.matrix(
                        scope,
                        super::super::native::Piece::Lower,
                        &expected,
                    )?;
                    device::native_buffer::<Complex<$r>>(&storage)?;
                    Ok(ResidentValue {
                        metadata: expected,
                        storage,
                    })
                })
                .unwrap();
            let observed = lower.observe().unwrap();
            let values = observed.values.native_values::<Complex<$r>>().unwrap();
            assert_eq!(values[0], Complex::new(2., 0.));
            assert_eq!(values[1], Complex::new(0., 0.));
            assert_eq!(values[2], Complex::new(0.5, -0.5));
            assert!((values[3].re - (2.5 as $r).sqrt()).abs() <= 64 as $r * <$r>::EPSILON);
            drop(observed);
            drop(lower);
            let right = input::fixed_width_values(vec![
                Complex::new(1 as $r, 0 as $r),
                Complex::new(2 as $r, 0 as $r),
            ])
            .into_definition(Arc::from([axes[0].clone()]))
            .unwrap();
            let right = right
                .prepare(&context)
                .unwrap()
                .compute
                .initialize()
                .unwrap();
            let output = right.metadata();
            let result = factors
                .derive_with(&right, output.clone(), move |scope, factors, right| {
                    let factor = factors
                        .storage
                        .run_snapshot::<super::super::native::FactorValue>()?;
                    super::super::native::solve(scope, factor, right, &output, false)
                })
                .unwrap();
            let observed = result.observe().unwrap();
            for (&a, b) in observed
                .values
                .native_values::<Complex<$r>>()
                .unwrap()
                .iter()
                .zip([Complex::new(0.1, -0.2), Complex::new(0.7, 0.1)])
            {
                assert!(
                    (a.re - b.re).abs() <= 256 as $r * <$r>::EPSILON
                        && (a.im - b.im).abs() <= 256 as $r * <$r>::EPSILON,
                    "{a:?} vs {b:?}"
                );
            }
            drop(observed);
            drop(result);
            drop(right);
            drop(factors);
            drop(source);
        }};
    }
    check!(f32);
    check!(f64);
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
#[ignore = "requires explicit partitioned CUDA performance qualification"]
fn measure_cholesky_provider_costs() {
    if std::env::var_os("STAGED_CUDA_MEASURE").is_none() {
        return;
    }
    let context = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    let n = 256usize;
    macro_rules! check {
        ($r:ty) => {{
            let axes: Arc<[Axis]> =
                Arc::from([Axis::with_length(n).unwrap(), Axis::with_length(n).unwrap()]);
            let mut values = vec![0 as $r; n * n];
            for row in 0..n {
                values[row * n + row] = 4 as $r;
                if row + 1 < n {
                    values[row * n + row + 1] = 1 as $r;
                    values[(row + 1) * n + row] = 1 as $r;
                }
            }
            let source = input::fixed_width_values(values)
                .into_definition(axes)
                .unwrap()
                .prepare(&context)
                .unwrap()
                .compute
                .initialize()
                .unwrap();
            let output = source.metadata();
            let metadata = super::super::native::FactorMetadata {
                source: output.clone(),
                method: super::super::native::Method::Cholesky,
                maximum_iterations: 1000,
            };
            let cpu_metadata = metadata.clone();
            let cpu: crate::object::PreparedPrimitive = Box::new(move |scope, inputs| {
                Ok(
                    crate::preparation::runtime::ResidentStorage::from_run_snapshot(
                        super::super::native::factorize_selected(
                            scope,
                            inputs[0],
                            &cpu_metadata,
                            false,
                        )?,
                        n * n,
                    ),
                )
            });
            device::measure_providers(
                &context,
                &source,
                output.clone(),
                cpu,
                prepare(&output, std::slice::from_ref(&output), metadata)
                    .unwrap()
                    .unwrap(),
                1,
                "reusable Cholesky factor construction",
            );
            drop(source);
        }};
    }
    check!(f32);
    check!(f64);
    assert_eq!(context.resident_bytes(), 0);
}
