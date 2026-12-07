//! Public API tests: placement is automatic and no CubeCL API is imported.
#![cfg(feature = "cuda")]
use staged_math::{
    MathematicalOperations, NewObject,
    execution::{ExecutionContext, ExecutionMode, ExecutionTarget, ObjectCollection},
    initialization, integer, real,
    scalar::IntegerBounds,
    tensor::{Axis, Matrix, Selection},
};

#[test]
fn cpu_mode_with_cuda_compiled_never_initializes_a_gpu() {
    let context = ExecutionContext::cpu().unwrap();
    assert!(context.report().gpu.is_none());
    let mut value = staged_math::scalar::Scalar::declare().unwrap();
    value.with_initializer(real!(0.25)).unwrap();
    let prepared = value.prepare(&context).unwrap();
    assert_eq!(
        prepared.binding_report().placements[0].target,
        ExecutionTarget::Cpu
    );
    assert_eq!(
        prepared
            .instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        0.25
    );
    assert_eq!(context.report().transfers.uploads, 0);
}

#[test]
#[ignore = "requires real CUDA; run explicit GPU qualification"]
fn automatic_mixed_components_keep_bindings_storage_and_observation_coherent() {
    let context = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    macro_rules! check {
        ($kind:ty) => {{
            let mut initial = Matrix::declare(
                Axis::with_length(2)
                    .and_then(|declared_axis| declared_axis.with_name("row"))
                    .unwrap(),
                Axis::with_length(4_194_304)
                    .and_then(|declared_axis| declared_axis.with_name("column"))
                    .unwrap(),
            )
            .unwrap();
            initial
                .with_initializer(initialization::constant(
                    {
                        let mut scalar_literal = staged_math::scalar::Scalar::declare().unwrap();
                        scalar_literal.with_initializer(real!(0.25)).unwrap();
                        scalar_literal
                    }
                    .with_representation::<$kind>()
                    .unwrap(),
                ))
                .unwrap();
            let mut calculated = initial.clone();
            for _ in 0..96 {
                calculated = (&calculated)
                    .tensor_addition(&initial)
                    .write_result_to(NewObject)
                    .unwrap();
            }
            let first = Selection::new()
                .fix_index("row", 1)
                .unwrap()
                .fix_index("column", 1)
                .unwrap();
            let initial_entry = initial.view(first.clone()).unwrap();
            let calculated_entry = calculated.view(first).unwrap();
            let mut count = staged_math::scalar::Scalar::declare().unwrap();
            count.with_initializer(integer!(7)).unwrap();
            let count = count
                .with_integer_bounds(IntegerBounds::inclusive(0..=100).unwrap())
                .unwrap();
            let mut independent_factor = staged_math::scalar::Scalar::declare().unwrap();
            independent_factor.with_initializer(real!(2.0)).unwrap();
            let independent_product = (&independent_factor)
                .scalar_multiplication(real!(3.0))
                .write_result_to(NewObject)
                .unwrap();
            let mut progression = staged_math::tensor::Vector::declare(
                Axis::with_labels(["start", "middle", "end"])
                    .and_then(|declared_axis| declared_axis.with_name("term"))
                    .unwrap(),
            )
            .unwrap();
            progression
                .with_initializer(
                    initialization::arithmetic_progression()
                        .first_term(
                            {
                                let mut scalar_literal =
                                    staged_math::scalar::Scalar::declare().unwrap();
                                scalar_literal.with_initializer(real!(2)).unwrap();
                                scalar_literal
                            }
                            .with_representation::<$kind>()
                            .unwrap(),
                        )
                        .common_difference(real!(0.5)),
                )
                .unwrap();
            #[cfg(feature = "sparse")]
            let mut sparse_temperature =
                staged_math::tensor::Tensor::declare([Axis::with_length(3)
                    .and_then(|declared_axis| declared_axis.with_name("site"))
                    .unwrap()])
                .unwrap()
                .with_representation::<$kind>()
                .unwrap();
            #[cfg(feature = "sparse")]
            sparse_temperature
                .with_initializer(vec![(vec![2.into()], 1.5 as $kind)])
                .unwrap();
            let definitions = ObjectCollection::new()
                .include(&calculated_entry)
                .include(&initial_entry)
                .include(&count)
                .include(&independent_product)
                .include(&progression);
            #[cfg(feature = "sparse")]
            let definitions = definitions.include(&sparse_temperature);
            let prepared = definitions.prepare(&context).unwrap();
            let report = prepared.binding_report();
            assert_eq!(
                report.placements.len(),
                4 + usize::from(cfg!(feature = "sparse"))
            );
            assert_eq!(report.placements[0].target, ExecutionTarget::Gpu);
            assert_eq!(report.placements[1].target, ExecutionTarget::Cpu);
            assert_eq!(report.placements[2].target, ExecutionTarget::Cpu);
            assert_eq!(report.placements[3].target, ExecutionTarget::Cpu);
            #[cfg(feature = "sparse")]
            assert_eq!(report.placements[4].target, ExecutionTarget::Cpu);
            assert_eq!(
                prepared.representation_of(&calculated_entry).unwrap(),
                std::any::type_name::<$kind>()
            );
            assert_eq!(prepared.representation_of(&count).unwrap(), "u8");
            assert_eq!(context.resident_bytes(), 0);
            let first_state = prepared.instantiate().unwrap();
            let second_state = prepared.instantiate().unwrap();
            assert_eq!(
                context.report().gpu_resident_bytes,
                4 * 8_388_608 * size_of::<$kind>()
            );
            assert_eq!(
                context.report().cpu_resident_bytes,
                2 * (size_of::<u8>()
                    + size_of::<f32>()
                    + 3 * size_of::<$kind>()
                    + if cfg!(feature = "sparse") {
                        size_of::<(usize, $kind)>()
                    } else {
                        0
                    })
            );
            assert_eq!(
                first_state
                    .observe(&independent_product)
                    .unwrap()
                    .native_value::<f32>()
                    .unwrap(),
                6.0
            );
            let before = context.report().transfers.download_bytes;
            assert_eq!(
                first_state
                    .observe(&progression)
                    .unwrap()
                    .native_values::<$kind>()
                    .unwrap(),
                &[2 as $kind, 2.5 as $kind, 3 as $kind]
            );
            assert_eq!(context.report().transfers.download_bytes, before);
            #[cfg(feature = "sparse")]
            {
                let before = context.report().transfers.download_bytes;
                let observed = first_state.observe(&sparse_temperature).unwrap();
                assert_eq!(observed.storage(), staged_math::tensor::Storage::Sparse);
                assert_eq!(
                    observed.native_values::<$kind>().unwrap(),
                    &[0 as $kind, 1.5 as $kind, 0 as $kind]
                );
                assert_eq!(context.report().transfers.download_bytes, before);
            }
            let before = context.report().transfers.download_bytes;
            assert_eq!(
                first_state
                    .observe(&calculated_entry)
                    .unwrap()
                    .native_values::<$kind>()
                    .unwrap(),
                &[24.25]
            );
            let after = context.report().transfers.download_bytes;
            assert_eq!(after - before, size_of::<$kind>() as u64);
            assert_eq!(
                first_state
                    .observe(&calculated_entry)
                    .unwrap()
                    .native_values::<$kind>()
                    .unwrap(),
                &[24.25]
            );
            assert_eq!(context.report().transfers.download_bytes, after);
            assert_eq!(
                second_state
                    .observe(&initial_entry)
                    .unwrap()
                    .native_values::<$kind>()
                    .unwrap(),
                &[0.25]
            );
            assert_eq!(
                first_state
                    .observe(&count)
                    .unwrap()
                    .native_value::<u8>()
                    .unwrap(),
                7
            );
            drop((first_state, second_state));
            assert_eq!(context.resident_bytes(), 0);
            let mut invalid = staged_math::scalar::Scalar::declare()
                .unwrap()
                .with_representation::<f32>()
                .unwrap();
            invalid.with_initializer(f32::NAN).unwrap();
            let failing = ObjectCollection::new()
                .include(&calculated_entry)
                .include(&invalid)
                .prepare(&context)
                .unwrap();
            assert_eq!(
                failing.binding_report().placements[0].target,
                ExecutionTarget::Gpu
            );
            assert_eq!(
                failing.instantiate().err().unwrap().kind(),
                staged_math::ErrorKind::NonFinite
            );
            assert_eq!(context.resident_bytes(), 0);
            let limited = ExecutionContext::builder()
                .mode(ExecutionMode::Mixed)
                .require_gpu()
                .gpu_memory_limit_bytes(1024)
                .build()
                .unwrap();
            let limited_plan = definitions.prepare(&limited).unwrap();
            assert!(
                limited_plan
                    .binding_report()
                    .placements
                    .iter()
                    .all(|placement| placement.target == ExecutionTarget::Cpu)
            );
            assert_eq!(limited.resident_bytes(), 0);
        }};
    }
    check!(f32);
    check!(f64);
}

#[test]
#[ignore = "requires real CUDA; run explicit GPU qualification"]
fn gpu_resident_ready_writes_and_native_operations_remain_coherent() {
    use staged_math::{ErrorKind, ThisObject};
    let context = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    macro_rules! check {
        ($native:ty) => {{
            let mut initial = Matrix::declare(
                Axis::with_length(2)
                    .and_then(|declared_axis| declared_axis.with_name("row"))
                    .unwrap(),
                Axis::with_length(4_194_304)
                    .and_then(|declared_axis| declared_axis.with_name("column"))
                    .unwrap(),
            )
            .unwrap();
            initial
                .with_initializer(initialization::constant(
                    {
                        let mut scalar_literal = staged_math::scalar::Scalar::declare().unwrap();
                        scalar_literal.with_initializer(real!(0.25)).unwrap();
                        scalar_literal
                    }
                    .with_representation::<$native>()
                    .unwrap(),
                ))
                .unwrap();
            let mut calculation = initial.clone();
            for _ in 0..96 {
                calculation = (&calculation)
                    .tensor_addition(&initial)
                    .write_result_to(NewObject)
                    .unwrap();
            }
            let prepared = calculation.prepare(&context).unwrap();
            assert_eq!(
                prepared.binding_report().placements[0].target,
                ExecutionTarget::Gpu
            );
            let mut state = prepared.instantiate().unwrap();
            let selected = Selection::new()
                .fix_index("row", 1)
                .unwrap()
                .select_range("column", 2..=3)
                .unwrap();
            state
                .view_mut(selected.clone())
                .unwrap()
                .write_native_values(&[3 as $native, 4 as $native])
                .unwrap();
            assert_eq!(
                state
                    .view(selected.clone())
                    .unwrap()
                    .observe()
                    .unwrap()
                    .native_values::<$native>()
                    .unwrap(),
                &[3 as $native, 4 as $native]
            );
            assert_eq!(
                state
                    .view_mut(selected.clone())
                    .unwrap()
                    .write_native_values(&[<$native>::NAN, 0 as $native])
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::NonFinite
            );
            assert_eq!(
                state
                    .view(selected.clone())
                    .unwrap()
                    .observe()
                    .unwrap()
                    .native_values::<$native>()
                    .unwrap(),
                &[3 as $native, 4 as $native]
            );
            let first = Selection::new()
                .fix_index("row", 1)
                .unwrap()
                .fix_index("column", 1)
                .unwrap();
            assert_eq!(
                state
                    .view(first)
                    .unwrap()
                    .observe()
                    .unwrap()
                    .native_values::<$native>()
                    .unwrap(),
                &[24.25 as $native]
            );
            let source = state.try_clone().unwrap();
            (&mut state)
                .hadamard_product(&source)
                .write_result_to(ThisObject)
                .unwrap();
            assert_eq!(
                state
                    .view(selected.clone())
                    .unwrap()
                    .observe()
                    .unwrap()
                    .native_values::<$native>()
                    .unwrap(),
                &[9 as $native, 16 as $native]
            );
            assert_eq!(
                source
                    .view(selected)
                    .unwrap()
                    .observe()
                    .unwrap()
                    .native_values::<$native>()
                    .unwrap(),
                &[3 as $native, 4 as $native]
            );
            let encoded = state
                .view(
                    Selection::new()
                        .fix_index("row", 1)
                        .unwrap()
                        .select_range("column", 2..=3)
                        .unwrap(),
                )
                .unwrap()
                .observe()
                .unwrap()
                .encoded_object()
                .unwrap();
            let restored = (|| -> staged_math::Result<staged_math::tensor::Tensor> {
                let source = &encoded;
                let mut declaration = staged_math::tensor::Tensor::declare(source.axes().to_vec())?;
                declaration.with_initializer(source.clone())?;
                Ok(declaration)
            })()
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
            assert_eq!(restored.axes(), encoded.axes());
            assert_eq!(
                restored
                    .observe()
                    .unwrap()
                    .native_values::<$native>()
                    .unwrap(),
                &[9 as $native, 16 as $native]
            );
            let strided = Selection::new()
                .fix_index("row", 1)
                .unwrap()
                .select_progression("column", 3, -2, 2)
                .unwrap();
            assert_eq!(
                state
                    .view(strided.clone())
                    .unwrap()
                    .observe()
                    .unwrap()
                    .native_values::<$native>()
                    .unwrap(),
                &[16 as $native, 588.0625 as $native]
            );
            state
                .view_mut(strided.clone())
                .unwrap()
                .write_native_values(&[7 as $native, 5 as $native])
                .unwrap();
            let encoded_strided = state
                .view(strided)
                .unwrap()
                .observe()
                .unwrap()
                .encoded_object()
                .unwrap();
            let restored_strided = (|| -> staged_math::Result<staged_math::tensor::Tensor> {
                let source = &encoded_strided;
                let mut declaration = staged_math::tensor::Tensor::declare(source.axes().to_vec())?;
                declaration.with_initializer(source.clone())?;
                Ok(declaration)
            })()
            .unwrap()
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
            assert_eq!(restored_strided.axes(), encoded_strided.axes());
            assert_eq!(
                restored_strided
                    .observe()
                    .unwrap()
                    .native_values::<$native>()
                    .unwrap(),
                &[7 as $native, 5 as $native]
            );
            assert_eq!(
                state
                    .observe_element(1, 3)
                    .unwrap()
                    .native_value::<$native>()
                    .unwrap(),
                7 as $native
            );
            state.write_native_element(1, 3, 6 as $native).unwrap();
            assert_eq!(
                state
                    .observe_element(1, 3)
                    .unwrap()
                    .native_value::<$native>()
                    .unwrap(),
                6 as $native
            );
            {
                let mut fill_value = staged_math::scalar::Scalar::declare()
                    .unwrap()
                    .with_representation::<$native>()
                    .unwrap();
                fill_value.with_initializer(2 as $native).unwrap();
                let fill_value = fill_value
                    .prepare(&context)
                    .and_then(|prepared| prepared.instantiate())
                    .unwrap();
                let region = Selection::new()
                    .fix_index("row", 1)
                    .unwrap()
                    .select_range("column", 2..=3)
                    .unwrap();
                (&mut state.view_mut(region.clone()).unwrap())
                    .constant_assignment(&fill_value)
                    .write_result_to(ThisObject)
                    .unwrap();
                assert_eq!(
                    state
                        .view(region.clone())
                        .unwrap()
                        .observe()
                        .unwrap()
                        .native_values::<$native>()
                        .unwrap(),
                    &[2 as $native, 2 as $native]
                );
                let mut scales = staged_math::tensor::Tensor::declare([])
                    .unwrap()
                    .with_representation::<$native>()
                    .unwrap();
                scales.with_initializer(vec![3 as $native]).unwrap();
                let scales = scales
                    .prepare(&context)
                    .and_then(|prepared| prepared.instantiate())
                    .unwrap();
                (&mut state.view_mut(region.clone()).unwrap())
                    .axis_scalar_multiplication("column", &scales)
                    .write_result_to(ThisObject)
                    .unwrap();
                assert_eq!(
                    state
                        .view(region)
                        .unwrap()
                        .observe()
                        .unwrap()
                        .native_values::<$native>()
                        .unwrap(),
                    &[6 as $native, 6 as $native]
                );
                assert_eq!(
                    state
                        .observe_element(1, 1)
                        .unwrap()
                        .native_value::<$native>()
                        .unwrap(),
                    5 as $native
                );
            }
            drop((state, source, restored, restored_strided));
            assert_eq!(context.resident_bytes(), 0);
        }};
    }
    check!(f32);
    check!(f64);
}
