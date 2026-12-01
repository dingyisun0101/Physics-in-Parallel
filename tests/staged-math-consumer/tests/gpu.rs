//! Public API tests: placement is automatic and no CubeCL API is imported.
#![cfg(feature = "cuda")]
use staged_math::{
    NewObject, WriteResultTo,
    domain::Real,
    execution::{ExecutionContext, ExecutionMode, ExecutionTarget, ObjectCollection},
    initialization, integer, real,
    scalar::IntegerBounds,
    tensor::{Axis, Matrix, Selection},
};

#[test]
fn cpu_mode_with_cuda_compiled_never_initializes_a_gpu() {
    let context = ExecutionContext::cpu().unwrap();
    assert!(context.report().gpu.is_none());
    let value = real!(0.25);
    let prepared = value.prepare(&context).unwrap();
    assert_eq!(
        prepared.binding_report().placements[0].target,
        ExecutionTarget::Cpu
    );
    assert_eq!(
        prepared
            .initialize()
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
            let initial = Matrix::<Real>::from_initializer(
                Axis::with_length("row", 2).unwrap(),
                Axis::with_length("column", 4_194_304).unwrap(),
                initialization::constant(real!(0.25).with_representation::<$kind>().unwrap()),
            )
            .unwrap();
            let mut calculated = initial.clone();
            for _ in 0..96 {
                calculated = (&calculated)
                    .write_result_to(NewObject)
                    .tensor_addition(&initial)
                    .unwrap();
            }
            let first = Selection::new()
                .fix_index("row", 1)
                .unwrap()
                .fix_index("column", 1)
                .unwrap();
            let initial_entry = initial.view(first.clone()).unwrap();
            let calculated_entry = calculated.view(first).unwrap();
            let count = integer!(7)
                .with_integer_bounds(IntegerBounds::inclusive(0..=100).unwrap())
                .unwrap();
            let definitions = ObjectCollection::new()
                .include(&calculated_entry)
                .include(&initial_entry)
                .include(&count);
            let prepared = definitions.prepare(&context).unwrap();
            let report = prepared.binding_report();
            assert_eq!(report.placements.len(), 2);
            assert_eq!(report.placements[0].target, ExecutionTarget::Gpu);
            assert_eq!(report.placements[1].target, ExecutionTarget::Cpu);
            assert_eq!(
                prepared.representation_of(&calculated_entry).unwrap(),
                std::any::type_name::<$kind>()
            );
            assert_eq!(prepared.representation_of(&count).unwrap(), "u8");
            assert_eq!(context.resident_bytes(), 0);
            let first_state = prepared.initialize().unwrap();
            let second_state = prepared.initialize().unwrap();
            assert_eq!(
                context.report().gpu_resident_bytes,
                4 * 8_388_608 * size_of::<$kind>()
            );
            assert_eq!(context.report().cpu_resident_bytes, 2);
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
            let invalid = staged_math::scalar::Scalar::from_initializer(
                staged_math::input::native_value(f32::NAN),
            )
            .unwrap();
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
                failing.initialize().err().unwrap().kind(),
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
