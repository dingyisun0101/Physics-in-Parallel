//! Real-device tests; synthetic placement isolates kernels from cost estimates.
use super::real;
use crate::{
    domain::Axis,
    input,
    object::ObjectDefinition,
    preparation::{collector::CapturedObject, graph},
};
use staged_compute::{
    Definition, ExecutionContext, ExecutionMode, ExecutionProfile, ExecutionTarget,
    ImplementationEstimate,
};
use std::{sync::Arc, time::Duration};

/// Synthetic preference isolates kernel correctness from placement performance.
fn force_gpu() -> ExecutionProfile {
    ExecutionProfile::Portable(ImplementationEstimate {
        cpu: Duration::from_secs(10),
        gpu: Duration::from_millis(1),
        gpu_memory_bytes: 4096,
        formats: vec![],
        provenance:
            "kernel qualification only: synthetic GPU preference, not a performance estimate".into(),
    })
}
#[test]
#[ignore = "requires real CUDA; run explicit CUDA qualification"]
fn device_addition_and_ordered_reduction_preserve_precision_and_fail_closed() {
    let context = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    macro_rules! check {
        ($kind:ty) => {{
            // Cancellation exposes reassociation; smallest subnormals expose FTZ.
            let source = input::fixed_width_values(vec![
                1e20 as $kind,
                1 as $kind,
                -1e20 as $kind,
                <$kind>::from_bits(1),
            ])
            .into_definition(Arc::from([Axis::with_length(4)
                .and_then(|declared_axis| declared_axis.with_name("entry"))
                .unwrap()]))
            .unwrap();
            for definition in [source.addition(&source).unwrap(), source.sum()] {
                let graph = graph::bind(&[CapturedObject::new(definition)]).unwrap();
                let load = real::input(
                    &graph.components[0].instructions,
                    graph.metadata[0].clone(),
                    &context,
                )
                .unwrap()
                .unwrap()
                .with_execution(force_gpu());
                let plan = Definition::input(load).prepare(&context).unwrap();
                assert_eq!(plan.placement_report().target, ExecutionTarget::Gpu);
                for _ in 0..2 {
                    let state = plan.initialize().unwrap();
                    let observed = state.observe().unwrap();
                    let values = observed.values.native_values::<$kind>().unwrap();
                    if values.len() == 4 {
                        assert_eq!(values[3].to_bits(), 2);
                    } else {
                        assert_eq!(values[0].to_bits(), 1);
                    }
                    drop(state);
                    assert_eq!(context.resident_bytes(), 0);
                }
            }
            let maximum = input::fixed_width_values(vec![<$kind>::MAX])
                .into_definition(Arc::from([Axis::with_integer_indices(-2..=-2)
                    .and_then(|declared_axis| declared_axis.with_name("entry"))
                    .unwrap()]))
                .unwrap();
            let overflow = maximum.addition(&maximum).unwrap();
            let graph = graph::bind(&[CapturedObject::new(overflow)]).unwrap();
            let load = real::input(
                &graph.components[0].instructions,
                graph.metadata[0].clone(),
                &context,
            )
            .unwrap()
            .unwrap()
            .with_execution(force_gpu());
            let plan = Definition::input(load).prepare(&context).unwrap();
            for _ in 0..2 {
                let error = plan.initialize().err().unwrap();
                assert!(error.to_string().contains("entry=-2"), "{error}");
                assert_eq!(context.resident_bytes(), 0);
            }
        }};
    }
    check!(f32);
    check!(f64);
    // Empty fold, literal filling and native nonfinite input have separate meanings.
    let empty = input::fixed_width_values(Vec::<f32>::new())
        .into_definition(Arc::from([Axis::with_length(0)
            .and_then(|declared_axis| declared_axis.with_name("entry"))
            .unwrap()]))
        .unwrap()
        .sum();
    let load_empty = graph::bind(&[CapturedObject::new(empty)]).unwrap();
    let load = real::input(
        &load_empty.components[0].instructions,
        load_empty.metadata[0].clone(),
        &context,
    )
    .unwrap()
    .unwrap()
    .with_execution(force_gpu());
    let state = Definition::input(load).initialize(&context).unwrap();
    assert_eq!(
        state
            .observe()
            .unwrap()
            .values
            .native_values::<f32>()
            .unwrap(),
        &[0.0]
    );
    drop(state);
    let literal = ObjectDefinition::<crate::domain::Real>::new(
        Arc::from([Axis::with_length(513)
            .and_then(|declared_axis| declared_axis.with_name("entry"))
            .unwrap()]),
        crate::object::ObjectExpression::Literal(Arc::from("0.25")),
    )
    .unwrap();
    let graph = graph::bind(&[CapturedObject::new(literal)]).unwrap();
    let load = real::input(
        &graph.components[0].instructions,
        graph.metadata[0].clone(),
        &context,
    )
    .unwrap()
    .unwrap()
    .with_execution(force_gpu());
    let state = Definition::input(load).initialize(&context).unwrap();
    assert_eq!(
        state
            .observe()
            .unwrap()
            .values
            .native_values::<f32>()
            .unwrap(),
        &[0.25; 513]
    );
    drop(state);
    assert_eq!(context.resident_bytes(), 0);
}

/// Many device intermediates fit a three-array budget, rather than growing with
/// the chain length. Empty, signed-zero, strided readback and invalid input cases
/// also exercise the common typed controller independently of placement costs.
#[test]
#[ignore = "requires real CUDA; run explicit CUDA qualification"]
fn device_lifetime_budget_views_and_invalid_inputs() {
    use crate::domain::Selection;
    let context = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .gpu_memory_limit_bytes(3 * 65_536 * 8 + 4096)
        .build()
        .unwrap();
    macro_rules! run {
        ($definition:expr) => {{
            let graph = graph::bind(&[CapturedObject::new($definition)]).unwrap();
            let load = real::input(
                &graph.components[0].instructions,
                graph.metadata[0].clone(),
                &context,
            )
            .unwrap()
            .unwrap()
            .with_execution(force_gpu());
            Definition::input(load).prepare(&context).unwrap()
        }};
    }
    let source = input::fixed_width_values(vec![0.25_f64; 65_536])
        .into_definition(Arc::from([Axis::with_length(65_536)
            .and_then(|declared_axis| declared_axis.with_name("entry"))
            .unwrap()]))
        .unwrap();
    let mut result = source.clone();
    for _ in 0..64 {
        result = result.addition(&source).unwrap();
    }
    let plan = run!(result);
    let state = plan.initialize().unwrap();
    assert_eq!(context.report().gpu_resident_bytes, 65_536 * 8);
    assert_eq!(
        state
            .observe()
            .unwrap()
            .values
            .native_values::<f64>()
            .unwrap(),
        &vec![16.25; 65_536]
    );
    drop(state);
    assert_eq!(context.resident_bytes(), 0);
    let matrix = input::fixed_width_values(vec![1_f32, 2., 3., 4., 5., 6.])
        .into_definition(Arc::from([
            Axis::with_integer_indices(-1..=0)
                .and_then(|declared_axis| declared_axis.with_name("row"))
                .unwrap(),
            Axis::with_labels(["x", "y", "z"])
                .and_then(|declared_axis| declared_axis.with_name("component"))
                .unwrap(),
        ]))
        .unwrap();
    let view = matrix
        .view(Selection::new().fix_index("component", "y").unwrap())
        .unwrap();
    let state = run!(view).initialize().unwrap();
    assert_eq!(
        state
            .observe()
            .unwrap()
            .values
            .native_values::<f32>()
            .unwrap(),
        &[2., 5.]
    );
    drop(state);
    let negative_zero = input::fixed_width_value(-0.0_f32)
        .into_definition(Arc::from([]))
        .unwrap();
    let state = run!(negative_zero.addition(&negative_zero).unwrap())
        .initialize()
        .unwrap();
    assert_eq!(
        state
            .observe()
            .unwrap()
            .values
            .native_values::<f32>()
            .unwrap()[0]
            .to_bits(),
        (-0.0_f32).to_bits()
    );
    drop(state);
    let invalid = input::fixed_width_value(f32::NAN)
        .into_definition(Arc::from([]))
        .unwrap();
    assert!(run!(invalid).initialize().is_err());
    let partial_overflow = input::fixed_width_values(vec![f64::MAX, f64::MAX, -f64::MAX])
        .into_definition(Arc::from([Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("entry"))
            .unwrap()]))
        .unwrap()
        .sum();
    let error = run!(partial_overflow).initialize().err().unwrap();
    assert!(error.to_string().contains("entry=2"), "{error}");
    assert_eq!(context.resident_bytes(), 0);
}
