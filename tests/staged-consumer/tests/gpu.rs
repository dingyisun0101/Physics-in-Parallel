//! External-consumer GPU acceptance; synthetic estimates exercise the planner,
//! while real kernels and transfers establish numerical correctness.
use staged_compute::{
    Bindings, Definition, ExecutionContext, ExecutionMode, ExecutionTarget, Host, Input,
};
use staged_consumer::{AddOne, Precision, SeriesTotal};
#[path = "support/gpu.rs"]
mod support;
use support::{QualifiedStep, QualifiedUpload, estimate, mixed};

#[test]
fn both_precisions_run_real_gpu_transitions_and_scalar_observations() {
    for precision in [Precision::F32, Precision::F64] {
        let context = mixed();
        let values = (0..129).map(f64::from).collect::<Vec<_>>();
        let bytes = values.len() * if precision == Precision::F32 { 4 } else { 8 };
        let profile = estimate(precision, bytes, true);
        let definition = Definition::input(Input::owned(Host::new(values.clone())))
            .then(QualifiedUpload {
                len: values.len(),
                profile: profile.clone(),
            })
            .with_transition(QualifiedStep {
                profile,
                edit_first: None,
            });
        let prepared = definition
            .prepare_with(&context, Bindings::new().with(precision))
            .unwrap();
        assert_eq!(prepared.placement_report().target, ExecutionTarget::Gpu);
        assert_eq!(context.resident_bytes(), 0);
        let mut instance = prepared.initialize().unwrap();
        for _ in 0..7 {
            instance.execute().unwrap();
        }
        assert_eq!(instance.binding::<Precision>(), Some(&precision));
        let before = context.report().transfers.download_bytes;
        assert_eq!(
            instance.observe_with(SeriesTotal).unwrap(),
            values.iter().map(|value| value + 7.0).sum::<f64>()
        );
        assert_eq!(
            context.report().transfers.download_bytes - before,
            if precision == Precision::F32 { 4 } else { 8 }
        );
        assert_eq!(
            instance.observe().unwrap(),
            values.iter().map(|value| value + 7.0).collect::<Vec<_>>()
        );
        drop(instance);
        assert_eq!(context.resident_bytes(), 0);
    }
}

#[test]
fn repeated_cpu_edits_upload_only_the_changed_scalar() {
    let context = mixed();
    let profile = estimate(Precision::F32, 256, true);
    let definition = Definition::input(Input::owned(Host::new(vec![0.0; 64])))
        .then(QualifiedUpload {
            len: 64,
            profile: profile.clone(),
        })
        .with_transition(QualifiedStep {
            profile,
            edit_first: Some(40_f32.to_ne_bytes().to_vec()),
        });
    let mut instance = definition.initialize(&context).unwrap();
    assert_eq!(instance.placement_report().target, ExecutionTarget::Gpu);
    let before = context.report().transfers;
    for _ in 0..32 {
        instance.execute().unwrap();
    }
    let after = context.report().transfers;
    assert_eq!(after.upload_bytes - before.upload_bytes, 32 * 4);
    assert_eq!(after.download_bytes - before.download_bytes, 0);
    let values = instance.observe().unwrap();
    assert_eq!(values[0], 41.0);
    assert_eq!(&values[1..], &[32.0; 63]);
}

#[test]
fn small_unestimated_and_over_budget_groups_stay_on_cpu_before_filling() {
    let context = mixed();
    let definition =
        Definition::input(Input::owned(Host::new(vec![1.0, 2.0]))).then(QualifiedUpload {
            len: 2,
            profile: estimate(Precision::F32, 8, false),
        });
    let instance = definition.initialize(&context).unwrap();
    assert_eq!(instance.placement_report().target, ExecutionTarget::Cpu);
    assert_eq!(instance.observe().unwrap(), [1.0, 2.0]);
    assert_eq!(context.report().transfers.uploads, 0);

    let unestimated = Definition::input(Input::owned(Host::new(vec![1.0])))
        .then(QualifiedUpload {
            len: 1,
            profile: estimate(Precision::F32, 4, true),
        })
        .with_transition(AddOne);
    let prepared = unestimated.prepare(&context).unwrap();
    assert_eq!(prepared.placement_report().target, ExecutionTarget::Cpu);
    assert!(prepared.placement_report().reason.contains("unestimated"));

    let limited = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .gpu_memory_limit_bytes(4)
        .build()
        .unwrap();
    let oversized =
        Definition::input(Input::owned(Host::new(vec![1.0, 2.0]))).then(QualifiedUpload {
            len: 2,
            profile: estimate(Precision::F32, 8, true),
        });
    let prepared = oversized.prepare(&limited).unwrap();
    assert_eq!(prepared.placement_report().target, ExecutionTarget::Cpu);
    assert!(prepared.placement_report().reason.contains("budget"));
    assert_eq!(limited.resident_bytes(), 0);
}

#[test]
fn host_only_observation_receives_coherent_cpu_inputs_automatically() {
    struct HostTotal;
    impl staged_compute::Observation<staged_consumer::Series> for HostTotal {
        type Output = f64;
        fn observe(
            &self,
            scope: &staged_compute::KernelContext<'_>,
            series: &staged_consumer::Series,
        ) -> staged_compute::Result<f64> {
            assert_eq!(scope.target(), ExecutionTarget::Cpu);
            staged_compute::Observation::observe(&SeriesTotal, scope, series)
        }
    }
    let context = mixed();
    let profile = estimate(Precision::F32, 16, true);
    let mut instance = Definition::input(Input::owned(Host::new(vec![1.0, 2.0, 3.0, 4.0])))
        .then(QualifiedUpload {
            len: 4,
            profile: profile.clone(),
        })
        .with_transition(QualifiedStep {
            profile,
            edit_first: None,
        })
        .initialize(&context)
        .unwrap();
    instance.execute().unwrap();
    let before = context.report().transfers.download_bytes;
    assert_eq!(instance.observe_with(HostTotal).unwrap(), 14.0);
    assert_eq!(context.report().transfers.download_bytes - before, 16);
    assert_eq!(instance.placement_report().target, ExecutionTarget::Gpu);
}
