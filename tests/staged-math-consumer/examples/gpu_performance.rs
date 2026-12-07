//! Bounded public-API CPU/mixed/PiP comparison with actual placement inspection.
use physics_in_parallel::math::{Backend, Tensor as PipTensor, scalar::Scalar as PipScalar};
use staged_math::{
    MathematicalOperations, NewObject,
    domain::Real,
    execution::{ExecutionContext, ExecutionMode, ExecutionTarget},
    initialization, real,
    scalar::Representation,
    tensor::{Axis, Tensor},
};
use std::{hint::black_box, io::Write, time::Instant};

trait Element: Representation<Domain = Real> + PipScalar {
    fn quarter() -> Self;
}
impl Element for f32 {
    fn quarter() -> Self {
        0.25
    }
}
impl Element for f64 {
    fn quarter() -> Self {
        0.25
    }
}

#[inline(never)]
fn pip_initialize<R: Element>(length: usize, additions: usize) -> PipTensor<R> {
    let initial =
        PipTensor::from_values(&[length], Backend::Dense, vec![R::quarter(); length]).unwrap();
    let mut result = initial.add(&initial).unwrap();
    for _ in 1..additions {
        result = result.add(&initial).unwrap();
    }
    result
}
fn median(samples: &[f64]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}
fn measure<R: Element>(length: usize, additions: usize) {
    let cpu = ExecutionContext::cpu().unwrap();
    let mixed = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    let started = Instant::now();
    let mut initial = Tensor::declare([Axis::with_length(length)
        .and_then(|declared_axis| declared_axis.with_name("entry"))
        .unwrap()])
    .unwrap()
    .with_representation::<R>()
    .unwrap();
    initial
        .with_initializer(initialization::constant(real!(0.25)))
        .unwrap();
    let mut result = initial.clone();
    for _ in 0..additions {
        result = (&result)
            .tensor_addition(&initial)
            .write_result_to(NewObject)
            .unwrap();
    }
    let construction_ns = started.elapsed().as_nanos();
    let started = Instant::now();
    let cpu_plan = result.prepare(&cpu).unwrap();
    let cpu_preparation_ns = started.elapsed().as_nanos();
    let started = Instant::now();
    let mixed_plan = result.prepare(&mixed).unwrap();
    let mixed_preparation_ns = started.elapsed().as_nanos();
    let target = mixed_plan.binding_report().placements[0].target;
    assert_eq!(
        target,
        if length == 8_388_608 {
            ExecutionTarget::Gpu
        } else {
            ExecutionTarget::Cpu
        }
    );
    assert_eq!(cpu.resident_bytes(), 0);
    assert_eq!(mixed.resident_bytes(), 0);
    let reference = pip_initialize::<R>(length, additions);
    let expected = reference.get(&[0]).unwrap();
    let started = Instant::now();
    let cpu_state = cpu_plan.instantiate().unwrap();
    let cpu_first_ns = started.elapsed().as_nanos();
    let started = Instant::now();
    let cpu_observed = cpu_state.observe().unwrap();
    let cpu_observation_ns = started.elapsed().as_nanos();
    assert!(
        cpu_observed
            .native_values::<R>()
            .unwrap()
            .iter()
            .all(|value| *value == expected)
    );
    drop((cpu_state, cpu_observed, reference));
    let started = Instant::now();
    let mixed_state = mixed_plan.instantiate().unwrap();
    let mixed_first_ns = started.elapsed().as_nanos();
    let resident = mixed.report();
    let device = resident.gpu.as_ref().unwrap().to_string();
    let started = Instant::now();
    let mixed_observed = mixed_state.observe().unwrap();
    let mixed_observation_ns = started.elapsed().as_nanos();
    assert!(
        mixed_observed
            .native_values::<R>()
            .unwrap()
            .iter()
            .all(|value| *value == expected)
    );
    drop((mixed_state, mixed_observed));
    assert_eq!(cpu.resident_bytes(), 0);
    assert_eq!(mixed.resident_bytes(), 0);
    let time_variant = |variant, repetitions| {
        let started = Instant::now();
        for _ in 0..repetitions {
            match variant {
                0 => drop(black_box(pip_initialize::<R>(
                    black_box(length),
                    black_box(additions),
                ))),
                1 => drop(black_box(black_box(&cpu_plan).instantiate().unwrap())),
                2 => drop(black_box(black_box(&mixed_plan).instantiate().unwrap())),
                _ => unreachable!(),
            }
        }
        started.elapsed().as_secs_f64() * 1e9
    };
    let mut repetitions = 1_usize;
    while (0..3)
        .map(|variant| time_variant(variant, repetitions))
        .fold(f64::INFINITY, f64::min)
        < 5_000_000.0
    {
        repetitions = repetitions.checked_mul(2).unwrap();
    }
    let mut samples = [Vec::new(), Vec::new(), Vec::new()];
    for trial in 0..9 {
        for offset in 0..3 {
            let variant = (trial + offset) % 3;
            samples[variant].push(time_variant(variant, repetitions) / repetitions as f64);
        }
    }
    let warm_ns = samples.each_ref().map(|sample| median(sample));
    let pip_budget_pass = warm_ns[1..]
        .iter()
        .all(|value| *value <= warm_ns[0] * 1.20 + 2000.0);
    let selection_budget_pass = warm_ns[2] <= warm_ns[1] * 1.10 + 500.0;
    println!(
        "{{\"representation\":\"{}\",\"length\":{length},\"steps\":{additions},\"target\":\"{target:?}\",\"device\":\"{device}\",\"repetitions\":{repetitions},\"construction_ns\":{construction_ns},\"cpu_preparation_ns\":{cpu_preparation_ns},\"mixed_preparation_ns\":{mixed_preparation_ns},\"cpu_first_ns\":{cpu_first_ns},\"mixed_first_ns\":{mixed_first_ns},\"cpu_observation_ns\":{cpu_observation_ns},\"mixed_observation_ns\":{mixed_observation_ns},\"cpu_resident_bytes\":{},\"gpu_resident_bytes\":{},\"warm_ns\":{warm_ns:?},\"pip_budget_pass\":{pip_budget_pass},\"selection_budget_pass\":{selection_budget_pass},\"samples\":{samples:?}}}",
        std::any::type_name::<R>(),
        resident.cpu_resident_bytes,
        resident.gpu_resident_bytes
    );
    std::io::stdout().flush().unwrap();
}
fn main() {
    physics_in_parallel::threading::set_max_threads(Some(1)).unwrap();
    for (length, steps) in [(1, 1), (4096, 16), (1_048_576, 64), (8_388_608, 96)] {
        measure::<f32>(length, steps);
        measure::<f64>(length, steps);
    }
}
