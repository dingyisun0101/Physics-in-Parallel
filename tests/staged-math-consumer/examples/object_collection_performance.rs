//! Compare joint preparation with independent owners and equivalent PiP work.
#[path = "support/context.rs"]
mod benchmark_context;
use physics_in_parallel::math::{Backend, Tensor as PipTensor, scalar::Scalar as PipScalar};
use staged_math::{
    NewObject, WriteResultTo,
    domain::Real,
    execution::{CpuResources, ObjectCollection},
    input, integer,
    scalar::{IntegerBounds, Representation, Scalar, ScalarArithmetic},
    tensor::{Axis, Tensor},
};
use std::{hint::black_box, io::Write, time::Instant};

trait Element: Representation<Domain = Real> + ScalarArithmetic + PipScalar {
    fn sample(index: usize) -> Self;
}
macro_rules! real { ($($kind:ty),*) => {$(impl Element for $kind {
    fn sample(index: usize) -> Self { (index % 2) as Self }
})*}; }
real!(f32, f64);

#[inline(never)]
fn pip_initialize<R: Element>(source: &[R], steps: usize) -> (PipTensor<R>, u8, bool) {
    let source = PipTensor::from_values(&[source.len()], Backend::Dense, source.to_vec()).unwrap();
    let mut result = source.add(&source).unwrap();
    for _ in 1..steps {
        result = result.add(&source).unwrap();
    }
    (result, 7, true)
}
fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}
fn measure<R: Element>(length: usize, steps: usize) {
    let source: Vec<_> = (0..length).map(R::sample).collect();
    let context = benchmark_context::with_resources(
        CpuResources::process()
            .unwrap()
            .with_memory_limit(3 * length * std::mem::size_of::<R>() + 2),
    );
    let started = Instant::now();
    let mut initial = Tensor::declare([Axis::with_length(length)
        .and_then(|declared_axis| declared_axis.with_name("sample"))
        .unwrap()])
    .unwrap();
    initial
        .with_initializer(input::native_values(source.clone()))
        .unwrap();
    let mut values = initial.clone();
    for _ in 0..steps {
        values = (&values)
            .write_result_to(NewObject)
            .tensor_addition(&initial)
            .unwrap();
    }
    let mut count = staged_math::scalar::Scalar::declare().unwrap();
    count.with_initializer(integer!(7)).unwrap();
    let count = count
        .with_integer_bounds(IntegerBounds::inclusive(0..=100).unwrap())
        .unwrap();
    let mut active = Scalar::declare().unwrap();
    active.with_initializer(input::native_value(true)).unwrap();
    let definitions = ObjectCollection::new()
        .include(&values)
        .include(&count)
        .include(&active);
    let construction_ns = started.elapsed().as_nanos();
    let started = Instant::now();
    let independent_values = values.prepare(&context).unwrap();
    let independent_count = count.prepare(&context).unwrap();
    let independent_active = active.prepare(&context).unwrap();
    let independent_preparation_ns = started.elapsed().as_nanos();
    let started = Instant::now();
    let prepared = definitions.prepare(&context).unwrap();
    let collection_preparation_ns = started.elapsed().as_nanos();
    assert_eq!(
        prepared.representation_of(&values).unwrap(),
        std::any::type_name::<R>()
    );
    assert_eq!(prepared.representation_of(&count).unwrap(), "u8");
    assert_eq!(prepared.representation_of(&active).unwrap(), "bool");
    assert_eq!(context.resident_bytes(), 0);
    let reference = pip_initialize(&source, steps);
    let expected: Vec<_> = reference.0.values().collect();
    let started = Instant::now();
    let state = prepared.materialize().unwrap();
    let first_collection_ns = started.elapsed().as_nanos();
    let started = Instant::now();
    let observed = state.observe(&values).unwrap();
    let observation_ns = started.elapsed().as_nanos();
    assert_eq!(observed.native_values::<R>().unwrap(), expected);
    assert_eq!(
        state.observe(&count).unwrap().native_value::<u8>().unwrap(),
        reference.1
    );
    assert_eq!(
        state
            .observe(&active)
            .unwrap()
            .native_value::<bool>()
            .unwrap(),
        reference.2
    );
    assert_eq!(
        context.resident_bytes(),
        length * std::mem::size_of::<R>() + 2
    );
    drop((state, observed));
    let started = Instant::now();
    let independent = (
        independent_values.materialize().unwrap(),
        independent_count.materialize().unwrap(),
        independent_active.materialize().unwrap(),
    );
    let first_independent_ns = started.elapsed().as_nanos();
    assert_eq!(
        independent
            .0
            .observe()
            .unwrap()
            .native_values::<R>()
            .unwrap(),
        expected
    );
    assert_eq!(
        independent
            .1
            .observe()
            .unwrap()
            .native_value::<u8>()
            .unwrap(),
        reference.1
    );
    assert_eq!(
        independent
            .2
            .observe()
            .unwrap()
            .native_value::<bool>()
            .unwrap(),
        reference.2
    );
    drop((independent, reference, expected));
    assert_eq!(context.resident_bytes(), 0);
    let repetitions = 65_536_usize.div_ceil(length * steps).max(1);
    // Give every complete-call variant the same steady-state warm-up before
    // short timing windows. Otherwise a shared timing transition can straddle
    // different variants' median samples in the rotated nine-trial sequence.
    let warmup_started = Instant::now();
    while warmup_started.elapsed() < std::time::Duration::from_millis(20) {
        drop(black_box(pip_initialize(
            black_box(&source),
            black_box(steps),
        )));
        drop(black_box((
            black_box(&independent_values).materialize().unwrap(),
            black_box(&independent_count).materialize().unwrap(),
            black_box(&independent_active).materialize().unwrap(),
        )));
        drop(black_box(black_box(&prepared).materialize().unwrap()));
    }
    let warmup_ns = warmup_started.elapsed().as_nanos();
    let mut samples = [Vec::new(), Vec::new(), Vec::new()];
    for trial in 0..9 {
        for offset in 0..3 {
            let variant = (trial + offset) % 3;
            let started = Instant::now();
            match variant {
                0 => {
                    for _ in 0..repetitions {
                        drop(black_box(pip_initialize(
                            black_box(&source),
                            black_box(steps),
                        )));
                    }
                }
                1 => {
                    for _ in 0..repetitions {
                        drop(black_box((
                            black_box(&independent_values).materialize().unwrap(),
                            black_box(&independent_count).materialize().unwrap(),
                            black_box(&independent_active).materialize().unwrap(),
                        )));
                    }
                }
                2 => {
                    for _ in 0..repetitions {
                        drop(black_box(black_box(&prepared).materialize().unwrap()));
                    }
                }
                _ => unreachable!(),
            }
            samples[variant].push(started.elapsed().as_secs_f64() * 1e9 / repetitions as f64);
        }
    }
    let warm_ns = samples.each_ref().map(|sample| median(sample));
    let pip_budget = warm_ns[1..]
        .iter()
        .all(|value| *value <= warm_ns[0] * 1.20 + 2000.0);
    let collection_budget = warm_ns[2] <= warm_ns[1] * 1.10 + 100.0;
    println!(
        "{{\"representation\":\"{}\",\"length\":{length},\"steps\":{steps},\"construction_ns\":{construction_ns},\"independent_preparation_ns\":{independent_preparation_ns},\"collection_preparation_ns\":{collection_preparation_ns},\"first_collection_ns\":{first_collection_ns},\"first_independent_ns\":{first_independent_ns},\"observation_ns\":{observation_ns},\"warm_ns\":{warm_ns:?},\"warmup_ns\":{warmup_ns},\"pip_budget_pass\":{pip_budget},\"collection_budget_pass\":{collection_budget},\"resident_payload_bytes\":{},\"samples\":{samples:?}}}",
        std::any::type_name::<R>(),
        length * std::mem::size_of::<R>() + 2
    );
    std::io::stdout().flush().unwrap();
}
fn main() {
    physics_in_parallel::threading::set_max_threads(Some(1)).unwrap();
    for length in [1, 16, 4096, 1_048_576] {
        for steps in [1, 16, 64] {
            measure::<f32>(length, steps);
            measure::<f64>(length, steps);
        }
    }
}
