//! Full prepared initialization versus equivalent allocating PiP tensor work.
use physics_in_parallel::math::{Backend, Tensor as PipTensor, scalar::Scalar as PipScalar};
use staged_math::{
    NewObject, WriteResultTo,
    domain::NumericDomain,
    execution::{CpuResources, ExecutionContext},
    input,
    scalar::{ComplexValue, Representation, ScalarArithmetic},
    tensor::{Axis, Tensor},
};
use std::{hint::black_box, io::Write, time::Instant};

/// Exact, bounded fixture values so all three chain lengths inhabit i8 as well.
trait Element: Representation + ScalarArithmetic + PipScalar {
    fn sample(index: usize) -> Self;
}
macro_rules! primitive { ($($kind:ty),*) => {$(impl Element for $kind {
    fn sample(index: usize) -> Self { (index % 2) as Self }
})*}; }
primitive!(i8, u32, f32, f64);
impl Element for ComplexValue<f32> {
    fn sample(index: usize) -> Self {
        Self::new((index % 2) as f32, 0.25)
    }
}
impl Element for ComplexValue<f64> {
    fn sample(index: usize) -> Self {
        Self::new((index % 2) as f64, 0.25)
    }
}

/// Identical source sharing and operation order, including input import/drop cost.
#[inline(never)]
fn pip_initialize<R: Element>(source: &[R], steps: usize) -> PipTensor<R> {
    let source = PipTensor::from_values(&[source.len()], Backend::Dense, source.to_vec()).unwrap();
    let mut result = source.add(&source).unwrap();
    for _ in 1..steps {
        result = result.add(&source).unwrap();
    }
    result
}

/// Median retains every original paired sample in the external evidence.
fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}

/// Setup and first materialization are separate from repeated prepared launches.
fn measure<R: Element>(length: usize, steps: usize)
where
    R::Domain: NumericDomain,
{
    let source: Vec<_> = (0..length).map(R::sample).collect();
    let context = ExecutionContext::builder()
        .cpu_resources(
            CpuResources::process()
                .unwrap()
                .with_memory_limit(3 * length * std::mem::size_of::<R>()),
        )
        .build()
        .unwrap();
    let construction = Instant::now();
    let initial = Tensor::<R::Domain>::from_initializer(
        [Axis::with_length(length)
            .and_then(|declared_axis| declared_axis.with_name("sample"))
            .unwrap()],
        input::native_values(source.clone()),
    )
    .unwrap();
    let mut definition = initial.clone();
    for _ in 0..steps {
        definition = (&definition)
            .write_result_to(NewObject)
            .tensor_addition(&initial)
            .unwrap();
    }
    let construction_ns = construction.elapsed().as_nanos();
    let preparation = Instant::now();
    let prepared = definition.prepare(&context).unwrap();
    let preparation_ns = preparation.elapsed().as_nanos();
    assert_eq!(context.resident_bytes(), 0);

    let first = Instant::now();
    let state = prepared.initialize().unwrap();
    let first_initialization_ns = first.elapsed().as_nanos();
    let observation = Instant::now();
    let observed = state.observe().unwrap();
    let observation_ns = observation.elapsed().as_nanos();
    let reference = pip_initialize(&source, steps);
    assert_eq!(
        observed.native_values::<R>().unwrap(),
        reference.values().collect::<Vec<_>>()
    );
    assert_eq!(context.resident_bytes(), length * std::mem::size_of::<R>());
    drop((observed, state, reference));
    assert_eq!(context.resident_bytes(), 0);

    let repetitions = 65_536_usize.div_ceil(length * steps).max(1);
    let mut samples = [Vec::new(), Vec::new()];
    for trial in 0..9 {
        for offset in 0..2 {
            let variant = (trial + offset) % 2;
            let started = Instant::now();
            for _ in 0..repetitions {
                if variant == 0 {
                    drop(black_box(pip_initialize(
                        black_box(&source),
                        black_box(steps),
                    )));
                } else {
                    drop(black_box(black_box(&prepared).initialize().unwrap()));
                }
            }
            samples[variant].push(started.elapsed().as_secs_f64() * 1e9 / repetitions as f64);
        }
    }
    let pip = median(&samples[0]);
    let staged = median(&samples[1]);
    let pass = staged <= pip * 1.20 + 2_000.0;
    println!(
        "{{\"representation\":\"{}\",\"length\":{length},\"steps\":{steps},\"construction_ns\":{construction_ns},\"preparation_ns\":{preparation_ns},\"first_initialization_ns\":{first_initialization_ns},\"observation_ns\":{observation_ns},\"pip_warm_ns\":{pip},\"staged_warm_ns\":{staged},\"staged_to_pip\":{},\"within_declared_budget\":{pass},\"resident_payload_bytes\":{},\"samples\":{:?}}}",
        std::any::type_name::<R>(),
        staged / pip,
        length * std::mem::size_of::<R>(),
        samples
    );
    std::io::stdout().flush().unwrap();
}

fn main() {
    physics_in_parallel::threading::set_max_threads(Some(1)).unwrap();
    macro_rules! representation { ($($kind:ty),*) => {$(for length in [1,16,4096,1_048_576] {
        for steps in [1,16,64] { measure::<$kind>(length,steps); }
    })*}; }
    representation!(i8, u32, f32, f64, ComplexValue<f32>, ComplexValue<f64>);
}
