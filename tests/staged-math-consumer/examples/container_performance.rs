//! Compare ranked public APIs with general tensors and allocating PiP work.
#[path = "support/context.rs"]
mod benchmark_context;
use physics_in_parallel::math::{Backend, Tensor as PipTensor, scalar::Scalar as PipScalar};
use staged_math::{
    MathematicalOperations, NewObject,
    domain::NumericDomain,
    execution::{CpuResources, ExecutionContext},
    scalar::{ComplexValue, Representation, ScalarArithmetic},
    tensor::{
        Axis, Matrix, MatrixObservation, MatrixState, PreparedMatrix, PreparedTensor,
        PreparedVector, Tensor, TensorObservation, TensorState, Vector, VectorObservation,
        VectorState,
    },
};
use std::{hint::black_box, io::Write, time::Instant};

trait Element: Representation + ScalarArithmetic + PipScalar {
    fn sample(index: usize) -> Self;
}
macro_rules! primitive { ($($kind:ty),*) => {$(impl Element for $kind {
    fn sample(index: usize) -> Self { (index % 2) as Self }
})*}; }
primitive!(i8, u32, f32, f64);
macro_rules! complex { ($($kind:ty),*) => {$(impl Element for ComplexValue<$kind> {
    fn sample(index: usize) -> Self { Self::new((index % 2) as $kind, 0.25) }
})*}; }
complex!(f32, f64);

/// Benchmark-only static dispatch keeps observation checks out of timed launches.
trait Plan<R: Element> {
    type State;
    type Observation;
    fn instantiate(&self) -> Self::State;
    fn observe(state: &Self::State) -> Self::Observation;
    fn values(observed: &Self::Observation) -> &[R];
}
macro_rules! plan {
    ($prepared:ident, $state:ident, $observation:ident) => {
        impl<R: Element> Plan<R> for $prepared
        where
            R::Domain: NumericDomain,
        {
            type State = $state;
            type Observation = $observation;
            fn instantiate(&self) -> Self::State {
                self.instantiate().unwrap()
            }
            fn observe(state: &Self::State) -> Self::Observation {
                state.observe().unwrap()
            }
            fn values(observed: &Self::Observation) -> &[R] {
                observed.native_values::<R>().unwrap()
            }
        }
    };
}
plan!(PreparedTensor, TensorState, TensorObservation);
plan!(PreparedVector, VectorState, VectorObservation);
plan!(PreparedMatrix, MatrixState, MatrixObservation);

#[inline(never)]
fn pip_initialize<R: Element>(source: &[R], steps: usize) -> PipTensor<R> {
    let source = PipTensor::from_values(&[source.len()], Backend::Dense, source.to_vec()).unwrap();
    let mut result = source.add(&source).unwrap();
    for _ in 1..steps {
        result = result.add(&source).unwrap();
    }
    result
}

fn first_launch<R: Element, P: Plan<R>>(
    plan: &P,
    expected: &[R],
    context: &ExecutionContext,
) -> [u128; 2] {
    let started = Instant::now();
    let state = plan.instantiate();
    let initialization_ns = started.elapsed().as_nanos();
    let started = Instant::now();
    let observed = P::observe(&state);
    let observation_ns = started.elapsed().as_nanos();
    assert_eq!(P::values(&observed), expected);
    assert_eq!(context.resident_bytes(), std::mem::size_of_val(expected));
    drop((observed, state));
    assert_eq!(context.resident_bytes(), 0);
    [initialization_ns, observation_ns]
}

#[inline(never)]
fn repeated_launch<R: Element, P: Plan<R>>(plan: &P, repetitions: usize) {
    for _ in 0..repetitions {
        drop(black_box(black_box(plan).instantiate()));
    }
}

fn median(samples: &[f64]) -> f64 {
    let mut ordered = samples.to_vec();
    ordered.sort_by(f64::total_cmp);
    ordered[ordered.len() / 2]
}

fn measure<R: Element>(length: usize, steps: usize)
where
    R::Domain: NumericDomain,
{
    let source: Vec<_> = (0..length).map(R::sample).collect();
    let initializer = source.clone();
    let context = benchmark_context::with_resources(
        CpuResources::process()
            .unwrap()
            .with_memory_limit(3 * length * std::mem::size_of::<R>()),
    );
    let mut construction_ns = Vec::new();
    let mut preparation_ns = Vec::new();
    macro_rules! prepare {
        ($initial:expr) => {{
            let started = Instant::now();
            let initial = $initial;
            let mut result = initial.clone();
            for _ in 0..steps {
                result = (&result)
                    .tensor_addition(&initial)
                    .write_result_to(NewObject)
                    .unwrap();
            }
            construction_ns.push(started.elapsed().as_nanos());
            let started = Instant::now();
            let prepared = result.prepare(&context).unwrap();
            preparation_ns.push(started.elapsed().as_nanos());
            prepared
        }};
    }
    let tensor = prepare!({
        let mut initial_values = Tensor::declare([Axis::with_length(length)
            .unwrap()
            .with_name("sample")
            .unwrap()])
        .unwrap()
        .with_representation::<R>()
        .unwrap();
        initial_values
            .with_initializer(initializer.clone())
            .unwrap();
        initial_values
    });
    let vector = prepare!({
        let mut initial_values = Vector::declare(
            Axis::with_length(length)
                .unwrap()
                .with_name("sample")
                .unwrap(),
        )
        .unwrap()
        .with_representation::<R>()
        .unwrap();
        initial_values
            .with_initializer(initializer.clone())
            .unwrap();
        initial_values
    });
    let matrix = prepare!({
        let mut initial_values = Matrix::declare(
            Axis::with_length(1).unwrap().with_name("row").unwrap(),
            Axis::with_length(length)
                .unwrap()
                .with_name("sample")
                .unwrap(),
        )
        .unwrap()
        .with_representation::<R>()
        .unwrap();
        initial_values.with_initializer(initializer).unwrap();
        initial_values
    });
    assert_eq!(context.resident_bytes(), 0);
    let reference = pip_initialize(&source, steps);
    let expected: Vec<_> = reference.values().collect();
    let first_launch_ns = [
        first_launch::<R, _>(&tensor, &expected, &context),
        first_launch::<R, _>(&vector, &expected, &context),
        first_launch::<R, _>(&matrix, &expected, &context),
    ];
    drop((reference, expected));
    let time_variant = |variant, repetitions| {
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
            1 => repeated_launch::<R, _>(&tensor, repetitions),
            2 => repeated_launch::<R, _>(&vector, repetitions),
            3 => repeated_launch::<R, _>(&matrix, repetitions),
            _ => unreachable!(),
        }
        started.elapsed().as_secs_f64() * 1e9
    };
    // Short trials amplify scheduler/frequency transitions. Calibrate a common
    // launch count before measurement, without changing the workload or budget.
    let mut repetitions = 65_536_usize.div_ceil(length * steps).max(1);
    loop {
        let shortest = (0..4)
            .map(|variant| time_variant(variant, repetitions))
            .fold(f64::INFINITY, f64::min);
        if shortest >= 5_000_000.0 {
            break;
        }
        repetitions = repetitions.checked_mul(2).unwrap();
    }
    let mut samples = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for trial in 0..9 {
        for offset in 0..4 {
            let variant = (trial + offset) % 4;
            samples[variant].push(time_variant(variant, repetitions) / repetitions as f64);
        }
    }
    let warm_ns = samples.each_ref().map(|samples| median(samples));
    let pip_budget = warm_ns[1..]
        .iter()
        .all(|value| *value <= warm_ns[0] * 1.20 + 2000.0);
    let wrapper_budget = warm_ns[2..]
        .iter()
        .all(|value| *value <= warm_ns[1] * 1.10 + 100.0);
    println!(
        "{{\"representation\":\"{}\",\"length\":{length},\"steps\":{steps},\"repetitions\":{repetitions},\"construction_ns\":{construction_ns:?},\"preparation_ns\":{preparation_ns:?},\"first_launch_ns\":{first_launch_ns:?},\"warm_ns\":{warm_ns:?},\"pip_budget_pass\":{pip_budget},\"wrapper_budget_pass\":{wrapper_budget},\"resident_payload_bytes\":{},\"samples\":{samples:?}}}",
        std::any::type_name::<R>(),
        length * std::mem::size_of::<R>()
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
