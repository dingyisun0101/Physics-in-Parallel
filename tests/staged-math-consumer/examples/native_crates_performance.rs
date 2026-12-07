//! Single-core allocating launches and separately labelled preallocated kernels.
use nalgebra::DVector;
use ndarray::Array1;
use physics_in_parallel::math::{Backend, Tensor as PipTensor, scalar::Scalar as PipScalar};
use staged_math::{
    MathematicalOperations, NewObject,
    domain::Real,
    execution::ExecutionContext,
    initialization, real,
    scalar::Representation,
    tensor::{Axis, Tensor},
};
use std::{hint::black_box, io::Write, ops::AddAssign, time::Instant};

/// Bounded, exactly representable values shared by every implementation.
trait Element: Representation<Domain = Real> + PipScalar + AddAssign {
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

/// Match staged NewObject: instantiate once, allocate each intermediate, drop all.
#[inline(never)]
fn pip_launch<R: Element>(length: usize, steps: usize) -> PipTensor<R> {
    let initial =
        PipTensor::from_values(&[length], Backend::Dense, vec![R::quarter(); length]).unwrap();
    let mut result = initial.add(&initial).unwrap();
    for _ in 1..steps {
        result = result.add(&initial).unwrap();
    }
    result
}

/// Borrow both operands so ndarray allocates rather than recycling an owned lhs.
#[inline(never)]
fn ndarray_launch<R: Element>(length: usize, steps: usize) -> Array1<R> {
    let initial = Array1::from_elem(length, R::quarter());
    let mut result = &initial + &initial;
    for _ in 1..steps {
        result = &result + &initial;
    }
    result
}

/// Dynamic vectors represent the identical contiguous mathematical entries.
#[inline(never)]
fn nalgebra_launch<R: Element>(length: usize, steps: usize) -> DVector<R> {
    let initial = DVector::from_element(length, R::quarter());
    let mut result = &initial + &initial;
    for _ in 1..steps {
        result = &result + &initial;
    }
    result
}

/// Standard-library allocating control, without container or execution metadata.
#[inline(never)]
fn vector_launch<R: Element>(length: usize, steps: usize) -> Vec<R> {
    let initial = vec![R::quarter(); length];
    let mut result: Vec<_> = initial.iter().zip(&initial).map(|(a, b)| *a + *b).collect();
    for _ in 1..steps {
        result = result.iter().zip(&initial).map(|(a, b)| *a + *b).collect();
    }
    result
}

/// No allocations or input initialization: overwrite the first result each launch.
#[inline(never)]
fn vector_preallocated<R: Element>(initial: &[R], result: &mut [R], steps: usize) {
    for (destination, value) in result.iter_mut().zip(initial) {
        *destination = *value + *value;
    }
    for _ in 1..steps {
        for (destination, value) in result.iter_mut().zip(initial) {
            *destination += *value;
        }
    }
}

/// Public ndarray in-place operations, with all storage owned outside timing.
#[inline(never)]
fn ndarray_preallocated<R: Element>(initial: &Array1<R>, result: &mut Array1<R>, steps: usize) {
    ndarray::Zip::from(&mut *result)
        .and(initial)
        .for_each(|destination, value| *destination = *value + *value);
    for _ in 1..steps {
        *result += initial;
    }
}

/// Public nalgebra reusable-output/in-place operations, without allocation.
#[inline(never)]
fn nalgebra_preallocated<R: Element>(initial: &DVector<R>, result: &mut DVector<R>, steps: usize) {
    initial.add_to(initial, result);
    for _ in 1..steps {
        *result += initial;
    }
}

/// Calibrate a common repetition count, then retain nine rotating paired trials.
fn sample(
    variants: usize,
    mut time_variant: impl FnMut(usize, usize) -> f64,
) -> (usize, Vec<Vec<f64>>, Vec<f64>) {
    let mut repetitions = 1_usize;
    while (0..variants)
        .map(|variant| time_variant(variant, repetitions))
        .fold(f64::INFINITY, f64::min)
        < 5_000_000.0
    {
        repetitions = repetitions.checked_mul(2).unwrap();
    }
    let mut samples = vec![Vec::new(); variants];
    for trial in 0..9 {
        for offset in 0..variants {
            let variant = (trial + offset) % variants;
            samples[variant].push(time_variant(variant, repetitions) / repetitions as f64);
        }
    }
    let medians = samples
        .iter()
        .map(|values| {
            let mut values = values.clone();
            values.sort_by(f64::total_cmp);
            values[values.len() / 2]
        })
        .collect();
    (repetitions, samples, medians)
}

/// Validate every entry before measuring and keep setup/observation separate.
fn measure<R: Element>(length: usize, steps: usize) {
    let mut expected = R::quarter();
    for _ in 0..steps {
        expected += R::quarter();
    }
    assert!(
        pip_launch::<R>(length, steps)
            .values()
            .all(|v| v == expected)
    );
    assert!(
        ndarray_launch::<R>(length, steps)
            .iter()
            .all(|v| *v == expected)
    );
    assert!(
        nalgebra_launch::<R>(length, steps)
            .iter()
            .all(|v| *v == expected)
    );
    assert!(
        vector_launch::<R>(length, steps)
            .iter()
            .all(|v| *v == expected)
    );
    let context = ExecutionContext::cpu().unwrap();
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
    let mut definition = initial.clone();
    for _ in 0..steps {
        definition = (&definition)
            .tensor_addition(&initial)
            .write_result_to(NewObject)
            .unwrap();
    }
    let construction_ns = started.elapsed().as_nanos();
    let started = Instant::now();
    let prepared = definition.prepare(&context).unwrap();
    let preparation_ns = started.elapsed().as_nanos();
    let started = Instant::now();
    let first = prepared.instantiate().unwrap();
    let first_initialization_ns = started.elapsed().as_nanos();
    let started = Instant::now();
    let observed = first.observe().unwrap();
    let observation_ns = started.elapsed().as_nanos();
    assert!(
        observed
            .native_values::<R>()
            .unwrap()
            .iter()
            .all(|v| *v == expected)
    );
    drop((first, observed));
    assert_eq!(context.resident_bytes(), 0);
    let (repetitions, samples, warm_ns) = sample(5, |variant, repetitions| {
        let started = Instant::now();
        for _ in 0..repetitions {
            let length = black_box(length);
            let steps = black_box(steps);
            match variant {
                0 => drop(black_box(black_box(&prepared).instantiate().unwrap())),
                1 => drop(black_box(pip_launch::<R>(length, steps))),
                2 => drop(black_box(ndarray_launch::<R>(length, steps))),
                3 => drop(black_box(nalgebra_launch::<R>(length, steps))),
                4 => drop(black_box(vector_launch::<R>(length, steps))),
                _ => unreachable!(),
            }
        }
        started.elapsed().as_secs_f64() * 1e9
    });
    assert_eq!(context.resident_bytes(), 0);
    println!(
        "{{\"profile\":\"allocating_launch\",\"representation\":\"{}\",\"length\":{length},\"steps\":{steps},\"repetitions\":{repetitions},\"construction_ns\":{construction_ns},\"preparation_ns\":{preparation_ns},\"first_initialization_ns\":{first_initialization_ns},\"observation_ns\":{observation_ns},\"correctness\":\"exact\",\"warm_ns\":{warm_ns:?},\"samples\":{samples:?}}}",
        std::any::type_name::<R>()
    );
    std::io::stdout().flush().unwrap();

    let vector_initial = vec![R::quarter(); length];
    let mut vector_result = vec![R::quarter(); length];
    let ndarray_initial = Array1::from_elem(length, R::quarter());
    let mut ndarray_result = Array1::from_elem(length, R::quarter());
    let nalgebra_initial = DVector::from_element(length, R::quarter());
    let mut nalgebra_result = DVector::from_element(length, R::quarter());
    vector_preallocated(&vector_initial, &mut vector_result, steps);
    ndarray_preallocated(&ndarray_initial, &mut ndarray_result, steps);
    nalgebra_preallocated(&nalgebra_initial, &mut nalgebra_result, steps);
    assert!(vector_result.iter().all(|v| *v == expected));
    assert!(ndarray_result.iter().all(|v| *v == expected));
    assert!(nalgebra_result.iter().all(|v| *v == expected));
    let (repetitions, samples, warm_ns) = sample(3, |variant, repetitions| {
        let started = Instant::now();
        for _ in 0..repetitions {
            let steps = black_box(steps);
            match variant {
                0 => {
                    ndarray_preallocated(black_box(&ndarray_initial), &mut ndarray_result, steps);
                    black_box(&ndarray_result);
                }
                1 => {
                    nalgebra_preallocated(
                        black_box(&nalgebra_initial),
                        &mut nalgebra_result,
                        steps,
                    );
                    black_box(&nalgebra_result);
                }
                2 => {
                    vector_preallocated(black_box(&vector_initial), &mut vector_result, steps);
                    black_box(&vector_result);
                }
                _ => unreachable!(),
            }
        }
        started.elapsed().as_secs_f64() * 1e9
    });
    assert!(vector_result.iter().all(|v| *v == expected));
    assert!(ndarray_result.iter().all(|v| *v == expected));
    assert!(nalgebra_result.iter().all(|v| *v == expected));
    println!(
        "{{\"profile\":\"preallocated_kernel\",\"representation\":\"{}\",\"length\":{length},\"steps\":{steps},\"repetitions\":{repetitions},\"correctness\":\"exact\",\"warm_ns\":{warm_ns:?},\"samples\":{samples:?}}}",
        std::any::type_name::<R>()
    );
    std::io::stdout().flush().unwrap();
}

/// Bounded declared cases; no matrix products or undeveloped operations implied.
fn main() {
    physics_in_parallel::threading::set_max_threads(Some(1)).unwrap();
    for (length, steps) in [
        (1, 1),
        (4096, 1),
        (4096, 16),
        (1_048_576, 1),
        (1_048_576, 64),
        (8_388_608, 1),
        (8_388_608, 96),
    ] {
        measure::<f32>(length, steps);
        measure::<f64>(length, steps);
    }
}
