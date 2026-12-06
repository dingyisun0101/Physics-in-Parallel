//! Paired single-thread native measurements, with policy and facade cost separate.
use physics_in_parallel::math::scalar::Scalar as PipScalar;
use staged_math::{
    NewObject, ThisObject, WriteResultTo,
    scalar::{ComplexValue, ScalarArithmetic, native::ScalarValue},
};
use std::{hint::black_box, io::Write, time::Instant};

/// Bounds-safe exact fixture values, without any runtime numerical cast in loops.
trait Element: ScalarArithmetic + PipScalar {
    /// Generates exactly representable bounded setup inputs in the chosen precision.
    fn sample(index: usize) -> Self;
    /// Inputs were validated during setup; check only the new result.
    fn checked_sum(self, right: Self) -> Self;
}
/// Every primitive integer and floating representation runs the same controller.
macro_rules! primitive {
    ($($kind:ty),*) => {$(impl Element for $kind {
        fn sample(index: usize) -> Self { (index % 3) as Self }
        fn checked_sum(self, right: Self) -> Self { self.checked_add(right).expect("bounded integer addition") }
    })*};
}
primitive!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);
macro_rules! real {
    ($($kind:ty),*) => {$(impl Element for $kind {
        fn sample(index: usize) -> Self { (index % 3) as Self }
        fn checked_sum(self, right: Self) -> Self {
            let result = self + right;
            assert!(result.is_finite(), "finite addition overflow");
            result
        }
    })*};
}
real!(f32, f64);
impl Element for ComplexValue<f32> {
    fn sample(index: usize) -> Self {
        Self::new((index % 3) as f32, 0.5_f32)
    }
    fn checked_sum(self, right: Self) -> Self {
        let result = self + right;
        assert!(
            result.re.is_finite() && result.im.is_finite(),
            "finite complex addition overflow"
        );
        result
    }
}
impl Element for ComplexValue<f64> {
    fn sample(index: usize) -> Self {
        Self::new((index % 3) as f64, 0.5_f64)
    }
    fn checked_sum(self, right: Self) -> Self {
        let result = self + right;
        assert!(
            result.re.is_finite() && result.im.is_finite(),
            "finite complex addition overflow"
        );
        result
    }
}

/// Current PiP's primitive arithmetic, without the new finite/overflow policy.
#[inline(never)]
fn pip_kernel<R: Element>(left: &[R], right: &[R], destination: &mut [R]) {
    for ((left, right), destination) in left.iter().zip(right).zip(destination) {
        *destination = *left + *right;
    }
}

/// Direct checked kernel isolates the cost of the new numerical policy.
#[inline(never)]
fn checked_kernel<R: Element>(left: &[R], right: &[R], destination: &mut [R]) {
    for ((left, right), destination) in left.iter().zip(right).zip(destination) {
        *destination = left.checked_sum(*right);
    }
}

/// One typed destination selected at monomorphization, without a mode field.
#[inline(never)]
fn facade_kernel<R: Element, const DESTINATION: u8>(
    left: &[ScalarValue<R>],
    right: &[ScalarValue<R>],
    destination: &mut [ScalarValue<R>],
) {
    for ((left, right), destination) in left.iter().zip(right).zip(destination) {
        match DESTINATION {
            0 => left
                .write_result_to(destination)
                .scalar_addition(right)
                .unwrap(),
            1 => {
                *destination = left
                    .write_result_to(NewObject)
                    .scalar_addition(right)
                    .unwrap()
            }
            2 => {
                *destination = *left;
                (&mut *destination)
                    .write_result_to(ThisObject)
                    .scalar_addition(right)
                    .unwrap();
            }
            _ => unreachable!("only benchmarked static destination variants are instantiated"),
        }
    }
}

/// Returns the median of paired controlled elapsed-time samples.
fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}

/// Borrows the identical input allocation for primitive and facade measurements.
fn native_slice<R: Element>(values: &[ScalarValue<R>]) -> &[R] {
    // SAFETY: ScalarValue is repr(transparent) over R with only a zero-sized
    // policy marker. Alignment, length and the immutable borrow are preserved.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<R>(), values.len()) }
}

/// Runs a reference on the same storage, avoiding allocation/cache-color bias.
#[inline(always)]
fn reference_on_same_buffers<R: Element, const CHECKED: bool>(
    left: &[ScalarValue<R>],
    right: &[ScalarValue<R>],
    destination: &mut [ScalarValue<R>],
) {
    let left = native_slice(left);
    let right = native_slice(right);
    // SAFETY: Transparent layout preserves alignment and element count. This
    // exclusive reborrow ends before another facade access. Every instantiated
    // fixture contains components in 0..=2 (imaginary parts 0.5), so reference
    // addition writes only finite/in-range values and preserves wrapper invariants.
    let destination = unsafe {
        std::slice::from_raw_parts_mut(destination.as_mut_ptr().cast::<R>(), destination.len())
    };
    if CHECKED {
        checked_kernel(left, right, destination);
    } else {
        pip_kernel(left, right, destination);
    }
}

/// Measures setup outside the timed, preallocated numerical operation loops.
fn measure<R: Element, const DESTINATION: u8>(length: usize) {
    let setup_start = Instant::now();
    let left: Vec<_> = (0..length).map(R::sample).collect();
    let right: Vec<_> = (0..length).map(|index| R::sample(index + 1)).collect();
    let native_left: Vec<_> = left
        .iter()
        .map(|value| ScalarValue::try_from_native(*value).unwrap())
        .collect();
    let native_right: Vec<_> = right
        .iter()
        .map(|value| ScalarValue::try_from_native(*value).unwrap())
        .collect();
    let mut destination = vec![ScalarValue::try_from_native(R::sample(0)).unwrap(); length];
    drop((left, right));
    let setup_ns = setup_start.elapsed().as_nanos();
    reference_on_same_buffers::<R, false>(&native_left, &native_right, &mut destination);
    let reference: Vec<_> = destination
        .iter()
        .map(|value| value.native_value())
        .collect();
    facade_kernel::<R, DESTINATION>(&native_left, &native_right, &mut destination);
    assert!(
        reference
            .iter()
            .zip(&destination)
            .all(|(expected, actual)| *expected == actual.native_value())
    );
    reference_on_same_buffers::<R, true>(&native_left, &native_right, &mut destination);
    assert!(
        reference
            .iter()
            .zip(&destination)
            .all(|(expected, actual)| *expected == actual.native_value())
    );
    drop(reference);

    // Equal warm-up and a shared calibrated batch keep sub-nanosecond facade
    // comparisons from depending on startup transitions or short timer windows.
    // All three variants use identical allocations, repetitions and nine trials.
    let mut run_variant = |variant, repetitions| match variant {
        0 => {
            for _ in 0..repetitions {
                reference_on_same_buffers::<R, false>(
                    black_box(&native_left),
                    black_box(&native_right),
                    black_box(&mut destination),
                );
            }
        }
        1 => {
            for _ in 0..repetitions {
                reference_on_same_buffers::<R, true>(
                    black_box(&native_left),
                    black_box(&native_right),
                    black_box(&mut destination),
                );
            }
        }
        2 => {
            for _ in 0..repetitions {
                facade_kernel::<R, DESTINATION>(
                    black_box(&native_left),
                    black_box(&native_right),
                    black_box(&mut destination),
                );
            }
        }
        _ => unreachable!(),
    };
    let mut repetitions = 131_072_usize.div_ceil(length).max(1);
    let warmup_started = Instant::now();
    while warmup_started.elapsed() < std::time::Duration::from_millis(20) {
        for variant in 0..3 {
            run_variant(variant, repetitions);
        }
    }
    let warmup_ns = warmup_started.elapsed().as_nanos();
    let calibration_min_ns = loop {
        let mut minimum = u128::MAX;
        for variant in 0..3 {
            let started = Instant::now();
            run_variant(variant, repetitions);
            minimum = minimum.min(started.elapsed().as_nanos());
        }
        if minimum >= 5_000_000 {
            break minimum;
        }
        repetitions = repetitions.checked_mul(2).expect("bounded calibration");
    };
    let mut samples = [Vec::new(), Vec::new(), Vec::new()];
    for trial in 0..9 {
        for offset in 0..3 {
            let variant = (trial + offset) % 3;
            let started = Instant::now();
            run_variant(variant, repetitions);
            samples[variant]
                .push(started.elapsed().as_secs_f64() * 1e9 / (repetitions * length) as f64);
        }
    }
    let pip = median(&samples[0]);
    let checked = median(&samples[1]);
    let staged = median(&samples[2]);
    // Declared before measurement: facade overhead <=10% +0.5ns per element
    // against equal checked semantics. PiP's unchecked ratio is reported separately.
    let budget_pass = staged <= checked * 1.10 + 0.5;
    let mode = match DESTINATION {
        0 => "existing_destination",
        1 => "new_object",
        2 => "in_place",
        _ => unreachable!(),
    };
    println!(
        "{{\"representation\":\"{}\",\"length\":{},\"destination\":\"{}\",\"setup_ns\":{},\"warmup_ns\":{warmup_ns},\"calibration_min_ns\":{calibration_min_ns},\"repetitions\":{repetitions},\"pip_unchecked_ns_per_element\":{},\"checked_kernel_ns_per_element\":{},\"staged_ns_per_element\":{},\"staged_to_pip\":{},\"staged_to_checked\":{},\"facade_budget_pass\":{},\"samples\":{:?}}}",
        std::any::type_name::<R>(),
        length,
        mode,
        setup_ns,
        pip,
        checked,
        staged,
        staged / pip,
        staged / checked,
        budget_pass,
        samples
    );
    std::io::stdout().flush().unwrap();
}

/// Covers tiny, intermediate and bandwidth-scale cases for every destination.
fn representation<R: Element>() {
    for length in [1, 16, 4096, 1_048_576] {
        measure::<R, 0>(length);
        measure::<R, 1>(length);
        measure::<R, 2>(length);
    }
}

fn main() {
    macro_rules! cases {($($kind:ty),*)=>{$(representation::<$kind>();)*};}
    cases!(
        i8,
        i16,
        i32,
        i64,
        i128,
        isize,
        u8,
        u16,
        u32,
        u64,
        u128,
        usize,
        f32,
        f64,
        ComplexValue<f32>,
        ComplexValue<f64>
    );
}
