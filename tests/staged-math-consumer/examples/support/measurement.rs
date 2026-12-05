//! Paired warm complete-call timing with explicit comparison policies and retained raw samples.
use serde_json::json;
use staged_math::tensor::Storage;
use std::{io::Write, time::Instant};
/// Compares admitted complete mathematical calls with matched native work.
#[allow(dead_code, reason = "the native benchmark selects native_pair")]
pub(super) fn paired(
    name: &str,
    representation: &str,
    shape: usize,
    storage: Storage,
    operation: impl FnMut(),
    reference: impl FnMut(),
) {
    measure_pair(
        name,
        representation,
        shape,
        storage,
        false,
        operation,
        reference,
    )
}
/// Isolates per-scalar abstraction cost against independently checked native arithmetic.
#[allow(
    dead_code,
    reason = "this helper is selected only by the native benchmark"
)]
pub(super) fn native_pair(
    name: &str,
    representation: &str,
    operation: impl FnMut(),
    reference: impl FnMut(),
) {
    measure_pair(
        name,
        representation,
        1,
        Storage::Dense,
        true,
        operation,
        reference,
    )
}
fn duration(operation: &mut impl FnMut(), count: usize) -> f64 {
    let started = Instant::now();
    for _ in 0..count {
        operation();
    }
    started.elapsed().as_secs_f64() * 1e9 / count as f64
}
fn measure_pair(
    name: &str,
    representation: &str,
    shape: usize,
    storage: Storage,
    native_scalar: bool,
    mut operation: impl FnMut(),
    mut reference: impl FnMut(),
) {
    let calibrate = |operation: &mut dyn FnMut()| {
        let mut count = 1_usize;
        loop {
            let started = Instant::now();
            for _ in 0..count {
                operation();
            }
            if started.elapsed().as_nanos() >= 5_000_000
                || count >= if native_scalar { 16_777_216 } else { 65_536 }
            {
                return count;
            }
            count *= 2;
        }
    };
    let actual_count = calibrate(&mut operation);
    let native_count = calibrate(&mut reference);
    let mut actual = Vec::new();
    let mut native = Vec::new();
    for trial in 0..9 {
        if trial % 2 == 0 {
            actual.push(duration(&mut operation, actual_count));
            native.push(duration(&mut reference, native_count));
        } else {
            native.push(duration(&mut reference, native_count));
            actual.push(duration(&mut operation, actual_count));
        }
    }
    let median = |v: &[f64]| {
        let mut values = v.to_vec();
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    };
    let actual_median = median(&actual);
    let native_median = median(&native);
    let (relative, allowance) = if native_scalar {
        (1.10, 0.5)
    } else {
        (1.25, 1000.)
    };
    println!(
        "{}",
        json!({"operation":name,"representation":representation,"size":shape,"storage":format!("{storage:?}"),"mode":std::env::var("STAGED_BENCHMARK_MODE").unwrap_or_else(|_|"cpu".into()),"actual_path":"CPU native mathematical kernel","iterations":{"staged":actual_count,"reference":native_count},"staged_ns":actual_median,"reference_ns":native_median,"ratio":actual_median/native_median,"budget_pass":actual_median <= relative*native_median+allowance,"budget":{"relative":relative,"absolute_ns":allowance},"samples":{"staged":actual,"reference":native}})
    );
    std::io::stdout().flush().unwrap();
}
