//! Single-core complete-call comparisons for independent diagonal mathematical values.
#[path = "support/context.rs"]
mod benchmark_context;
use physics_in_parallel::advanced::DiagonalMatrix;
use serde_json::{Value, json};
use staged_math::{
    MathematicalOperations, NewObject, initialization, real,
    tensor::{Axis, Matrix, Storage, Vector},
};
use std::{hint::black_box, time::Instant};

/// Calibrates complete allocation/drop calls without clocks inside their numerical loops.
fn measure(mut operation: impl FnMut(), target: u64, maximum: u64) -> Value {
    let start = Instant::now();
    for _ in 0..8 {
        operation();
    }
    let iterations =
        ((target as u128 * 8 / start.elapsed().as_nanos().max(1)) as u64).clamp(1, maximum);
    let start = Instant::now();
    for _ in 0..iterations {
        operation();
    }
    let elapsed = start.elapsed().as_nanos();
    json!({"iterations":iterations,"elapsed_ns":elapsed,"ns_per_operation":elapsed as f64/iterations as f64})
}
/// Each instantiation retains one native precision throughout construction, kernels and references.
macro_rules! profile {($native:ty,$entries:expr,$ledger:ident,$profiles:ident)=>{{
    let entries=$entries;
    let context=benchmark_context::benchmark_context();
    let row=Axis::with_length(entries).and_then(|declared_axis| declared_axis.with_name("row")).unwrap();
    let mut matrix = Matrix::declare(row.clone(), row.with_name("column").unwrap()).unwrap();
    matrix.with_initializer(initialization::canonical_entries(Storage::Diagonal,initialization::constant(real!(2)))).unwrap();
    let matrix = matrix.with_representation::<$native>().unwrap().prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
    let mut vector = Vector::declare(row).unwrap().with_representation::<$native>().unwrap();
    vector.with_initializer(vec![3 as $native;entries]).unwrap();
    let vector = vector.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
    let coefficients=vec![2 as $native;entries];let right=vec![3 as $native;entries];
    let native_matrix=nalgebra::DVector::from_vec(coefficients.clone());let native_vector=nalgebra::DVector::from_vec(right.clone());
    let mut pip=DiagonalMatrix::<$native>::empty(entries,entries);pip.fill(2 as $native);
    for operation in $ledger["operations"].as_array().unwrap() {
        let operation=operation.as_str().unwrap();
        let expected=if operation=="diagonal_action"{6 as $native}else{4 as $native};
        let result=if operation=="diagonal_action" {
            (&matrix).matrix_vector_multiplication(&vector).write_result_to(NewObject).unwrap().observe().unwrap().native_values::<$native>().unwrap().to_vec()
        } else {
            (&matrix).matrix_multiplication(&matrix).write_result_to(NewObject).unwrap().observe().unwrap().stored_entries::<$native>().unwrap().iter().map(|entry|entry.native_value()).collect::<Vec<_>>()
        };
        assert_eq!(result.len(),entries);assert!(result.iter().all(|value|*value==expected));
        let oracle=if operation=="diagonal_action" {native_matrix.component_mul(&native_vector)}else{native_matrix.component_mul(&native_matrix)};
        assert!(oracle.iter().all(|value|*value==expected));
        let mut variants=$ledger["variants"].as_array().unwrap().iter().map(|variant|variant.as_str().unwrap()).collect::<Vec<_>>();
        if operation=="diagonal_action"{variants.push("pip");}
        let mut samples=Vec::new();
        for trial in 0..$ledger["trials"].as_u64().unwrap() {
            for offset in 0..variants.len() {
                let variant=variants[(offset+trial as usize)%variants.len()];
                let target=$ledger["sample_target_ns"].as_u64().unwrap();let maximum=$ledger["maximum_iterations"].as_u64().unwrap();
                let measured=match (operation,variant) {
                    ("diagonal_action","vec")=>measure(||{black_box(black_box(&coefficients).iter().zip(black_box(&right)).map(|(left,right)|0 as $native+left*right).collect::<Vec<_>>());},target,maximum),
                    ("diagonal_product","vec")=>measure(||{black_box(black_box(&coefficients).iter().zip(black_box(&coefficients)).map(|(left,right)|0 as $native+left*right).collect::<Vec<_>>());},target,maximum),
                    ("diagonal_action","nalgebra")=>measure(||{black_box(black_box(&native_matrix).component_mul(black_box(&native_vector)));},target,maximum),
                    ("diagonal_product","nalgebra")=>measure(||{black_box(black_box(&native_matrix).component_mul(black_box(&native_matrix)));},target,maximum),
                    ("diagonal_action","pip")=>measure(||{let mut values=vec![0 as $native;entries];black_box(&pip).mul_vector_into(black_box(&right),&mut values).unwrap();black_box(values);},target,maximum),
                    ("diagonal_action","staged")=>measure(||{black_box(black_box(&matrix).matrix_vector_multiplication(black_box(&vector)).write_result_to(NewObject).unwrap());},target,maximum),
                    ("diagonal_product","staged")=>measure(||{black_box(black_box(&matrix).matrix_multiplication(black_box(&matrix)).write_result_to(NewObject).unwrap());},target,maximum),
                    _=>panic!("unknown ledger operation/variant"),
                };
                samples.push(json!({"trial":trial,"variant":variant,"measurement":measured}));
            }
        }
        $profiles.push(json!({"representation":stringify!($native),"entries":entries,"operation":operation,"validated":true,"variants":variants,"samples":samples}));
    }
}};}
fn main() {
    physics_in_parallel::threading::set_max_threads(Some(1)).unwrap();
    let path = std::env::args().nth(1).expect("predeclared ledger path");
    let ledger: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let mut profiles = Vec::new();
    for entries in ledger["entries"].as_array().unwrap() {
        let entries = usize::try_from(entries.as_u64().unwrap()).unwrap();
        for representation in ledger["representations"].as_array().unwrap() {
            match representation.as_str().unwrap() {
                "f32" => profile!(f32, entries, ledger, profiles),
                "f64" => profile!(f64, entries, ledger, profiles),
                _ => panic!("unregistered representation"),
            }
        }
    }
    println!(
        "{}",
        json!({"profiles":profiles,"affinity":std::fs::read_to_string("/proc/self/status").unwrap().lines().filter(|line|line.starts_with("Cpus_allowed_list:")).collect::<Vec<_>>(),"memory_status":std::fs::read_to_string("/proc/self/status").unwrap().lines().filter(|line|line.starts_with("VmHWM:")||line.starts_with("VmRSS:")).collect::<Vec<_>>()})
    );
}
