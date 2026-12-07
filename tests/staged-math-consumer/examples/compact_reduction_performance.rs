//! Ordered canonical-reference comparisons include complete ready mathematical calls.
#[path = "support/context.rs"]
mod benchmark_context;
use physics_in_parallel::math::{Backend, Tensor as PipTensor};
use serde_json::{Value, json};
use staged_math::{
    MathematicalOperations, NewObject, initialization,
    tensor::{Axis, Storage, Tensor},
};
use std::{hint::black_box, time::Instant};

/// Calibrates whole calls; no per-entry clocks or observations enter timed loops.
fn measure(mut operation: impl FnMut(), target: u64, maximum: u64) -> Value {
    let start = Instant::now();
    for _ in 0..32 {
        operation();
    }
    let iterations =
        ((target as u128 * 32 / start.elapsed().as_nanos().max(1)) as u64).clamp(1, maximum);
    let start = Instant::now();
    for _ in 0..iterations {
        operation();
    }
    let elapsed = start.elapsed().as_nanos();
    json!({"iterations":iterations,"elapsed_ns":elapsed,"ns_per_operation":elapsed as f64/iterations as f64})
}

/// Each profile retains one concrete precision across all references and staged execution.
macro_rules! profile {($native:ty,$entries:expr,$ledger:ident,$profiles:ident)=>{{
    let entries=$entries;
    let context=benchmark_context::benchmark_context();
    let row=Axis::with_length(entries).and_then(|declared_axis| declared_axis.with_name("row")).unwrap();
    let mut source = Tensor::declare([row.clone(),row.with_name("column").unwrap()]).unwrap();
    source.with_initializer(initialization::canonical_entries(Storage::Diagonal,initialization::constant(staged_math::real!(2)))).unwrap();
    let source = source.with_representation::<$native>().unwrap().prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
    let coefficients=vec![2 as $native;entries];
    let native=nalgebra::DVector::from_vec(coefficients.clone());
    let pip=PipTensor::from_values(&[entries],Backend::Dense,coefficients.clone()).unwrap();
    for operation in $ledger["operations"].as_array().unwrap() {
        let operation=operation.as_str().unwrap();
        let expected=(if operation=="summation"{2*entries}else{4*entries}) as $native;
        let result=if operation=="summation"{(&source).summation().write_result_to(NewObject).unwrap()}else{(&source).bilinear_inner_product(&source).write_result_to(NewObject).unwrap()};
        assert_eq!(result.observe().unwrap().native_value::<$native>().unwrap(),expected);drop(result);
        let raw=if operation=="summation"{coefficients.iter().fold(0 as $native,|sum,&value|sum+value)}else{coefficients.iter().zip(&coefficients).fold(0 as $native,|sum,(&left,&right)|sum+left*right)};
        let pip_result=if operation=="summation"{pip.sum()}else{pip.dot(&pip).unwrap()};
        let native_result=if operation=="summation"{native.sum()}else{native.dot(&native)};
        assert_eq!(raw,expected);assert_eq!(pip_result,expected);assert_eq!(native_result,expected);
        let variants=$ledger["variants"].as_array().unwrap().iter().map(|variant|variant.as_str().unwrap()).collect::<Vec<_>>();
        let mut samples=Vec::new();
        for trial in 0..$ledger["trials"].as_u64().unwrap() {
            for offset in 0..variants.len() {
                let variant=variants[(offset+trial as usize)%variants.len()];
                let target=$ledger["sample_target_ns"].as_u64().unwrap();let maximum=$ledger["maximum_iterations"].as_u64().unwrap();
                let measurement=match (operation,variant) {
                    ("summation","vec")=>measure(||{black_box(black_box(&coefficients).iter().fold(0 as $native,|sum,&value|sum+value));},target,maximum),
                    ("bilinear_inner_product","vec")=>measure(||{black_box(black_box(&coefficients).iter().zip(black_box(&coefficients)).fold(0 as $native,|sum,(&left,&right)|sum+left*right));},target,maximum),
                    ("summation","pip")=>measure(||{black_box(black_box(&pip).sum());},target,maximum),
                    ("bilinear_inner_product","pip")=>measure(||{black_box(black_box(&pip).dot(black_box(&pip)).unwrap());},target,maximum),
                    ("summation","nalgebra")=>measure(||{black_box(black_box(&native).sum());},target,maximum),
                    ("bilinear_inner_product","nalgebra")=>measure(||{black_box(black_box(&native).dot(black_box(&native)));},target,maximum),
                    ("summation","staged")=>measure(||{black_box(black_box(&source).summation().write_result_to(NewObject).unwrap());},target,maximum),
                    ("bilinear_inner_product","staged")=>measure(||{black_box(black_box(&source).bilinear_inner_product(black_box(&source)).write_result_to(NewObject).unwrap());},target,maximum),
                    _=>panic!("unknown ledger operation/variant"),
                };
                samples.push(json!({"trial":trial,"variant":variant,"measurement":measurement}));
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
