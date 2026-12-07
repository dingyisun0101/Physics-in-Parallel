//! Bounded single-core pairings; setup and numerical policy are reported separately.
#[path = "support/context.rs"]
mod benchmark_context;
use physics_in_parallel::math::{Backend, Tensor as PipTensor};
use serde_json::{Value, json};
use staged_math::{
    MathematicalOperations, NewObject,
    scalar::Scalar,
    tensor::{Axis, Tensor},
};
use std::{hint::black_box, time::Instant};

/// Calibrate without per-operation clocks; retain every complete timed sample.
fn measure(mut operation: impl FnMut(), target: u64, maximum: u64) -> Value {
    let start = Instant::now();
    for _ in 0..32 {
        operation();
    }
    let calibration = start.elapsed().as_nanos().max(1);
    let iterations = ((target as u128 * 32 / calibration) as u64).clamp(1, maximum);
    let start = Instant::now();
    for _ in 0..iterations {
        operation();
    }
    let elapsed = start.elapsed().as_nanos();
    json!({"iterations":iterations,"elapsed_ns":elapsed,"ns_per_operation":elapsed as f64/iterations as f64})
}

/// Concrete instantiations keep the reference arithmetic and staged representation identical.
macro_rules! profile {($native:ty,$entries:expr,$ledger:ident,$results:ident)=>{{
    let entries=$entries;
    let context=benchmark_context::benchmark_context();
    let left_values=vec![2 as $native;entries];
    let right_values=vec![3 as $native;entries];
    let expected=(6*entries) as $native;
    let start=Instant::now();
    let mut left = Tensor::declare([Axis::with_length(entries).and_then(|declared_axis| declared_axis.with_name("entry")).unwrap()]).unwrap().with_representation::<$native>().unwrap();
    left.with_initializer(left_values.clone()).unwrap();
    let mut right = Tensor::declare(left.axes().to_vec()).unwrap().with_representation::<$native>().unwrap();
    right.with_initializer(right_values.clone()).unwrap();
    let definition=(&left).bilinear_inner_product(&right).write_result_to(NewObject).unwrap();
    let construction=start.elapsed().as_nanos();
    let start=Instant::now();let prepared=definition.prepare(&context).unwrap();let preparation=start.elapsed().as_nanos();
    let start=Instant::now();let first=prepared.instantiate().unwrap();let first_initialization=start.elapsed().as_nanos();
    assert_eq!(first.observe().unwrap().native_value::<$native>().unwrap(),expected);drop(first);
    let left=left.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();let right=right.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
    let mut destination = Scalar::declare().unwrap().with_representation::<$native>().unwrap();
    destination.with_initializer(0 as $native).unwrap();
    let mut destination = destination.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
    let native_left=nalgebra::DVector::from_vec(left_values.clone());
    let native_right=nalgebra::DVector::from_vec(right_values.clone());
    let pip_left=PipTensor::from_values(&[entries],Backend::Dense,left_values.clone()).unwrap();
    let pip_right=PipTensor::from_values(&[entries],Backend::Dense,right_values.clone()).unwrap();
    assert_eq!(native_left.dot(&native_right),expected);assert_eq!(pip_left.dot(&pip_right).unwrap(),expected);
    let unchecked=left_values.iter().zip(&right_values).fold(0 as $native,|sum,(&left,&right)|sum+left*right);
    assert_eq!(unchecked,expected);
    let mut checked=0 as $native;
    for (&left,&right) in left_values.iter().zip(&right_values) {
        let product=left*right;assert!(product.is_finite());checked+=product;assert!(checked.is_finite());
    }
    assert_eq!(checked,expected);
    let check=(&left).bilinear_inner_product(&right).write_result_to(NewObject).unwrap();
    assert_eq!(check.observe().unwrap().native_value::<$native>().unwrap(),expected);drop(check);
    let variants=$ledger["variants"].as_array().unwrap();
    let trials=$ledger["trials"].as_u64().unwrap();let target=$ledger["sample_target_ns"].as_u64().unwrap();let maximum=$ledger["maximum_iterations"].as_u64().unwrap();
    let mut samples=Vec::new();
    for trial in 0..trials {
        for offset in 0..variants.len() {
            let variant=variants[(offset+trial as usize)%variants.len()].as_str().unwrap();
            let measurement=match variant {
                "vec_unchecked"=>measure(|| {let result=black_box(&left_values).iter().zip(black_box(&right_values)).fold(0 as $native,|sum,(&left,&right)|sum+left*right);black_box(result);},target,maximum),
                "vec_checked"=>measure(|| {let mut sum=0 as $native;for (&left,&right) in black_box(&left_values).iter().zip(black_box(&right_values)) {let product=left*right;assert!(product.is_finite());sum+=product;assert!(sum.is_finite());}black_box(sum);},target,maximum),
                "nalgebra"=>measure(|| {black_box(black_box(&native_left).dot(black_box(&native_right)));},target,maximum),
                "pip"=>measure(|| {black_box(black_box(&pip_left).dot(black_box(&pip_right)).unwrap());},target,maximum),
                "staged_new"=>measure(|| {black_box((&left).bilinear_inner_product(&right).write_result_to(NewObject).unwrap());},target,maximum),
                "staged_supplied"=>measure(|| {(&left).bilinear_inner_product(&right).write_result_to(&mut destination).unwrap();black_box(&destination);},target,maximum),
                _=>panic!("unregistered ledger variant"),
            };
            samples.push(json!({"trial":trial,"variant":variant,"measurement":measurement}));
        }
    }
    assert_eq!(destination.observe().unwrap().native_value::<$native>().unwrap(),expected);
    $results.push(json!({"representation":stringify!($native),"entries":entries,"validated":true,
        "construction_ns":construction,"preparation_ns":preparation,"first_initialization_ns":first_initialization,"samples":samples}));
}};}

fn main() {
    let ledger_path = std::env::args().nth(1).expect("predeclared ledger path");
    let ledger: Value = serde_json::from_slice(&std::fs::read(ledger_path).unwrap()).unwrap();
    let mut results = Vec::new();
    for entries in ledger["entries"].as_array().unwrap() {
        let entries = usize::try_from(entries.as_u64().unwrap()).unwrap();
        for representation in ledger["representations"].as_array().unwrap() {
            match representation.as_str().unwrap() {
                "f32" => profile!(f32, entries, ledger, results),
                "f64" => profile!(f64, entries, ledger, results),
                _ => panic!("unregistered ledger representation"),
            }
        }
    }
    println!(
        "{}",
        json!({"profiles":results,"affinity":std::fs::read_to_string("/proc/self/status").unwrap().lines().find(|line|line.starts_with("Cpus_allowed_list:")).unwrap(),
        "memory_status":std::fs::read_to_string("/proc/self/status").unwrap().lines().filter(|line|line.starts_with("VmHWM:")||line.starts_with("VmRSS:")).collect::<Vec<_>>() })
    );
}
