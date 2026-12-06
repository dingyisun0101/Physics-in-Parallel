//! Bounded compact lifecycle comparison; matched zero and nonzero canonical fixtures.
#[path = "support/context.rs"]
mod benchmark_context;
use physics_in_parallel::advanced::DiagonalMatrix as PipDiagonal;
use serde_json::{Value, json};
use staged_math::{
    initialization,
    tensor::{Axis, Index, Storage, Tensor},
};
use std::{hint::black_box, time::Instant};

/// Calibrates complete allocation/drop operations without a clock in their inner loop.
fn measure(mut operation: impl FnMut(), target: u64, maximum: u64) -> Value {
    let start = Instant::now();
    for _ in 0..16 {
        operation();
    }
    let iterations =
        ((target as u128 * 16 / start.elapsed().as_nanos().max(1)) as u64).clamp(1, maximum);
    let start = Instant::now();
    for _ in 0..iterations {
        operation();
    }
    let elapsed = start.elapsed().as_nanos();
    json!({"iterations":iterations,"elapsed_ns":elapsed,"ns_per_operation":elapsed as f64/iterations as f64})
}
/// Uses the exact same precision, canonical cardinality and lifetime in each pairing.
macro_rules! profile { ($r:ty,$entries:expr,$fixture:expr,$ledger:ident,$profiles:ident) => {{
    let entries=$entries;
    let context=benchmark_context::benchmark_context();
    let start=Instant::now();
    let mut definition = Tensor::declare([Axis::with_length(entries).and_then(|declared_axis| declared_axis.with_name("row")).unwrap(),Axis::with_length(entries).and_then(|declared_axis| declared_axis.with_name("column")).unwrap()]).unwrap();
    definition.with_initializer(initialization::zeros()).unwrap();
    let definition = definition.with_storage(Storage::Diagonal).unwrap().with_representation::<$r>().unwrap();
    let construction=start.elapsed().as_nanos();
    let start=Instant::now();let prepared=definition.prepare(&context).unwrap();let preparation=start.elapsed().as_nanos();
    assert_eq!(context.resident_bytes(),0);
    let start=Instant::now();let ready=prepared.instantiate().unwrap();let first_initialization=start.elapsed().as_nanos();
    assert_eq!(context.resident_bytes(),entries*std::mem::size_of::<$r>());
    assert_eq!(ready.observe_element([("row",Index::Integer(1)), ("column",Index::Integer(1))]).unwrap().native_value::<$r>().unwrap(),0 as $r);
    let expected=match $fixture { "positive_zero"=>0 as $r,"one"=>1 as $r,_=>panic!("unregistered fixture") };
    let ready=if $fixture=="one" {
        drop(ready);
        let mut nonzero_source = Tensor::declare(definition.axes().to_vec()).unwrap().with_storage(Storage::Diagonal).unwrap().with_representation::<$r>().unwrap();
        nonzero_source.with_initializer(initialization::identity_matrix()).unwrap();
        nonzero_source.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap()
    } else {ready};
    let native=vec![expected;entries];
    let mut pip=PipDiagonal::<$r>::empty(entries,entries);
    if $fixture=="one" { pip.fill(expected); }
    let independent=ready.try_clone().unwrap();
    assert_eq!(independent.observe_element([("row",Index::Integer(entries as i128)), ("column",Index::Integer(entries as i128))]).unwrap().native_value::<$r>().unwrap(),expected);
    assert_eq!(pip.get(0,0),expected);
    drop(independent);
    let variants=$ledger["variants"].as_array().unwrap();
    let trials=$ledger["trials"].as_u64().unwrap();let target=$ledger["sample_target_ns"].as_u64().unwrap();let maximum=$ledger["maximum_iterations"].as_u64().unwrap();
    let mut samples=Vec::new();
    for trial in 0..trials {
        for offset in 0..variants.len() {
            let variant=variants[(offset+trial as usize)%variants.len()].as_str().unwrap();
            let measured=match variant {
                "vec_initialize" => measure(||{black_box(vec![0 as $r;black_box(entries)]);},target,maximum),
                "pip_initialize" => measure(||{black_box(PipDiagonal::<$r>::empty(black_box(entries),black_box(entries)));},target,maximum),
                "staged_initialize" => measure(||{black_box(black_box(&prepared).instantiate().unwrap());},target,maximum),
                "vec_clone" => measure(||{black_box(black_box(&native).clone());},target,maximum),
                "pip_clone" => measure(||{black_box(black_box(&pip).clone());},target,maximum),
                "staged_clone" => measure(||{black_box(black_box(&ready).try_clone().unwrap());},target,maximum),
                _=>panic!("unregistered predeclared variant"),
            };
            samples.push(json!({"trial":trial,"variant":variant,"measurement":measured}));
        }
    }
    $profiles.push(json!({"representation":stringify!($r),"entries":entries,"source_fixture":$fixture,"canonical_bytes":context.resident_bytes(),"validated":true,"construction_ns":construction,"preparation_ns":preparation,"first_initialization_ns":first_initialization,"samples":samples}));
}}; }
fn main() {
    let path = std::env::args().nth(1).expect("predeclared ledger path");
    let ledger: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let mut profiles = Vec::new();
    for entries in ledger["entries"].as_array().unwrap() {
        let entries = usize::try_from(entries.as_u64().unwrap()).unwrap();
        for representation in ledger["representations"].as_array().unwrap() {
            for fixture in ledger["source_fixtures"].as_array().unwrap() {
                let fixture = fixture.as_str().unwrap();
                match representation.as_str().unwrap() {
                    "f32" => profile!(f32, entries, fixture, ledger, profiles),
                    "f64" => profile!(f64, entries, fixture, ledger, profiles),
                    _ => panic!("unregistered representation"),
                }
            }
        }
    }
    println!(
        "{}",
        json!({"profiles":profiles,"affinity":std::fs::read_to_string("/proc/self/status").unwrap().lines().filter(|line|line.starts_with("Cpus_allowed_list:")||line.starts_with("Mems_allowed_list:")).collect::<Vec<_>>(),"memory_status":std::fs::read_to_string("/proc/self/status").unwrap().lines().filter(|line|line.starts_with("VmHWM:")||line.starts_with("VmRSS:")).collect::<Vec<_>>()})
    );
}
