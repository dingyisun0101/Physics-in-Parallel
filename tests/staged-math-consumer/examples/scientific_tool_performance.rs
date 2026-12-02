//! Matched current-PiP comparisons; all represented inputs bind once outside measurement.
use serde_json::{Value, json};
use staged_math::{
    algorithm::random::{IndexedRng, ResolvedRng, RngMethod},
    structure::{NativeNeighborGraph, NativeSpatialIndex},
};
use std::{hint::black_box, time::Instant};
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
macro_rules! profile {($native:ty,$entries:expr,$ledger:ident,$profiles:ident)=>{{
    let entries=$entries;
    let random=IndexedRng::new(ResolvedRng::new(1891,RngMethod::IndexedSplitMix64)).unwrap();
    let old_random=physics_in_parallel::rng::IndexedRng::new(physics_in_parallel::rng::ResolvedRng::new(1891,physics_in_parallel::rng::RngMethod::IndexedSplitMix64)).unwrap();
    for operation in $ledger["operations"].as_array().unwrap() {
        let operation=operation.as_str().unwrap();
        let edges=(0..entries).flat_map(|node|(1..=3).filter_map(move |offset|{
            (node+offset<entries).then_some(([node,node+offset],if operation=="heterogeneous_neighborhood_mean"{((node+offset)%7+1) as $native/8 as $native}else{0.5 as $native}))
        })).collect::<Vec<_>>();
        let graph=NativeNeighborGraph::new(entries,edges.clone()).unwrap();let old_graph=physics_in_parallel::space::NeighborGraph::new(entries,edges).unwrap();
        let selected=(0..entries).map(|index|index%3==0).collect::<Vec<_>>();let mut output=vec![0 as $native;entries];let mut expected=vec![0 as $native;entries];
        graph.mean_selected_into(&selected,&mut output,|&value|value).unwrap();old_graph.mean_selected_into(&selected,&mut expected,|&value|value).unwrap();assert!(output.iter().zip(&expected).all(|(left,right)|left.to_bits()==right.to_bits()));
        for item in 0..entries {let old=if stringify!($native)=="f32"{old_random.standard_normal_f32(7,91,item as u64,0) as $native}else{old_random.standard_normal(7,91,item as u64,0) as $native};assert_eq!(random.standard_normal_as::<$native>(7,91,item as u64,0).to_bits(),old.to_bits());}
        let side=(entries as f64).sqrt().ceil() as usize;let positions=(0..entries).flat_map(|point|[(point%side) as $native*0.75 as $native,(point/side) as $native*0.75 as $native]).collect::<Vec<_>>();
        let maximum=[side as $native,side as $native];let mut index=NativeSpatialIndex::new(&[0 as $native;2],&maximum,1 as $native).unwrap();let mut old_index=physics_in_parallel::advanced::NeighborList::new(&[0 as $native;2],&maximum,1 as $native).unwrap();
        index.rebuild(&positions,entries).unwrap();old_index.rebuild(&positions,entries).unwrap();assert_eq!(index.collect_candidate_pairs(),old_index.collect_pair_candidates());
        let variants=$ledger["variants"].as_array().unwrap().iter().map(|variant|variant.as_str().unwrap()).collect::<Vec<_>>();let mut samples=Vec::new();
        for trial in 0..$ledger["trials"].as_u64().unwrap() {for offset in 0..variants.len() {
            let variant=variants[(offset+trial as usize)%variants.len()];let target=$ledger["sample_target_ns"].as_u64().unwrap();let maximum=$ledger["maximum_iterations"].as_u64().unwrap();
            let measured=match (operation,variant) {
                ("homogeneous_neighborhood_mean"|"heterogeneous_neighborhood_mean","staged")=>measure(||{black_box(&graph).mean_selected_into(black_box(&selected),black_box(&mut output),|&value|value).unwrap();black_box(&output);},target,maximum),
                ("homogeneous_neighborhood_mean"|"heterogeneous_neighborhood_mean","pip")=>measure(||{black_box(&old_graph).mean_selected_into(black_box(&selected),black_box(&mut expected),|&value|value).unwrap();black_box(&expected);},target,maximum),
                ("indexed_normal","staged")=>measure(||{for (item,value) in output.iter_mut().enumerate(){*value=black_box(random).standard_normal_as::<$native>(7,91,item as u64,0);}black_box(&output);},target,maximum),
                ("indexed_normal","pip")=>measure(||{for (item,value) in expected.iter_mut().enumerate(){*value=if stringify!($native)=="f32"{black_box(old_random).standard_normal_f32(7,91,item as u64,0) as $native}else{black_box(old_random).standard_normal(7,91,item as u64,0) as $native};}black_box(&expected);},target,maximum),
                ("spatial_rebuild","staged")=>measure(||{black_box(&mut index).rebuild(black_box(&positions),entries).unwrap();black_box(&index);},target,maximum),
                ("spatial_rebuild","pip")=>measure(||{black_box(&mut old_index).rebuild(black_box(&positions),entries).unwrap();black_box(&old_index);},target,maximum),
                _=>panic!("unregistered ledger case")
            };
            samples.push(json!({"trial":trial,"variant":variant,"measurement":measured}));
        }}
        $profiles.push(json!({"representation":stringify!($native),"entries":entries,"operation":operation,"validated":true,"variants":variants,"samples":samples}));
    }
}};}
fn main() {
    physics_in_parallel::threading::set_max_threads(Some(1)).unwrap();
    let ledger: Value = serde_json::from_slice(
        &std::fs::read(std::env::args().nth(1).expect("predeclared ledger")).unwrap(),
    )
    .unwrap();
    let mut profiles = Vec::new();
    for entries in ledger["entries"].as_array().unwrap() {
        let entries = entries.as_u64().unwrap() as usize;
        for representation in ledger["representations"].as_array().unwrap() {
            match representation.as_str().unwrap() {
                "f32" => profile!(f32, entries, ledger, profiles),
                "f64" => profile!(f64, entries, ledger, profiles),
                _ => panic!("unsupported precision"),
            }
        }
    }
    println!(
        "{}",
        json!({"profiles":profiles,"affinity":std::fs::read_to_string("/proc/self/status").unwrap().lines().filter(|line|line.starts_with("Cpus_allowed_list:")).collect::<Vec<_>>(),"memory_status":std::fs::read_to_string("/proc/self/status").unwrap().lines().filter(|line|line.starts_with("VmHWM:")||line.starts_with("VmRSS:")).collect::<Vec<_>>()})
    );
}
