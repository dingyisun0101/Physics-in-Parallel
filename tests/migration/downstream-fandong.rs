mod qualification_@REAL@ {
    use super::*;
    use std::{hint::black_box, time::Instant};
    type Real = @REAL@;

    fn make(side: usize, amplitude: Real) -> @SYSTEM@ {
        let n = side * side;
        let locations = VectorList::from_values(2, n, Backend::Dense,
            (0..n).flat_map(|i| [(i % side) as Real + 0.5, (i / side) as Real + 0.5]).collect()).unwrap();
        let graph = SpatialGraph::new(
            Domain::new([0.0 as Real;2], [side as Real;2]).unwrap(), locations,
            EdgeRule::new(1.01 as Real, 1.0 as Real).unwrap(),
            Box::new(CappedPowerLaw::new(amplitude, 2.0 as Real, 1.0 as Real).unwrap()), rng(42)).unwrap();
        let initial = (0..n).map(|i| if i%3==0 { Excited } else { Ground }).collect();
        let thresholds = (0..n).map(|i| (i%7) as Real / 9.0 as Real).collect();
        System::from_states(graph, thresholds, initial).unwrap()
    }

    fn snapshot(s: &@SYSTEM@) -> serde_json::Value {
        serde_json::json!({"iteration":s.iteration(),
            "states":s.states().iter().map(|x|*x as u8).collect::<Vec<_>>(),
            "influence_bits":s.influences().iter().map(|x|x.to_bits()).collect::<Vec<_>>(),
            "changed":s.changed_nodes()})
    }

    #[test]
    #[ignore = "run by tests/migration/downstream.py"]
    fn downstream_qualification() {
        let timing = std::env::var("AUDIT_MODE").unwrap() == "time";
        let mut records = Vec::new();
        for amplitude in [0.3 as Real, 0.7 as Real, 0.9 as Real] {
            if timing {
                let mut warm = make(128, amplitude);
                for _ in 0..20 { warm.step().unwrap(); }
                let mut samples = Vec::new();
                let mut final_state = serde_json::Value::Null;
                for _ in 0..3 {
                    let start = Instant::now();
                    let mut s = make(128, amplitude);
                    let setup_ns = start.elapsed().as_nanos() as u64;
                    let start = Instant::now();
                    for _ in 0..200 { black_box(&mut s).step().unwrap(); }
                    let step_ns = start.elapsed().as_nanos() as f64 / 200.0;
                    samples.push(serde_json::json!({"setup_ns":setup_ns,"step_ns":step_ns}));
                    let state = snapshot(&s);
                    if final_state.is_null() { final_state = state; }
                    else { assert_eq!(final_state, state); }
                }
                records.push(serde_json::json!({"case":format!("weight_{amplitude:.1}"),"samples":samples,"final":final_state}));
            } else {
                let mut s = make(9, amplitude);
                let edges: Vec<_> = s.graph().edges().map(|(pair,e)|(pair,e.weight())).collect();
                let degrees = s.graph().degrees().to_vec();
                let mut reference = s.states().to_vec();
                let mut states = Vec::new();
                for _ in 0..257 {
                    // Independent traversal of explicit edges, no PiP reduction or System::step.
                    let mut influence = vec![0.0 as Real;reference.len()];
                    for &([i,j],w) in &edges {
                        if reference[j] == Excited { influence[i] += w; }
                        if reference[i] == Excited { influence[j] += w; }
                    }
                    for (i,x) in influence.iter_mut().enumerate() {
                        if degrees[i]>0 { *x /= degrees[i] as Real; }
                    }
                    assert_eq!(s.states(), reference);
                    assert_eq!(s.influences().iter().map(|x|x.to_bits()).collect::<Vec<_>>(),
                        influence.iter().map(|x|x.to_bits()).collect::<Vec<_>>());
                    states.push(snapshot(&s));
                    reference = influence.iter().enumerate().map(|(i,&x)|
                        if x > (i%7) as Real / 9.0 as Real { Excited } else { Ground }).collect();
                    s.step().unwrap();
                }
                records.push(serde_json::json!({"case":format!("weight_{amplitude:.1}"),"states":states}));
            }
        }
        std::fs::write(std::env::var("AUDIT_OUTPUT").unwrap(), serde_json::to_vec(&records).unwrap()).unwrap();
    }
}
