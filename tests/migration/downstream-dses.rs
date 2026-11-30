mod qualification_@REAL@ {
    use super::*;
    use std::{hint::black_box, time::Instant};

    fn make(sites: usize, rule: usize) -> EcosystemEnsemble {
        let config = EcosystemConfig {
            lattice: SquareLatticeGeometry::periodic(&[sites]).unwrap(),
            initial_condition: InitialStateSource::Recipe {
                recipe: InitialStateRecipe::Random {
                    distribution: DistributionSource::Inline { weights: vec![0.5, 0.5] },
                    rng: rng(10),
                },
            },
            termination: TerminationPolicy { stop_on_absorption: false, conditions: Vec::new() },
        };
        let state = config.initialize_state(&ecological_state_schema().resolve().unwrap(), 2).unwrap();
        let interaction = InteractionMatrix::from_rows(vec![vec![0.0, 0.6], vec![0.4, 0.0]]).unwrap();
        let replacement = match rule {
            0 => ReplacementConfig::Pairwise { rng: Some(rng(12)) },
            1 | 2 => ReplacementConfig::RandomTarget { exclude_source: rule == 2, rng: Some(rng(12)) },
            _ => ReplacementConfig::Seeded { seed_taxon: 1, rng: Some(rng(12)) },
        };
        let ecosystem = @CONSTRUCTOR@;
        EcosystemEnsemble::new(vec![ecosystem], pairing()).unwrap()
    }

    fn snapshot(e: &EcosystemEnsemble) -> serde_json::Value {
        let s = e.instances()[0].state();
        serde_json::json!({"iteration":s.time().iteration(),"physical_time":s.time().physical_time(),
            "space":s.payload::<Space>(SPACE_FIELD).unwrap(),
            "counts":s.payload::<Abundance>(ABUNDANCE_FIELD).unwrap()})
    }

    #[test]
    #[ignore = "run by tests/migration/downstream.py"]
    fn downstream_qualification() {
        let timing = std::env::var("AUDIT_MODE").unwrap() == "time";
        let mut records = Vec::new();
        for rule in 0..4 {
            if timing {
                let mut warm = make(16_384, rule);
                for _ in 0..10 { warm.step().unwrap(); }
                let mut samples = Vec::new();
                let mut final_state = serde_json::Value::Null;
                for _ in 0..3 {
                    let start = Instant::now();
                    let mut e = make(16_384, rule);
                    let setup_ns = start.elapsed().as_nanos() as u64;
                    let start = Instant::now();
                    for _ in 0..100 { black_box(&mut e).step().unwrap(); }
                    let step_ns = start.elapsed().as_nanos() as f64 / 100.0;
                    samples.push(serde_json::json!({"setup_ns":setup_ns,"step_ns":step_ns}));
                    let state = snapshot(&e);
                    if final_state.is_null() { final_state = state; }
                    else { assert_eq!(final_state, state); }
                }
                records.push(serde_json::json!({"case":format!("replacement_{rule}"),"samples":samples,"final":final_state}));
            } else {
                let mut e = make(257, rule);
                let mut states = vec![snapshot(&e)];
                for _ in 0..256 { e.step().unwrap(); states.push(snapshot(&e)); }
                records.push(serde_json::json!({"case":format!("replacement_{rule}"),"states":states}));
            }
        }
        // Keep the observable's arithmetic choice separate from replacement precision.
        let sites = if timing { 16_384 } else { 256 };
        let geometry = SquareLatticeGeometry::periodic(&[sites]).unwrap();
        let config: RingStatisticsConfig = serde_json::from_value(serde_json::json!({
            "correlation_distances":[1,2,4,8],"contact_bins":[{"min":1,"max":8},{"min":9,"max":128}],"strip_sites":16
            @NUMERICS@
        })).unwrap();
        let start = Instant::now();
        let reducer = RingReducer::new(config, PairingMethodConfig::power_law(1.2), &geometry).unwrap();
        let setup_ns = start.elapsed().as_nanos() as u64;
        let ring: Vec<usize> = (0..sites).map(|i| (i / 3 + i / 11) % 2).collect();
        let counts = [ring.iter().filter(|&&x|x==0).count(), ring.iter().filter(|&&x|x==1).count()];
        let result = reducer.reduce(&ring, &counts);
        if timing {
            for _ in 0..5 { black_box(reducer.reduce(&ring, &counts)); }
            let mut samples = Vec::new();
            for _ in 0..3 {
                let start = Instant::now();
                for _ in 0..30 { black_box(reducer.reduce(black_box(&ring), &counts)); }
                samples.push(serde_json::json!({"setup_ns":setup_ns,"step_ns":start.elapsed().as_nanos() as f64 / 30.0}));
            }
            records.push(serde_json::json!({"case":"ring_fft","samples":samples,"final":result}));
        } else { records.push(serde_json::json!({"case":"ring_fft","states":[result]})); }
        std::fs::write(std::env::var("AUDIT_OUTPUT").unwrap(), serde_json::to_vec(&records).unwrap()).unwrap();
    }
}
