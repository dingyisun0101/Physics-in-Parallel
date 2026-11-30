// Injected inside physics::tests in disposable Git archives only.
mod qualification_@REAL@ {
    use super::*;
    use std::{hint::black_box, time::Instant};

    fn make(large: bool, mode: &str) -> @RUNTIME@ {
        let mut init = initialization();
        @SET_PRECISION@
        init.initial_conditions.particles.shape = if large { vec![64, 64] } else { vec![7, 5] };
        let mut cfg = config();
        if mode == "archive" {
            cfg.physics.thermostat = None;
            cfg.physics.archive_dynamics = Some(crate::ArchiveDynamicsConfig {
                velocity_damping: 0.1, resistance: 0.2,
                positional_noise_standard_deviation: 0.03,
            });
        }
        if mode == "mask" {
            cfg.mask = Some(serde_json::from_value(serde_json::json!({
                "root":{"type":"field","mapping":"fixed_space","field":{
                    "geometry_space":{"type":"normalized"},
                    "source":{"type":"constant","weight":{"type":"keyframes","interpolation":"linear","points":[{"at":0,"value":0.2},{"at":80,"value":0.8}]}},
                    "strength":{"type":"constant","value":1.0},
                    "noise":{"type":"field","shape":[2,2],"interpolation":"linear",
                        "distribution":{"type":"uniform","minimum":0.0,"maximum":1.0},
                        "refresh":{"type":"every_iterations","interval":2},"blend":"multiply"}}},
                "effect":{"stiffness_target":9.0,"rest_length_target":0.5,"relaxation_rate":0.01}
            })).unwrap());
        }
        let mut seed = seeds();
        seed.mask = Some(17);
        @BUILD@(&init, &cfg, seed).unwrap()
    }

    fn snapshot(r: &@RUNTIME@) -> serde_json::Value {
        serde_json::json!({"particles":r.particles,"springs":r.springs,"stats":r.stats})
    }

    fn step(r: &mut @RUNTIME@, iteration: u64) {
        r.controller.step(iteration, &mut r.particles, &mut r.springs, &mut r.stats).unwrap();
    }

    #[test]
    #[ignore = "run by tests/migration/downstream.py"]
    fn downstream_qualification() {
        let timing = std::env::var("AUDIT_MODE").unwrap() == "time";
        let mut records = Vec::new();
        for mode in ["thermostat", "archive", "mask"] {
            if timing {
                // Warm the code, allocator and caller-owned pool before sampling.
                let mut warm = make(true, mode);
                for i in 0..20 { step(&mut warm, i); }
                let mut samples = Vec::new();
                let mut final_state = serde_json::Value::Null;
                for _ in 0..3 {
                    let start = Instant::now();
                    let mut r = make(true, mode);
                    let setup_ns = start.elapsed().as_nanos() as u64;
                    let start = Instant::now();
                    for i in 0..100 { step(black_box(&mut r), i); }
                    let step_ns = start.elapsed().as_nanos() as f64 / 100.0;
                    samples.push(serde_json::json!({"setup_ns":setup_ns,"step_ns":step_ns}));
                    let state = snapshot(&r);
                    if final_state.is_null() { final_state = state; }
                    else { assert_eq!(final_state, state); }
                }
                records.push(serde_json::json!({"case":mode,"samples":samples,"final":final_state}));
            } else {
                let mut r = make(false, mode);
                let mut states = vec![snapshot(&r)];
                for i in 0..256 { step(&mut r, i); states.push(snapshot(&r)); }
                records.push(serde_json::json!({"case":mode,"states":states}));
            }
        }
        std::fs::write(std::env::var("AUDIT_OUTPUT").unwrap(), serde_json::to_vec(&records).unwrap()).unwrap();
    }
}
