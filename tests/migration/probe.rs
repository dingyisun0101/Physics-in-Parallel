//! Identical source compiled separately against the frozen and candidate crates.
use physics_in_parallel::prelude::basic::*;
use physics_in_parallel::prelude::models::*;
use serde_json::{Value, json};

fn bits(values: impl IntoIterator<Item = f64>) -> Vec<u64> { values.into_iter().map(f64::to_bits).collect() }

fn probe() -> Value {
    let mut records = serde_json::Map::new();
    for backend in [Backend::Dense, Backend::Sparse] {
        let a = Tensor::from_values(&[4099], backend, (0..4099).map(|i| (i % 31) as f64 / 17.0).collect()).unwrap();
        let b = a.scale(-0.75);
        records.insert(format!("tensor-{backend:?}"), json!({
            "add": bits(a.add(&b).unwrap().values()), "dot": a.dot(&b).unwrap().to_bits(),
            "sum": a.sum().to_bits(), "wire": serde_json::to_value(&a).unwrap(),
        }));
        let a32 = a.cast::<f32>().unwrap();
        records.insert(format!("f32-{backend:?}"), json!(a32.add(&a32).unwrap().values().map(f32::to_bits).collect::<Vec<_>>()));
        let wide = Tensor::from_values(&[3], backend, vec![u128::MAX, 1, (1_u128 << 100) + 7]).unwrap();
        records.insert(format!("u128-{backend:?}"), json!(serde_json::to_string(&wide).unwrap()));
    }
    let geometry = SquareLatticeGeometry::new(&[7, 5], BoundaryCondition::Reflective, Some(&[0.75, 1.25])).unwrap();
    let mut field: Vec<_> = (0..35).map(|i| (i % 7) as f64 / 9.0).collect();
    let mut scratch = vec![0.0; 35];
    for _ in 0..30 {
        geometry.laplacian(&field, 1, &mut scratch).unwrap();
        for (value, &delta) in field.iter_mut().zip(&scratch) { *value += 0.01 * delta; }
    }
    records.insert("diffusion".into(), json!(bits(field)));
    let rng = IndexedRng::new(ResolvedRng::new(17, RngMethod::IndexedSplitMix64)).unwrap();
    records.insert("rng".into(), json!((0..257).map(|i| (
        rng.unit_f64(3, 71, i, 2, 0).to_bits(), rng.standard_normal(3, 71, i, 2).to_bits(),
        rng.uniform_index(3, 71, i, 2, usize::MAX),
    )).collect::<Vec<_>>()));
    let mut pairs = PairGenerator::with_geometry(geometry, PairingMethod::IndependentUniform, 257, rng.resolved_rng()).unwrap();
    pairs.refresh_at(9);
    records.insert("pairs".into(), json!({ "source": pairs.sources().values().collect::<Vec<_>>(), "target": pairs.targets().values().collect::<Vec<_>>() }));

    let mut particles = create_template(2, 2).unwrap();
    particles.set_attribute_vector(ATTR_R, 0, &[0.25, 0.5]).unwrap();
    particles.set_attribute_vector(ATTR_R, 1, &[0.75, 0.5]).unwrap();
    set_mass(&mut particles, 0, 2.0).unwrap();
    let mut springs = SpringNetwork::new();
    springs.insert((0, 1), Spring::new(1.0, 0.4, None).unwrap()).unwrap();
    let walls = ReflectBox::new(&[0.0; 2], &[1.0; 2]).unwrap();
    let mut thermostat = LangevinThermostat::new(0.01, 0.1, rng.resolved_rng(), ParticleSelection::AliveOnly).unwrap();
    let mut integrator = SemiImplicitEuler;
    let mut trajectory = Vec::new();
    for _ in 0..100 {
        particles.attribute_mut::<f64>(ATTR_A).unwrap().fill(0.0);
        springs.apply(&mut particles, ParticleSelection::AliveOnly).unwrap();
        integrator.apply(&mut particles, 0.01).unwrap();
        walls.apply_to_particles(&mut particles).unwrap();
        thermostat.apply(&mut particles, 0.01).unwrap();
        trajectory.push((bits(particles.attribute::<f64>(ATTR_R).unwrap().values()), bits(particles.attribute::<f64>(ATTR_V).unwrap().values())));
    }
    records.insert("particle-trajectory".into(), json!(trajectory));
    records.insert("particle-wire".into(), serde_json::to_value(&particles).unwrap());
    Value::Object(records)
}

fn main() {
    let workers: usize = std::env::args().nth(1).unwrap_or_else(|| "1".into()).parse().unwrap();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
    println!("{}", pool.install(probe));
}
