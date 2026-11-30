//! Representation bounds, one-time binding and independent native-real references.
use physics_in_parallel::{
    math::scalar::{RealPrecision, UnsignedWidth},
    math::{Backend, ConservedCounts, CountedLabels, Scalar, Tensor, UnsignedValues},
    models::{
        Integrator, LangevinThermostat, ParticleSelection, SemiImplicitEuler, Spring,
        SpringNetwork, Thermostat, create_template_with,
    },
    rng::{IndexedRng, ResolvedRng, RngMethod},
    space::{ContinuousBoundary, NeighborGraph, ReflectBox},
};

#[test]
fn lifetime_bounds_select_storage_and_survive_restoration() {
    for (maximum, width) in [
        (255, UnsignedWidth::U8),
        (256, UnsignedWidth::U16),
        (65535, UnsignedWidth::U16),
        (65536, UnsignedWidth::U32),
        (u32::MAX as u128 + 1, UnsignedWidth::U64),
        (u64::MAX as u128 + 1, UnsignedWidth::U128),
    ] {
        let values = UnsignedValues::new(vec![0_u8, 1], maximum).unwrap();
        assert_eq!(values.width(), width);
        let restored: UnsignedValues =
            serde_json::from_str(&serde_json::to_string(&values).unwrap()).unwrap();
        assert_eq!(restored.maximum(), maximum);
        assert_eq!(restored.width(), width);
    }
    let counts = ConservedCounts::new(vec![200_u16, 100]).unwrap();
    assert_eq!(counts.width(), UnsignedWidth::U16);
    let restored: ConservedCounts = serde_json::from_str("[200,100]").unwrap();
    assert_eq!(restored.width(), UnsignedWidth::U16);
    assert_eq!(restored.maximum(), 300);
    assert!(restored.try_clone_as::<u8>().is_err());
    let defaults: physics_in_parallel::math::NumericalRequirements =
        serde_json::from_str("{}").unwrap();
    assert_eq!(defaults.real_precision(), RealPrecision::Single);
    assert!(
        serde_json::from_str::<physics_in_parallel::math::NumericalRequirements>(
            "{\"decimal_digits\":16}"
        )
        .is_err()
    );
    assert_eq!(
        RealPrecision::for_decimal_digits(6),
        Some(RealPrecision::Single)
    );
    assert_eq!(
        RealPrecision::for_decimal_digits(12),
        Some(RealPrecision::Double)
    );
    assert_eq!(RealPrecision::for_decimal_digits(16), None);
}

#[test]
fn consuming_and_copying_casts_preserve_objects_and_future_capacity() {
    let values = Tensor::from_values(&[2], Backend::Dense, vec![1_i64, 255]).unwrap();
    let copy = values.try_clone_as::<u8>().unwrap();
    assert_eq!(values.values().collect::<Vec<_>>(), [1, 255]);
    assert_eq!(copy.values().collect::<Vec<_>>(), [1, 255]);
    let moved = copy.try_cast::<u16>().unwrap();
    assert_eq!(moved.values().collect::<Vec<_>>(), [1, 255]);
    let field =
        CountedLabels::new(vec![0; 150].into_iter().chain(vec![1; 150]).collect(), 2).unwrap();
    assert!(field.try_clone_as::<u8, u8>().is_err());
    let compact = field.try_clone_as::<u8, u16>().unwrap();
    assert_eq!(compact.counts(), [150, 150]);
    assert_eq!(field.counts(), [150, 150]);
    assert!(f64::MAX.try_cast::<f32>().is_err());
}

#[test]
fn native_single_precision_particle_path_matches_independent_arithmetic() {
    let mut particles = create_template_with::<f32>(1, 2).unwrap();
    particles
        .particle_columns_mut::<f32>()
        .set_position(1, &[1.0])
        .unwrap();
    let mut springs = SpringNetwork::<f32>::new();
    springs
        .insert((0, 1), Spring::new(2.0, 0.5, None).unwrap())
        .unwrap();
    springs
        .apply(&mut particles, ParticleSelection::AliveOnly)
        .unwrap();
    SemiImplicitEuler.apply(&mut particles, 0.125_f32).unwrap();
    assert_eq!(
        particles
            .particle_columns::<f32>()
            .velocities()
            .unwrap()
            .values()
            .collect::<Vec<_>>(),
        [0.125, -0.125]
    );
    assert_eq!(
        particles
            .particle_columns::<f32>()
            .positions()
            .unwrap()
            .values()
            .collect::<Vec<_>>(),
        [0.015625, 0.984375]
    );
    assert!(particles.positions().is_err());
    let copy = particles.try_clone_as::<f64>().unwrap();
    assert_eq!(
        copy.positions().unwrap().values().collect::<Vec<_>>(),
        [0.015625, 0.984375]
    );
    use physics_in_parallel::advanced::PhysObjAdvanced;
    for label in particles.attributes().labels() {
        assert_eq!(
            particles.attributes().id_of(label).unwrap(),
            copy.attributes().id_of(label).unwrap()
        );
    }
    let boundary = ReflectBox::<f32>::new(&[0.0], &[1.0]).unwrap();
    let (mut r, mut v) = ([-0.25_f32], [-0.5_f32]);
    boundary.apply_position_velocity(&mut r, &mut v).unwrap();
    assert_eq!((r, v), ([0.25], [0.5]));
}

#[test]
fn single_precision_thermostat_has_native_mapping_and_cast_retains_replay_counter() {
    let config = ResolvedRng::new(91, RngMethod::IndexedSplitMix64);
    let rng = IndexedRng::new(config).unwrap();
    let mut particles = create_template_with::<f32>(1, 1).unwrap();
    particles
        .particle_columns_mut::<f32>()
        .set_velocity(0, &[0.75])
        .unwrap();
    let mut thermostat =
        LangevinThermostat::new(0.4_f32, 0.2, config, ParticleSelection::AliveOnly).unwrap();
    let domain = physics_in_parallel::rng::domains::LANGEVIN_NORMAL;
    let c = (-0.2_f32 * 0.125).exp();
    let sigma = (0.4_f32 * (1.0 - c * c).max(0.0)).sqrt();
    let expected = c * 0.75 + sigma * rng.standard_normal_f32(0, domain, 0, 0);
    thermostat.apply(&mut particles, 0.125).unwrap();
    let actual = particles
        .particle_columns::<f32>()
        .velocities()
        .unwrap()
        .get(0, 0)
        .unwrap();
    assert_eq!(actual.to_bits(), expected.to_bits());
    let copy = thermostat.try_clone_as::<f64>().unwrap();
    assert_eq!(copy.step_counter(), 1);
    assert_eq!(thermostat.step_counter(), 1);
    assert_eq!(copy.resolved_rng(), config);
    for i in 0..1000 {
        assert!((0.0..1.0).contains(&rng.unit_f32(0, 7, i, 0, 0)));
    }
}

#[test]
fn native_particle_trajectories_match_scalar_references_bit_for_bit() {
    // Three unequal masses and a triangle exercise accumulation, integration,
    // stochastic state and rounding at every step in each representation.
    macro_rules! check {
        ($real:ty) => {{
            let mut r: [[$real; 2]; 3] = [[0.2, 0.1], [1.3, -0.2], [-0.1, 1.1]];
            let mut v: [[$real; 2]; 3] = [[0.03, -0.02], [-0.01, 0.04], [0.02, 0.01]];
            let masses: [$real; 3] = [0.7, 1.3, 2.1];
            let dt: $real = 0.003;
            let temperature: $real = 0.04;
            let friction: $real = 0.2;
            let c = (-friction * dt).exp();
            let edges: [(usize, usize, $real, $real); 3] =
                [(0, 1, 1.7, 0.8), (0, 2, 2.3, 0.9), (1, 2, 1.1, 1.2)];
            let config = ResolvedRng::new(927, RngMethod::IndexedSplitMix64);
            let random = IndexedRng::new(config).unwrap();
            let mut particles = create_template_with::<$real>(2, 3).unwrap();
            for i in 0..3 {
                physics_in_parallel::models::set_mass(&mut particles, i, masses[i]).unwrap();
                let mut columns = particles.particle_columns_mut::<$real>();
                columns.set_position(i, &r[i]).unwrap();
                columns.set_velocity(i, &v[i]).unwrap();
            }
            let mut network = SpringNetwork::<$real>::new();
            for &(i, j, k, rest) in &edges {
                network
                    .insert((i, j), Spring::new(k, rest, None).unwrap())
                    .unwrap();
            }
            let mut thermostat = LangevinThermostat::new(
                temperature,
                friction,
                config,
                ParticleSelection::AliveOnly,
            )
            .unwrap();
            for step in 0..512 {
                let mut a = [[0.0 as $real; 2]; 3];
                for &(i, j, k, rest) in &edges {
                    let dx = r[i][0] - r[j][0];
                    let dy = r[i][1] - r[j][1];
                    let length = (dx * dx + dy * dy).sqrt();
                    let scale = -k * (length - rest) / length;
                    for axis in 0..2 {
                        let force = (r[i][axis] - r[j][axis]) * scale;
                        a[i][axis] += force * (1.0 / masses[i]);
                        a[j][axis] -= force * (1.0 / masses[j]);
                    }
                }
                for i in 0..3 {
                    let sigma = (temperature * (1.0 / masses[i]) * (1.0 - c * c).max(0.0)).sqrt();
                    for axis in 0..2 {
                        v[i][axis] += a[i][axis] * dt;
                        r[i][axis] += v[i][axis] * dt;
                        v[i][axis] = c * v[i][axis]
                            + sigma
                                * random.standard_normal_as::<$real>(
                                    step,
                                    physics_in_parallel::rng::domains::LANGEVIN_NORMAL,
                                    i as u64,
                                    axis as u64,
                                );
                    }
                }
                particles
                    .particle_columns_mut::<$real>()
                    .clear_acceleration()
                    .unwrap();
                network
                    .apply(&mut particles, ParticleSelection::AliveOnly)
                    .unwrap();
                SemiImplicitEuler.apply(&mut particles, dt).unwrap();
                thermostat.apply(&mut particles, dt).unwrap();
                let columns = particles.particle_columns::<$real>();
                assert_eq!(
                    columns
                        .positions()
                        .unwrap()
                        .values()
                        .map(<$real>::to_bits)
                        .collect::<Vec<_>>(),
                    r.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "position step {step}"
                );
                assert_eq!(
                    columns
                        .velocities()
                        .unwrap()
                        .values()
                        .map(<$real>::to_bits)
                        .collect::<Vec<_>>(),
                    v.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "velocity step {step}"
                );
            }
            assert_eq!(thermostat.step_counter(), 512);
        }};
    }
    check!(f32);
    check!(f64);
}

#[test]
fn converted_graph_rebuilds_a_native_reduction_without_changing_source() {
    let graph = NeighborGraph::new(3, [([0, 1], 0.25_f64), ([1, 2], 0.75)]).unwrap();
    let single = graph.try_clone_as::<f32>().unwrap();
    let mut output = [0_f32; 3];
    single
        .weighted_sum_into(&[1.0, 2.0, 3.0], &mut output)
        .unwrap();
    assert_eq!(output, [0.5, 2.5, 1.5]);
    assert_eq!(graph.edge_count(), 2);
}

#[test]
fn prepared_cast_is_an_independent_owned_computation_with_exact_integer_state() {
    use physics_in_parallel::formulation::{Model, Prepared, Representation};
    let mut model = Model::new();
    let x = model.field("x", &[2], [1.0, 2.0]).unwrap();
    let n = model.counts("n", &[1], [1_u128 << 100]).unwrap();
    let model = model.evolve(x, x + 0.25).evolve(n, n + 1);
    let mut original = model
        .prepare_with(Representation::F64.with_count::<u128>())
        .unwrap();
    original.advance(3);
    assert!(
        original
            .try_clone_as::<Representation<f32, i64, u32>>()
            .is_err()
    );
    let mut copied = original
        .try_clone_as::<Representation<f32, i64, u128>>()
        .unwrap();
    assert_eq!(copied.steps(), 3);
    assert_eq!(
        copied.field(n).unwrap().get(&[0]).unwrap(),
        (1_u128 << 100) + 3
    );
    drop(original);
    copied.advance(2);
    assert_eq!(
        copied.field(x).unwrap().values().collect::<Vec<_>>(),
        [2.25_f32, 3.25]
    );
    let converted = copied.try_cast::<Representation<f64, i32, u128>>().unwrap();
    assert_eq!(converted.steps(), 5);
    assert_eq!(
        converted.field(n).unwrap().get(&[0]).unwrap(),
        (1_u128 << 100) + 5
    );
}

#[test]
fn natural_preparation_defaults_to_single_precision() {
    use physics_in_parallel::formulation::{Model, Prepared};
    let mut model = Model::new();
    let x = model.field("x", &[1], [1.0]).unwrap();
    let mut prepared = model.evolve(x, x + 0.1).prepare().unwrap();
    let mut expected = 1.0_f32;
    for _ in 0..100 {
        expected += 0.1_f32;
    }
    prepared.advance(100);
    let actual: &Tensor<f32> = prepared.field(x).unwrap();
    assert_eq!(actual.get(&[0]).unwrap().to_bits(), expected.to_bits());
}

#[test]
fn requirements_account_for_value_range_before_binding() {
    use physics_in_parallel::math::NumericalRequirements;
    let requirements = NumericalRequirements::default();
    assert_eq!(
        requirements.real_precision_for([0.0, 0.1, 42.0]),
        RealPrecision::Single
    );
    assert_eq!(
        requirements.real_precision_for([1e40]),
        RealPrecision::Double
    );
    assert_eq!(
        requirements.real_precision_for([1e-50]),
        RealPrecision::Double
    );
    assert_eq!(
        requirements.real_precision_for([1.6e-45]),
        RealPrecision::Double
    );
}

#[test]
fn widening_a_prepared_object_preserves_its_bound_constants() {
    use physics_in_parallel::formulation::{Model, Prepared, Representation};
    let mut model = Model::new();
    let x = model.field("x", &[1], [0.0]).unwrap();
    let single = model.evolve(x, x + 0.1).prepare().unwrap();
    let mut wider = single.try_clone_as::<Representation<f64>>().unwrap();
    wider.advance(1);
    assert_eq!(
        wider.field(x).unwrap().get(&[0]).unwrap(),
        f64::from(0.1_f32)
    );
}

#[test]
fn boundary_casts_reject_collapsed_geometry_without_mutating_source() {
    let original = ReflectBox::new(&[1.0_f64], &[1.0_f64.next_up()]).unwrap();
    assert!(original.try_clone_as::<f32>().is_err());
    assert_eq!(original.max(), &[1.0_f64.next_up()]);
    let ordinary = ReflectBox::new(&[0.0_f64], &[2.0]).unwrap();
    let converted = ordinary.try_cast::<f32>().unwrap();
    assert_eq!(converted.max(), &[2.0_f32]);
}

#[test]
fn stateful_random_fill_supports_every_integer_width_with_checked_bounds() {
    use physics_in_parallel::prelude::basic::{RandType, TensorRandFiller};
    macro_rules! check { ($($ty:ty),*) => {$(
        let config=ResolvedRng::new(19,RngMethod::Pcg64);
        let mut a=Tensor::<$ty>::zeros(&[1003],Backend::Dense).unwrap();
        let mut b=a.clone();
        let mut first=TensorRandFiller::new(RandType::UniformInt {low:0,high:17},config).unwrap();
        let mut second=TensorRandFiller::new(RandType::UniformInt {low:0,high:17},config).unwrap();
        first.fill(&mut a).unwrap(); second.fill(&mut b).unwrap();
        assert_eq!(a.values().collect::<Vec<_>>(),b.values().collect::<Vec<_>>());
        assert!(a.values().all(|value|value<=17));
        assert!(a.values().any(|value|value>0));
        TensorRandFiller::new(RandType::Bernoulli {p:1.0},config).unwrap().fill(&mut a).unwrap();
        assert!(a.values().all(|value|value==1));
    )*}; }
    check!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
    let mut output = Tensor::filled(&[10], Backend::Dense, 7_i8).unwrap();
    let mut bad = TensorRandFiller::new(
        RandType::UniformInt { low: 0, high: 128 },
        ResolvedRng::new(19, RngMethod::Pcg64),
    )
    .unwrap();
    assert!(bad.fill(&mut output).is_err());
    assert!(output.values().all(|value| value == 7));
}
