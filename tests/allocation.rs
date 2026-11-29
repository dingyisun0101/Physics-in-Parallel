//! Allocation regression for the reusable dense public operations.
use physics_in_parallel::math::{Backend, Matrix, Tensor};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct Counting;
thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
}
fn count() {
    let _ = ACTIVE.try_with(|active| {
        if active.get() {
            let _ = COUNT.try_with(|count| count.set(count.get() + 1));
        }
    });
}
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: forwarding the allocator's original layout.
        unsafe { System.alloc(layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        count();
        // SAFETY: forwarding the original valid allocation and requested size.
        unsafe { System.realloc(pointer, layout, size) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: forwarding the matching allocator and layout.
        unsafe { System.dealloc(pointer, layout) }
    }
}
#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn extracted_primitives_reuse_storage() {
    use physics_in_parallel::{
        math::CountedLabels,
        models::{ParticleSelection, create_template},
        space::NeighborGraph,
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            let graph =
                NeighborGraph::new(20_003, (1..20_003).map(|j| ([j - 1, j], 0.25_f64))).unwrap();
            let states = vec![true; 20_003];
            let mut output = vec![0.0; states.len()];
            let mut labels = CountedLabels::new(vec![0; 1000], 2).unwrap();
            let mut particles = create_template(2, 1000).unwrap();
            graph
                .mean_selected_into(&states, &mut output, |s| *s)
                .unwrap();
            COUNT.set(0);
            ACTIVE.set(true);
            for site in 0..1000 {
                labels.replace(site, 1).unwrap();
            }
            graph
                .mean_selected_into(&states, &mut output, |s| *s)
                .unwrap();
            particles.clear_acceleration().unwrap();
            let selected = particles
                .selection_flags(ParticleSelection::AliveAndMovable)
                .unwrap()
                .filter(|x| *x)
                .count();
            ACTIVE.set(false);
            assert_eq!(COUNT.get(), 0);
            assert_eq!(selected, 1000);
            assert_eq!(labels.counts(), &[0, 1000]);
        });
}

#[test]
fn prepared_f32_diffusion_and_integer_updates_reuse_all_storage() {
    use physics_in_parallel::formulation::{Model, Prepared, Representation, laplacian};
    use physics_in_parallel::space::SquareLatticeGeometry;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let geometry = SquareLatticeGeometry::periodic(&[101, 103]).unwrap();
        let mut model = Model::new();
        let u = model.field("u", &[101, 103], vec![0.5; 101 * 103]).unwrap();
        let count = model.counts("count", &[1], [0]).unwrap();
        let v = model
            .field("v", &[101, 103], vec![0.25; 101 * 103])
            .unwrap();
        let mut prepared = model
            .evolve(u, (u + 0.0) + 0.01 * laplacian(u, &geometry))
            .evolve(
                v,
                v + 0.01 * (laplacian(u, &geometry) - laplacian(v, &geometry)),
            )
            .evolve(count, count + 1)
            .prepare_with(Representation::F32.with_count::<u16>())
            .unwrap();
        prepared.advance(1);
        COUNT.set(0);
        ACTIVE.set(true);
        prepared.advance(100);
        ACTIVE.set(false);
        assert_eq!(COUNT.get(), 0);
        assert_eq!(prepared.field(count).unwrap().get(&[0]).unwrap(), 101_u16);
        assert_eq!(prepared.field(u).unwrap().get(&[0, 0]).unwrap(), 0.5_f32);
        assert_eq!(prepared.field(v).unwrap().get(&[0, 0]).unwrap(), 0.25_f32);
    });
}

#[test]
fn warmed_dense_outputs_do_not_allocate() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let a = Tensor::filled(&[100_003], Backend::Dense, 2.0_f64).unwrap();
        let b = a.clone();
        let mut out = a.clone();
        let matrix = Matrix::filled(5, 7, Backend::Dense, 2.0_f64).unwrap();
        let rhs = Matrix::filled(7, 3, Backend::Dense, 3.0_f64).unwrap();
        let mut product = Matrix::zeros(5, 3, Backend::Dense).unwrap();
        a.add_into(&b, &mut out).unwrap();
        matrix.matmul_into(&rhs, &mut product).unwrap();
        COUNT.set(0);
        ACTIVE.set(true);
        out.fill(1.0);
        out.map_in_place(|x| x + 1.0);
        a.add_into(&b, &mut out).unwrap();
        matrix.matmul_into(&rhs, &mut product).unwrap();
        ACTIVE.set(false);
        assert_eq!(COUNT.get(), 0);
        assert_eq!(product.get(0, 0).unwrap(), 42.0);
    });
}

#[test]
fn spatial_refresh_reuses_storage() {
    use physics_in_parallel::rng::{ResolvedRng, RngMethod};
    use physics_in_parallel::space::{
        ContinuousBoundary, KernelType, PairGenerator, PairingMethod, ReflectBox, SourceMode,
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let boundary = ReflectBox::new(&[0.0; 3], &[1.0; 3]).unwrap();
        let mut positions = vec![2.25; 30_000];
        let mut velocities = vec![1.0; 30_000];
        boundary
            .apply_positions_velocities(&mut positions, &mut velocities)
            .unwrap();
        for method in [
            PairingMethod::IndependentUniform,
            PairingMethod::Kernel {
                kernel: KernelType::NearestNeighbor { dimension: 3 },
                sources: SourceMode::RandomUniform,
            },
            PairingMethod::Kernel {
                kernel: KernelType::UniformDistance { l: 3.0, c: 1.0 },
                sources: SourceMode::RandomUniform,
            },
        ] {
            let mut generator = PairGenerator::new(
                &[8, 9, 10],
                method.clone(),
                10_000,
                ResolvedRng::new(3, RngMethod::IndexedSplitMix64),
            )
            .unwrap();
            generator.refresh_at(7);
            let expected: Vec<_> = generator.targets().values().collect();
            COUNT.set(0);
            ACTIVE.set(true);
            generator.refresh_at(7);
            boundary
                .apply_positions_velocities(&mut positions, &mut velocities)
                .unwrap();
            ACTIVE.set(false);
            assert_eq!(COUNT.get(), 0, "{method:?}");
            assert_eq!(generator.targets().values().collect::<Vec<_>>(), expected);
            for ((source, displacement), target) in generator
                .sources()
                .values()
                .zip(generator.displacements().values())
                .zip(generator.targets().values())
            {
                assert_eq!(source + displacement, target);
            }
        }
    });
}

#[test]
fn on_demand_pairs_and_exact_count_shuffle_do_not_allocate() {
    use physics_in_parallel::prelude::basic::*;
    let rng = ResolvedRng::new(41, RngMethod::IndexedSplitMix64);
    let sampler = PairSampler::with_geometry(
        SquareLatticeGeometry::periodic(&[101, 103, 107]).unwrap(),
        PairingMethod::Mixture {
            components: vec![
                (
                    PairingMethod::Kernel {
                        kernel: KernelType::PowerLaw {
                            c: 1.0,
                            l: 30.0,
                            mu: 1.6,
                        },
                        sources: SourceMode::RandomUniform,
                    },
                    0.8,
                ),
                (PairingMethod::IndependentUniform, 0.2),
            ],
        },
        rng,
    )
    .unwrap();
    let mut source = [0; 3];
    let mut displacement = [0; 3];
    let mut target = [0; 3];
    let mut sites = vec![0_u8; 1000];
    COUNT.set(0);
    ACTIVE.set(true);
    let mut checksum = 0;
    for index in 0..1000 {
        let (s, t) = sampler.pair_at(7, index).unwrap();
        checksum ^= s ^ t;
        sampler
            .pair_into(7, index, &mut source, &mut displacement, &mut target)
            .unwrap();
    }
    fill_with_counts(&mut sites, &[(0, 950), (1, 50)], rng, 7).unwrap();
    ACTIVE.set(false);
    std::hint::black_box((checksum, source, displacement, target));
    assert_eq!(COUNT.get(), 0);
    assert_eq!(sites.iter().filter(|v| **v == 1).count(), 50);
}

#[test]
fn dense_particle_step_and_observation_borrow_columns() {
    use physics_in_parallel::prelude::models::*;
    use physics_in_parallel::rng::{ResolvedRng, RngMethod};
    use physics_in_parallel::space::ReflectBox;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let mut particles = create_template(3, 10_000).unwrap();
        let boundary = ReflectBox::new(&[0.0; 3], &[1.0; 3]).unwrap();
        let mut thermostat = LangevinThermostat::new(
            1.0,
            0.5,
            ResolvedRng::new(5, RngMethod::IndexedSplitMix64),
            ParticleSelection::AliveOnly,
        )
        .unwrap();
        ExplicitEuler.apply(&mut particles, 0.01).unwrap();
        thermostat.apply(&mut particles, 0.01).unwrap();
        COUNT.set(0);
        ACTIVE.set(true);
        ExplicitEuler.apply(&mut particles, 0.01).unwrap();
        SemiImplicitEuler.apply(&mut particles, 0.01).unwrap();
        thermostat.apply(&mut particles, 0.01).unwrap();
        boundary.apply_to_particles(&mut particles).unwrap();
        let result = kinetic_summary(&particles, ParticleSelection::AliveOnly).unwrap();
        set_mass(&mut particles, 0, 2.0).unwrap();
        ACTIVE.set(false);
        assert_eq!(COUNT.get(), 0);
        assert!(result.energy.is_finite());
    });
}

#[test]
fn force_application_and_pair_replacement_do_not_allocate_dense_scratch() {
    use physics_in_parallel::prelude::models::*;
    let mut particles = create_template(3, 10_000).unwrap();
    let law = Spring::new(1.0, 1.0, None).unwrap();
    let mut springs = SpringNetwork::new();
    springs
        .insert_many((0..9999).map(|i| ((i, i + 1), law)))
        .unwrap();
    springs
        .apply(&mut particles, ParticleSelection::All)
        .unwrap();
    COUNT.set(0);
    ACTIVE.set(true);
    for _ in 0..100 {
        springs.insert((1, 0), law).unwrap();
        assert!(springs.get((0, 1)).is_some());
    }
    springs
        .apply(&mut particles, ParticleSelection::All)
        .unwrap();
    ACTIVE.set(false);
    assert_eq!(COUNT.get(), 0);
}

#[test]
fn indexed_dense_random_fill_reuses_storage_and_validates_before_writing() {
    use physics_in_parallel::prelude::basic::*;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let mut tensor = Tensor::zeros(&[20_003], Backend::Dense).unwrap();
        let mut filler = TensorRandFiller::new(
            RandType::Uniform {
                low: 0.0,
                high: 1.0,
            },
            ResolvedRng::new(9, RngMethod::IndexedSplitMix64),
        )
        .unwrap();
        filler.fill_at(&mut tensor, 4, 5).unwrap();
        let expected: Vec<f64> = tensor.values().collect();
        COUNT.set(0);
        ACTIVE.set(true);
        filler.fill_at(&mut tensor, 4, 5).unwrap();
        ACTIVE.set(false);
        assert_eq!(COUNT.get(), 0);
        assert_eq!(tensor.values().collect::<Vec<_>>(), expected);
        filler.set_kind(RandType::Uniform {
            low: 2.0,
            high: 1.0,
        });
        assert!(filler.fill_at(&mut tensor, 4, 5).is_err());
        assert_eq!(tensor.values().collect::<Vec<_>>(), expected);
    });
}

#[test]
fn warmed_occupied_neighbor_rebuild_has_no_particle_dependent_allocations() {
    use physics_in_parallel::advanced::NeighborList;
    let positions: Vec<_> = (0..30_000).map(|index| (index / 3) as f64 * 0.2).collect();
    let mut neighbors = NeighborList::new(&[0.0; 3], &[10_000.0; 3], 1.0).unwrap();
    neighbors.rebuild(&positions, 10_000).unwrap();
    COUNT.set(0);
    ACTIVE.set(true);
    neighbors.rebuild(&positions, 10_000).unwrap();
    ACTIVE.set(false);
    assert_eq!(COUNT.get(), 0);
    let mut pairs = 0;
    COUNT.set(0);
    ACTIVE.set(true);
    neighbors.for_each_pair_candidate(|_, _| pairs += 1);
    ACTIVE.set(false);
    assert_eq!(
        COUNT.get(),
        2,
        "only the two dimension-sized coordinate buffers"
    );
    assert!(pairs > 0);
}
