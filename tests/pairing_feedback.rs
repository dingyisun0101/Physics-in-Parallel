//! Behavioral regressions for the user-feedback pairing and sampling contracts.
use physics_in_parallel::prelude::advanced::{Kernel, PowerLawKernel, UniformDistanceKernel};
use physics_in_parallel::prelude::basic::*;
use physics_in_parallel::rng::domains;
use rayon::prelude::*;
use std::collections::BTreeMap;

fn rng() -> ResolvedRng {
    ResolvedRng::new(71, RngMethod::IndexedSplitMix64)
}
fn radial() -> PairingMethod {
    PairingMethod::Kernel {
        kernel: KernelType::PowerLaw {
            c: 1.0,
            l: 4.0,
            mu: 2.0,
        },
        sources: SourceMode::RandomUniform,
    }
}
fn nearest(rank: usize) -> PairingMethod {
    PairingMethod::Kernel {
        kernel: KernelType::NearestNeighbor { dimension: rank },
        sources: SourceMode::Origin,
    }
}

#[test]
fn rank_one_preserves_the_4_1_1_radial_mapping() {
    // Captured 4.1.1 algorithm: same legacy domains, sign coordinate, inverse
    // CDF arithmetic, and signed truncation. No new sampler helper is used.
    for seed in [0, 17, u64::MAX] {
        let resolved = ResolvedRng::new(seed, RngMethod::IndexedSplitMix64);
        let key = IndexedRng::new(resolved).unwrap();
        for kernel in [
            KernelType::PowerLaw {
                c: 1.0,
                l: 500.0,
                mu: 0.6,
            },
            KernelType::PowerLaw {
                c: 1.0,
                l: 500.0,
                mu: 2.0,
            },
            KernelType::PowerLaw {
                c: 1.2,
                l: 3.9,
                mu: 1.6,
            },
            KernelType::UniformDistance { c: 0.0, l: 1.0 },
            KernelType::UniformDistance { c: 1.0, l: 500.0 },
        ] {
            let mut pairs = PairGenerator::new(
                &[1001],
                PairingMethod::Kernel {
                    kernel,
                    sources: SourceMode::RandomUniform,
                },
                513,
                resolved,
            )
            .unwrap();
            for sweep in [0, 7, u64::MAX] {
                pairs.refresh_at(sweep);
                for i in 0..513 {
                    let u = key.unit_f64(sweep, 0xbeb3_9487_4b9c_a7f5, i as u64, 0, 0);
                    let length = match kernel {
                        KernelType::PowerLaw { c, l, mu } => (u * (l.powf(-mu) - c.powf(-mu))
                            + c.powf(-mu))
                        .powf(-1.0 / mu)
                        .max(c),
                        KernelType::UniformDistance { c, l } => c + (l - c) * u,
                        _ => unreachable!(),
                    };
                    let sign = if key
                        .uniform_index(sweep, 0x64a4_a4fe_1a89_827d, i as u64, 0, 2)
                        .unwrap()
                        == 0
                    {
                        -1.0
                    } else {
                        1.0
                    };
                    let source = key
                        .uniform_index(sweep, 0x20dd_7f45_5d92_4a31, i as u64, 0, 1001)
                        .unwrap() as isize;
                    let displacement = (sign * length) as isize;
                    assert_eq!(pairs.source(i), &[source]);
                    assert_eq!(pairs.displacement_values()[i], displacement);
                    assert_eq!(pairs.target(i), &[source + displacement]);
                }
            }
        }
    }
}

#[test]
fn radial_moves_are_nonzero_and_preserve_lattice_symmetry() {
    for rank in [1, 2, 3, 5, 8] {
        for kernel in [
            KernelType::PowerLaw {
                c: 1.0,
                l: 1.3,
                mu: 2.0,
            },
            KernelType::UniformDistance { c: 1.0, l: 1.3 },
        ] {
            let mut pairs = PairGenerator::new(
                &vec![7; rank],
                PairingMethod::Kernel {
                    kernel,
                    sources: SourceMode::Origin,
                },
                4096,
                rng(),
            )
            .unwrap();
            pairs.refresh_at(19);
            assert!(
                pairs
                    .displacement_values()
                    .chunks_exact(rank)
                    .all(|row| row.iter().any(|v| *v != 0))
            );
        }
    }
    let mut pairs = PairGenerator::new(&[17, 17], radial(), 200_000, rng()).unwrap();
    pairs.refresh_at(13);
    let mut frequencies = BTreeMap::<(isize, isize), usize>::new();
    for row in pairs.displacement_values().as_chunks::<2>().0 {
        *frequencies.entry((row[0], row[1])).or_default() += 1;
    }
    // Sign changes and axis permutations relate equal-radius vectors. They do
    // not require equal probabilities for axial and diagonal vectors.
    for &(x, y) in &[(1, 0), (1, 1), (2, 0), (2, 1)] {
        let orbit: std::collections::BTreeSet<_> = [
            (x, y),
            (-x, y),
            (x, -y),
            (-x, -y),
            (y, x),
            (-y, x),
            (y, -x),
            (-y, -x),
        ]
        .into();
        let mean = orbit
            .iter()
            .map(|p| frequencies.get(p).copied().unwrap_or(0))
            .sum::<usize>() as f64
            / orbit.len() as f64;
        for p in orbit {
            let count = frequencies.get(&p).copied().unwrap_or(0) as f64;
            assert!(
                (count - mean).abs() < 8.0 * mean.sqrt(),
                "orbit={x},{y}, member={p:?}"
            );
        }
    }
}

#[test]
fn rounding_error_obeys_the_geometric_bound_in_two_dimensions() {
    let kernel = PowerLawKernel::try_new(500.0, 1.0, 2.0).unwrap();
    let mut pairs = PairGenerator::new(
        &[1001, 1001],
        PairingMethod::Kernel {
            kernel: kernel.kind(),
            sources: SourceMode::Origin,
        },
        10_000,
        rng(),
    )
    .unwrap();
    pairs.refresh_at(3);
    for (i, row) in pairs
        .displacement_values()
        .as_chunks::<2>()
        .0
        .iter()
        .enumerate()
    {
        let sampled = kernel.sample_indexed(rng(), 3, i as u64).unwrap();
        let realized = (row[0] as f64).hypot(row[1] as f64);
        assert!((realized - sampled).abs() <= 2.0_f64.sqrt() / 2.0 + 1e-12);
    }
}

#[test]
fn buffered_random_access_and_parallel_iteration_agree_for_every_boundary() {
    for boundary in [
        BoundaryCondition::Periodic,
        BoundaryCondition::Reflective,
        BoundaryCondition::Neumann,
    ] {
        for rank in [1, 2, 3, 5] {
            let geometry = SquareLatticeGeometry::new(&vec![7; rank], boundary, None).unwrap();
            for method in [PairingMethod::IndependentUniform, nearest(rank), radial()] {
                let sampler =
                    PairSampler::with_geometry(geometry.clone(), method.clone(), rng()).unwrap();
                let mut pairs =
                    PairGenerator::with_geometry(geometry.clone(), method, 1025, rng()).unwrap();
                for sweep in [0, 17, u64::MAX] {
                    pairs.refresh_at(sweep);
                    let expected: Vec<_> = (0..1025)
                        .map(|i| {
                            assert_eq!(
                                pairs.sources_flat()[i],
                                geometry.flat_index(pairs.source(i))
                            );
                            assert_eq!(
                                pairs.targets_flat().unwrap()[i],
                                geometry.flat_index(pairs.target(i))
                            );
                            (pairs.sources_flat()[i], pairs.targets_flat().unwrap()[i])
                        })
                        .collect();
                    for workers in [1, 4] {
                        rayon::ThreadPoolBuilder::new()
                            .num_threads(workers)
                            .build()
                            .unwrap()
                            .install(|| {
                                assert_eq!(
                                    sampler.par_pairs(sweep, 1025).unwrap().collect::<Vec<_>>(),
                                    expected
                                );
                            });
                    }
                    for i in [1024, 0, 12, 17, 1] {
                        assert_eq!(sampler.pair_at(sweep, i as u64).unwrap(), expected[i]);
                        let mut s = vec![0; rank];
                        let mut d = vec![0; rank];
                        let mut t = vec![0; rank];
                        sampler
                            .pair_into(sweep, i as u64, &mut s, &mut d, &mut t)
                            .unwrap();
                        assert_eq!(s, pairs.source(i));
                        assert_eq!(t, pairs.target(i));
                        assert_eq!(d, &pairs.displacement_values()[i * rank..(i + 1) * rank]);
                    }
                }
            }
        }
    }
}

#[test]
fn mixture_selection_has_an_independent_indexed_coordinate() {
    let geometry = SquareLatticeGeometry::periodic(&[101]).unwrap();
    let local = PairSampler::with_geometry(geometry.clone(), nearest(1), rng()).unwrap();
    let uniform =
        PairSampler::with_geometry(geometry.clone(), PairingMethod::IndependentUniform, rng())
            .unwrap();
    let method = PairingMethod::Mixture {
        components: vec![(nearest(1), 0.7), (PairingMethod::IndependentUniform, 0.3)],
    };
    assert_eq!(
        serde_json::from_str::<PairingMethod>(&serde_json::to_string(&method).unwrap()).unwrap(),
        method
    );
    let mixed = PairSampler::with_geometry(geometry.clone(), method.clone(), rng()).unwrap();
    let mut buffered =
        PairGenerator::with_geometry(geometry.clone(), method, 10_000, rng()).unwrap();
    buffered.refresh_at(7);
    let key = IndexedRng::new(rng()).unwrap();
    let mut local_count = 0;
    for i in 0..10_000 {
        let is_local = key.unit_f64(7, domains::PAIRING_MIXTURE, i, 0, 0) < 0.7;
        local_count += usize::from(is_local);
        let reference = if is_local {
            local.pair_at(7, i)
        } else {
            uniform.pair_at(7, i)
        }
        .unwrap();
        assert_eq!(mixed.pair_at(7, i).unwrap(), reference);
        assert_eq!(
            (
                buffered.sources_flat()[i as usize],
                buffered.targets_flat().unwrap()[i as usize]
            ),
            reference
        );
    }
    assert!((local_count as isize - 7000).abs() < 400);
    let nested = PairSampler::with_geometry(
        geometry,
        PairingMethod::Mixture {
            components: vec![
                (
                    PairingMethod::Mixture {
                        components: vec![
                            (nearest(1), 1.0),
                            (PairingMethod::IndependentUniform, 1.0),
                        ],
                    },
                    1.0,
                ),
                (PairingMethod::IndependentUniform, 0.0),
            ],
        },
        rng(),
    )
    .unwrap();
    for i in 0..1024 {
        let reference = if key.unit_f64(3, domains::PAIRING_MIXTURE, i, 1, 0) < 0.5 {
            local.pair_at(3, i)
        } else {
            uniform.pair_at(3, i)
        }
        .unwrap();
        assert_eq!(nested.pair_at(3, i).unwrap(), reference);
    }
}

#[test]
fn reflective_flat_pairs_support_large_geometry_without_signed_overflow() {
    let extent = isize::MAX as usize;
    let geometry = SquareLatticeGeometry::reflective(&[extent]).unwrap();
    let period = 2 * (extent as i128 - 1);
    for raw in [isize::MIN, -10, -1, 0, 1, isize::MAX] {
        let wrapped = (raw as i128).rem_euclid(period);
        let expected = if wrapped >= extent as i128 {
            period - wrapped
        } else {
            wrapped
        };
        assert_eq!(geometry.flat_index(&[raw]), expected as usize);
    }
    let sampler = PairSampler::with_geometry(geometry, nearest(1), rng()).unwrap();
    for index in 0..128 {
        assert_eq!(sampler.pair_at(7, index).unwrap(), (0, 1));
    }
}

#[test]
fn invalid_configurations_fail_without_touching_outputs() {
    for weights in [
        vec![],
        vec![-1.0, 2.0],
        vec![0.0],
        vec![f64::NAN],
        vec![f64::INFINITY],
        vec![f64::MAX, f64::MAX],
    ] {
        let method = PairingMethod::Mixture {
            components: weights.into_iter().map(|w| (nearest(1), w)).collect(),
        };
        assert!(matches!(
            PairSampler::new(&[10], method, rng()),
            Err(PairGenerationError::InvalidMixture)
        ));
    }
    let mut too_deep = nearest(1);
    for _ in 0..34 {
        too_deep = PairingMethod::Mixture {
            components: vec![(too_deep, 1.0)],
        };
    }
    assert!(matches!(
        PairSampler::new(&[10], too_deep, rng()),
        Err(PairGenerationError::MixtureTooDeep)
    ));
    let sampler = PairSampler::new(&[10], nearest(1), rng()).unwrap();
    assert_eq!(
        sampler.pair_at(0, 0),
        Err(PairGenerationError::MissingGeometry)
    );
    let mut s = [9];
    let mut d = [9, 9];
    let mut t = [9];
    assert!(sampler.pair_into(0, 0, &mut s, &mut d, &mut t).is_err());
    assert_eq!((s, d, t), ([9], [9, 9], [9]));
    let huge = PairingMethod::Kernel {
        kernel: KernelType::UniformDistance {
            c: 1.0,
            l: f64::MAX,
        },
        sources: SourceMode::RandomUniform,
    };
    assert!(matches!(
        PairSampler::new(&[10], huge, rng()),
        Err(PairGenerationError::CoordinateOverflow)
    ));
}

#[test]
fn bounds_and_log_uniform_sampling_are_explicit() {
    assert!(UniformDistanceKernel::try_new(1.0, -0.1).is_err());
    assert!(UniformDistanceKernel::try_new(1.0, 0.0).is_ok());
    let key = IndexedRng::new(rng()).unwrap();
    for mu in [0.0, 1e-18] {
        let kernel = PowerLawKernel::try_new(500.0, 1.0, mu).unwrap();
        for i in 0..1024 {
            let actual = kernel.sample_indexed(rng(), 7, i).unwrap();
            let expected =
                (key.unit_f64(7, domains::KERNEL_SAMPLE, i, 0, 0) * 500.0_f64.ln()).exp();
            assert!((actual - expected).abs() <= 1e-10 * expected);
        }
    }
    for (c, l, mu) in [
        (1e-200, 1e-100, 2.0),
        (1e100, 1e200, 2.0),
        (1.0, 500.0, f64::MAX),
    ] {
        let kernel = PowerLawKernel::try_new(l, c, mu).unwrap();
        for i in 0..128 {
            let r = kernel.sample_indexed(rng(), 7, i).unwrap();
            assert!(r.is_finite() && r >= c && r <= l);
        }
    }
    let periodic =
        SquareLatticeGeometry::new(&[20, 10], BoundaryCondition::Periodic, Some(&[0.5, 2.0]))
            .unwrap();
    assert_eq!(
        KernelType::power_law_for(&periodic, 2.0, None, None).unwrap(),
        KernelType::PowerLaw {
            c: 1.0,
            l: 5.0,
            mu: 2.0
        }
    );
    assert!(KernelType::uniform_distance_for(&periodic, None, Some(6.0)).is_err());
    assert!(
        KernelType::uniform_distance_for(
            &SquareLatticeGeometry::periodic(&[2]).unwrap(),
            None,
            None
        )
        .is_err()
    );
    assert!(
        KernelType::uniform_distance_for(
            &SquareLatticeGeometry::reflective(&[10]).unwrap(),
            None,
            None
        )
        .is_err()
    );
}

#[test]
fn count_placement_is_exact_and_replayable_with_transactional_validation() {
    let counts = [('a', 50), ('b', 949), ('c', 1)];
    let mut expected = vec!['?'; 1000];
    fill_with_counts(&mut expected, &counts, rng(), 7).unwrap();
    for (value, count) in counts {
        assert_eq!(expected.iter().filter(|v| **v == value).count(), count);
    }
    for workers in [1, 4] {
        let mut replay = vec!['?'; 1000];
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                fill_with_counts(&mut replay, &counts, rng(), 7).unwrap();
            });
        assert_eq!(expected, replay);
    }
    let mut next = vec!['?'; 1000];
    fill_with_counts(&mut next, &counts, rng(), 8).unwrap();
    assert_ne!(expected, next);
    let mut untouched = vec!['?'; 3];
    assert!(fill_with_counts(&mut untouched, &counts, rng(), 7).is_err());
    assert_eq!(untouched, vec!['?'; 3]);
    assert!(fill_with_counts(&mut untouched, &[('a', usize::MAX), ('b', 1)], rng(), 0).is_err());
    assert!(
        fill_with_counts(
            &mut untouched,
            &[('a', 3)],
            ResolvedRng::new(1, RngMethod::SmallRng),
            0
        )
        .is_err()
    );
    assert_eq!(untouched, vec!['?'; 3]);
    fill_with_counts::<char>(&mut [], &[], rng(), 0).unwrap();
    assert_eq!(
        counts_from_frequencies(&[1.0, 1.0, 1.0], 5).unwrap(),
        vec![2, 2, 1]
    );
    assert_eq!(
        counts_from_frequencies(&[0.0, 0.5, 0.5], 3).unwrap(),
        vec![0, 2, 1]
    );
    assert_eq!(
        counts_from_frequencies(&[f64::MAX, f64::MAX], 3).unwrap(),
        vec![2, 1]
    );
    for invalid in [&[][..], &[0.0][..], &[-1.0, 2.0][..], &[f64::NAN][..]] {
        assert!(counts_from_frequencies(invalid, 100).is_err());
    }
}
