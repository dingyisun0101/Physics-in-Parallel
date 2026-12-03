#![cfg(feature = "algorithms")]
//! Exact native sampling preserves the established indexed mapping and checked mutable count cache.
use staged_math::{
    ErrorKind,
    algorithm::{
        random::{IndexedRng, ResolvedRng, RngMethod, domain},
        sampling::{NativeWeightedIndex, SamplingCoordinates},
    },
};

#[cfg(feature = "performance")]
#[test]
fn bounded_integer_mapping_matches_pip_at_small_and_full_width_limits() {
    let current = IndexedRng::new(ResolvedRng::new(731, RngMethod::IndexedSplitMix64)).unwrap();
    let reference =
        physics_in_parallel::rng::IndexedRng::new(physics_in_parallel::rng::ResolvedRng::new(
            731,
            physics_in_parallel::rng::RngMethod::IndexedSplitMix64,
        ))
        .unwrap();
    for iteration in [0, 1, u64::MAX] {
        for stream in [0, u64::MAX] {
            for item in 0..8 {
                for component in 0..2 {
                    for upper in [1, 2, 3, 31, 255, 256, 65535, usize::MAX] {
                        assert_eq!(
                            current.uniform_index(iteration, stream, item, component, upper),
                            reference.uniform_index(iteration, stream, item, component, upper)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn native_sampling_matches_uniform_mass_orders_in_all_integer_widths_and_preserves_exclusion() {
    let random = IndexedRng::new(ResolvedRng::new(731, RngMethod::IndexedSplitMix64)).unwrap();
    let stream = domain("sampling.integer_mass.test.v1");
    macro_rules! check {($($native:ty),*)=>{$({
        let mut distribution=NativeWeightedIndex::new(&[2 as $native,0,1,1]).unwrap();
        for replacement in [false,true] {
            if replacement {distribution.transfer_weight(0,3,1).unwrap();}
            let mapping=if replacement {[0,2,3,3]} else {[0,0,2,3]};
            for iteration in 0..8 {for item in 0..8 {for component in 0..2 {
                let coordinates=SamplingCoordinates {iteration,stream,item,component};
                let order=random.uniform_index(iteration,stream,item,component,4).unwrap();
                assert_eq!(distribution.weighted_sampling(&random,coordinates).unwrap(),mapping[order]);
                for excluded in 0..4 {
                    let before=distribution.clone();
                    let remaining=(0..4).filter(|&index|index!=excluded)
                        .flat_map(|index|std::iter::repeat_n(index,distribution.weight(index).unwrap() as usize))
                        .collect::<Vec<_>>();
                    let order=random.uniform_index(iteration,stream,item,component,remaining.len()).unwrap();
                    let selected=distribution.weighted_sampling_excluding(&random,coordinates,excluded).unwrap();
                    assert_eq!(selected,remaining[order]);
                    assert_ne!(selected,excluded);
                    assert_eq!(distribution,before);
                }
            }}}
        }
    })*};}
    check!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
}

#[test]
fn wide_mass_sampling_keeps_exact_u128_totals_replay_and_failure_preservation() {
    let random = IndexedRng::new(ResolvedRng::new(913, RngMethod::IndexedSplitMix64)).unwrap();
    let mut distribution =
        NativeWeightedIndex::new(&[1_u128 << 127, 0, (1_u128 << 127) - 1]).unwrap();
    assert_eq!(distribution.total(), u128::MAX);
    for item in 0..32 {
        let coordinates = SamplingCoordinates {
            iteration: 0,
            stream: domain("sampling.wide_mass.test.v1"),
            item,
            component: 0,
        };
        let selected = distribution
            .weighted_sampling(&random, coordinates)
            .unwrap();
        assert!(selected == 0 || selected == 2);
        assert_eq!(
            distribution
                .weighted_sampling(&random, coordinates)
                .unwrap(),
            selected
        );
        assert_eq!(
            distribution
                .weighted_sampling_excluding(&random, coordinates, 0)
                .unwrap(),
            2
        );
        assert_eq!(
            distribution
                .weighted_sampling_excluding(&random, coordinates, 2)
                .unwrap(),
            0
        );
    }
    let before = distribution.clone();
    assert_eq!(
        distribution.set_weight(1, 1).unwrap_err().kind(),
        ErrorKind::Overflow
    );
    assert_eq!(distribution, before);
    let coordinates = SamplingCoordinates {
        iteration: 0,
        stream: 0,
        item: 0,
        component: 0,
    };
    assert_eq!(
        distribution
            .weighted_sampling_excluding(&random, coordinates, 3)
            .unwrap_err()
            .kind(),
        ErrorKind::Indices
    );
    assert_eq!(distribution, before);
    assert_eq!(
        NativeWeightedIndex::new(&[0_i8, 0])
            .unwrap()
            .weighted_sampling(&random, coordinates)
            .unwrap_err()
            .kind(),
        ErrorKind::Domain
    );
    assert_eq!(
        NativeWeightedIndex::new(&[7_u8, 0])
            .unwrap()
            .weighted_sampling_excluding(&random, coordinates, 0)
            .unwrap_err()
            .kind(),
        ErrorKind::Domain
    );
}
