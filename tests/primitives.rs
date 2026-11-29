//! Independent references for extracted numerical primitives and their boundaries.
use physics_in_parallel::math::{CountedLabels, LabelError, replace_label, validate_label_counts};
use physics_in_parallel::space::{GraphError, NeighborGraph};

#[test]
fn graph_rows_preserve_original_edge_arithmetic_in_both_pools() {
    for workers in [1, 4] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                macro_rules! check {
                    ($ty:ty) => {{
                        let n = 20_003;
                        let edges: Vec<_> = [1, 17]
                            .into_iter()
                            .flat_map(|distance| {
                                (0..n)
                                    .rev()
                                    .map(move |i| ([i, (i + distance) % n], (i % 23) as $ty / 29.0))
                            })
                            .collect();
                        let graph = NeighborGraph::new(n, edges.iter().copied()).unwrap();
                        let states: Vec<_> = (0..n).map(|i| i % 3 == 0).collect();
                        let mut expected = vec![0.0 as $ty; n];
                        let mut degrees = vec![0; n];
                        for &([i, j], weight) in &edges {
                            if states[j] {
                                expected[i] += weight;
                            }
                            if states[i] {
                                expected[j] += weight;
                            }
                            degrees[i] += 1;
                            degrees[j] += 1;
                        }
                        for (sum, degree) in expected.iter_mut().zip(degrees) {
                            *sum /= degree as $ty;
                        }
                        let mut actual = vec![0.0 as $ty; n];
                        graph
                            .mean_selected_into(&states, &mut actual, |s| *s)
                            .unwrap();
                        for (a, b) in actual.iter().zip(&expected) {
                            assert_eq!(a.to_bits(), b.to_bits());
                        }
                    }};
                }
                check!(f64);
                check!(f32);
            });
    }
}

#[test]
fn graph_isolates_ties_and_validation_do_not_mutate_output_on_error() {
    let graph = NeighborGraph::new(4, [([2, 0], 0.5), ([0, 1], 1.0)]).unwrap();
    let mut out = [9.0; 4];
    graph
        .mean_selected_into(&[false, true, true, true], &mut out, |s| *s)
        .unwrap();
    assert_eq!(out, [0.75, 0.0, 0.0, 0.0]);
    let saved = out;
    assert!(graph.sum_selected_into(&[true], &mut out, |s| *s).is_err());
    assert_eq!(out, saved);
    assert!(matches!(
        NeighborGraph::new(2, [([0, 0], 1_i8)]),
        Err(GraphError::InvalidEdge { .. })
    ));
    assert!(matches!(
        NeighborGraph::new(2, [([0, 1], 1_i8), ([1, 0], 2)]),
        Err(GraphError::DuplicateEdge { .. })
    ));
    assert!(NeighborGraph::new(2, [([0, 2], 1_i8)]).is_err());
}

#[test]
fn graph_scalar_contract_covers_integer_and_complex_representations() {
    let high_degree = NeighborGraph::new(130, (1..130).map(|j| ([0, j], 0_i8))).unwrap();
    let mut zero = [0_i8; 130];
    high_degree
        .sum_selected_into(&[true; 130], &mut zero, |s| *s)
        .unwrap();
    assert_eq!(zero, [0; 130]);
    zero[0] = 7;
    assert!(matches!(
        high_degree.mean_selected_into(&[true; 130], &mut zero, |s| *s),
        Err(GraphError::DegreeOutOfRange { node: 0 })
    ));
    assert_eq!(zero[0], 7);
    macro_rules! check {
        ($($ty:ty),*) => {$(
            let graph = NeighborGraph::new(3, [([0,1], 2 as $ty), ([1,2], 3 as $ty)]).unwrap();
            let mut out = [0 as $ty; 3];
            graph.weighted_sum_into(&[1 as $ty, 2 as $ty, 3 as $ty], &mut out).unwrap();
            assert_eq!(out, [4 as $ty, 11 as $ty, 6 as $ty]);
        )*};
    }
    check!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
    use physics_in_parallel::math::Complex;
    let graph = NeighborGraph::new(2, [([0, 1], Complex::new(0.0_f32, 1.0))]).unwrap();
    let mut out = [Complex::new(0.0, 0.0); 2];
    graph
        .weighted_sum_into(&[Complex::new(1.0, 0.0); 2], &mut out)
        .unwrap();
    assert_eq!(out, [Complex::new(0.0, 1.0); 2]);
}

#[test]
fn counted_fields_are_exact_across_label_and_count_widths() {
    let field = CountedLabels::new(vec![0, 1, 1, 2], 3).unwrap();
    let narrow = field.try_cast::<u8, u16>().unwrap();
    assert_eq!(narrow.counts(), &[1, 2, 1]);
    macro_rules! check {
        ($($ty:ty),*) => {$(
            let mut field = CountedLabels::<$ty,$ty>::from_labels(vec![0,1,1,2,0],3).unwrap();
            assert_eq!(field.counts(), &[2,2,1]);
            let change = field.replace(0,2).unwrap().unwrap();
            assert_eq!((change.previous,change.current),(0,2));
            assert_eq!(field.counts(), &[1,2,2]);
            assert!(field.replace(0,2).unwrap().is_none());
            validate_label_counts(field.labels(),field.counts()).unwrap();
            assert!(field.replace(99,1).is_err());
        )*};
    }
    check!(u8, u16, u32, u64, u128, usize);
    let mut field = CountedLabels::<u8, u64>::from_labels(vec![1; 1000], 2).unwrap();
    field.replace(0, 0).unwrap();
    assert_eq!(field.counts(), &[1, 999]);
    assert!(CountedLabels::<u8, u8>::from_labels(vec![0; 256], 1).is_err());
    assert!(CountedLabels::<u128, usize>::from_labels(vec![u128::MAX], 2).is_err());
}

#[test]
fn local_replacement_errors_are_atomic() {
    for (initial, replacement, counts, error) in [
        (0_u8, 1, [0_u8, 1], LabelError::CountUnderflow),
        (0, 1, [1, 255], LabelError::CountOverflow),
        (0, 2, [1, 0], LabelError::LabelOutOfRange),
    ] {
        let mut value = initial;
        let mut histogram = counts;
        assert_eq!(
            replace_label(&mut value, replacement, &mut histogram),
            Err(error)
        );
        assert_eq!((value, histogram), (initial, counts));
    }
    assert!(matches!(
        validate_label_counts(&[0_u8, 1], &[2_u16, 0]),
        Err(LabelError::CountMismatch { category: 0 })
    ));
}

#[test]
fn semantic_particle_access_borrows_storage_and_preserves_selection() {
    use physics_in_parallel::models::{ParticleSelection, create_template, set_alive, set_rigid};
    let mut particles = create_template(2, 3).unwrap();
    particles.set_position(0, &[1.0, 2.0]).unwrap();
    particles.set_velocity(0, &[0.5, -0.5]).unwrap();
    particles.accelerations_mut().unwrap().fill(3.0);
    set_rigid(&mut particles, 1, true).unwrap();
    set_alive(&mut particles, 2, false).unwrap();
    particles.set_velocity(1, &[2.0, 0.0]).unwrap();
    let alive =
        physics_in_parallel::models::kinetic_summary(&particles, ParticleSelection::AliveOnly)
            .unwrap();
    let movable = physics_in_parallel::models::kinetic_summary(
        &particles,
        ParticleSelection::AliveAndMovable,
    )
    .unwrap();
    assert_eq!((alive.energy, alive.particle_count), (2.25, 2));
    assert_eq!((movable.energy, movable.particle_count), (0.25, 1));
    assert_eq!(
        particles
            .selection_flags(ParticleSelection::AliveOnly)
            .unwrap()
            .collect::<Vec<_>>(),
        [true, true, false]
    );
    assert_eq!(
        particles
            .selection_flags(ParticleSelection::AliveAndMovable)
            .unwrap()
            .collect::<Vec<_>>(),
        [true, false, false]
    );
    particles.clear_acceleration().unwrap();
    assert!(
        particles
            .accelerations()
            .unwrap()
            .values()
            .all(|v| v == 0.0)
    );
    assert!(core::ptr::eq(
        particles.positions().unwrap(),
        particles.particle_columns::<f64>().positions().unwrap()
    ));
    assert!(particles.particle_columns::<f32>().positions().is_err());

    use physics_in_parallel::advanced::{AttrsCore, AttrsMeta, PhysObjAdvanced};
    use physics_in_parallel::models::PhysObj;
    let mut core = AttrsCore::default();
    core.allocate::<f32>("r", 2, 3).unwrap();
    let single = PhysObj::from_raw_parts(AttrsMeta::new(1, "single", ""), core);
    assert_eq!(
        single.particle_columns::<f32>().positions().unwrap().dim(),
        2
    );
    assert!(single.positions().is_err());
    assert!(
        single
            .selection_flags(ParticleSelection::AliveAndMovable)
            .is_err()
    );
}
