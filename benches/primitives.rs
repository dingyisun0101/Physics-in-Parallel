//! Equal-work measurements for extracted primitives; opt in with `--run`.
use physics_in_parallel::{math::replace_label, space::NeighborGraph};
use std::{hint::black_box, time::Instant};
fn measure(name: &str, mut work: impl FnMut()) {
    for _ in 0..5 {
        work();
    }
    let mut times = [0.0; 9];
    for sample in &mut times {
        let start = Instant::now();
        for _ in 0..50 {
            work();
        }
        *sample = start.elapsed().as_secs_f64() * 1e9 / 50.0;
    }
    times.sort_by(f64::total_cmp);
    println!("{name},{:.1},{:.1},{:.1}", times[4], times[0], times[8]);
}
fn main() {
    if !std::env::args().any(|v| v == "--run") {
        return;
    }
    println!("case,median_ns,min_ns,max_ns");
    let n = 100_003;
    let initial: Vec<_> = (0..n).map(|i| i % 7).collect();
    let initial_counts = physics_in_parallel::math::label_counts::<_, usize>(&initial, 7).unwrap();
    let pairs: Vec<_> = (0..n)
        .map(|i| ((i * 11 + 1) % n, (i * 17 + 13) % n))
        .collect();
    let mut old = initial.clone();
    let mut new = old.clone();
    let mut old_counts = initial_counts.clone();
    let mut new_counts = old_counts.clone();
    measure("labels_concrete", || {
        old.copy_from_slice(&initial);
        old_counts.copy_from_slice(&initial_counts);
        for &(source, target) in black_box(&pairs) {
            let a = old[source];
            let b = old[target];
            if a != b {
                old[target] = a;
                old_counts[a] += 1;
                old_counts[b] -= 1;
            }
        }
        black_box((&old, &old_counts));
    });
    measure("labels_pip", || {
        new.copy_from_slice(&initial);
        new_counts.copy_from_slice(&initial_counts);
        for &(source, target) in black_box(&pairs) {
            let a = new[source];
            let b = new[target];
            if a != b {
                replace_label(&mut new[target], a, &mut new_counts).unwrap();
            }
        }
        black_box((&new, &new_counts));
    });
    assert_eq!((old, old_counts), (new, new_counts));
    for workers in [1, 4] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                let n = 20_003;
                let edges: Vec<_> = [1, 17, 53, 99]
                    .into_iter()
                    .flat_map(|d| (0..n).map(move |i| ([i, (i + d) % n], (i % 23) as f64 / 29.0)))
                    .collect();
                let states: Vec<_> = (0..n).map(|i| i % 3 == 0).collect();
                let mut degrees = vec![0; n];
                for &([i, j], _) in &edges {
                    degrees[i] += 1;
                    degrees[j] += 1;
                }
                let graph = NeighborGraph::new(n, edges.iter().copied()).unwrap();
                let mut old = vec![0.0; n];
                let mut new = old.clone();
                measure(&format!("graph_{workers}t_concrete"), || {
                    old.fill(0.0);
                    for &([i, j], w) in black_box(&edges) {
                        if states[j] {
                            old[i] += w;
                        }
                        if states[i] {
                            old[j] += w;
                        }
                    }
                    for (sum, &degree) in old.iter_mut().zip(&degrees) {
                        if degree > 0 {
                            *sum /= degree as f64;
                        }
                    }
                    black_box(&old);
                });
                measure(&format!("graph_{workers}t_pip"), || {
                    graph
                        .mean_selected_into(black_box(&states), &mut new, |s| *s)
                        .unwrap();
                    black_box(&new);
                });
                assert_eq!(old, new);
            });
    }
}
