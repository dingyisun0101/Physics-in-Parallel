//! Same-process, equal-dtype preparation qualification, opt in with `--run`.
use physics_in_parallel::prelude::basic::*;
use rayon::prelude::*;
use std::hint::black_box;
use std::time::Instant;

fn measure(label: &str, iterations: usize, mut work: impl FnMut()) {
    for _ in 0..5 {
        work();
    }
    let mut times = [0.0; 9];
    for time in &mut times {
        let start = Instant::now();
        for _ in 0..iterations {
            work();
        }
        *time = start.elapsed().as_secs_f64() * 1e9 / iterations as f64;
    }
    times.sort_by(f64::total_cmp);
    println!("{label},{:.1},{:.1},{:.1}", times[4], times[0], times[8]);
}

fn qualify(workers: usize) {
    for n in [4099, 262_147] {
        macro_rules! arithmetic {
            ($ty:ty, $profile:expr) => {{
                let values: Vec<$ty> = (0..n).map(|i| (i % 97) as $ty * 0.125).collect();
                let a = Tensor::from_values(&[n], Backend::Dense, values.clone()).unwrap();
                let b = a.clone();
                let mut out = a.clone();
                let mut next = a.clone();
                let mut model = Model::new();
                let x = model.field("x", &[n], &values).unwrap();
                let y = model.field("y", &[n], &values).unwrap();
                let z = model.field("out", &[n], &values).unwrap();
                let model = model.evolve(z, x + y);
                let mut prepared = model.clone().prepare_with($profile).unwrap();
                let prefix = format!("{workers}t_{}_add_{n}", stringify!($ty));
                measure(&format!("{prefix}_concrete"), 100, || {
                    a.add_into(black_box(&b), black_box(&mut next)).unwrap();
                    std::mem::swap(&mut out, &mut next);
                    black_box(&out);
                });
                measure(&format!("{prefix}_prepared"), 100, || {
                    black_box(&mut prepared).advance(1);
                    black_box(prepared.field(z).unwrap());
                });
                assert_eq!(
                    out.values().collect::<Vec<_>>(),
                    prepared.field(z).unwrap().values().collect::<Vec<_>>()
                );
                measure(&format!("{prefix}_prepare_and_step"), 5, || {
                    let mut p = black_box(model.clone()).prepare_with($profile).unwrap();
                    p.advance(1);
                    black_box(p);
                });
            }};
        }
        arithmetic!(f64, Representation::F64);
        arithmetic!(f32, Representation::F32);
    }
    let geometry = SquareLatticeGeometry::periodic(&[128, 128]).unwrap();
    let initial: Vec<f64> = (0..128 * 128).map(|i| (i % 97) as f64 / 97.0).collect();
    let mut model = Model::new();
    let u = model.field("u", &[128, 128], &initial).unwrap();
    let mut prepared = model
        .evolve(u, u + 0.01 * laplacian(u, &geometry))
        .prepare_with(Representation::F64)
        .unwrap();
    let mut model = Model::new();
    let nested_u = model.field("u", &[128, 128], &initial).unwrap();
    let mut nested = model
        .evolve(
            nested_u,
            (nested_u + 0.0) + 0.01 * laplacian(nested_u, &geometry),
        )
        .prepare_with(Representation::F64)
        .unwrap();
    let mut current = initial.clone();
    let mut scratch = vec![0.0; initial.len()];
    measure(&format!("{workers}t_f64_diffusion_concrete"), 100, || {
        geometry
            .laplacian(black_box(&current), 1, &mut scratch)
            .unwrap();
        // Use the same caller-owned scheduling as the prepared pointwise pass.
        // Match the baseline's 16_384-element threshold and equal chunk budget.
        let update = |start: usize, chunk: &mut [f64]| {
            for (offset, value) in chunk.iter_mut().enumerate() {
                *value = current[start + offset] + 0.01 * *value;
            }
        };
        if workers == 1 || current.len() < 16_384 {
            update(0, &mut scratch);
        } else {
            let chunk_len = current.len().div_ceil(workers);
            scratch
                .par_chunks_mut(chunk_len)
                .enumerate()
                .for_each(|(index, chunk)| update(index * chunk_len, chunk));
        }
        std::mem::swap(&mut current, &mut scratch);
        black_box(&current);
    });
    measure(&format!("{workers}t_f64_diffusion_prepared"), 100, || {
        black_box(&mut prepared).advance(1);
        black_box(prepared.field(u).unwrap());
    });
    measure(&format!("{workers}t_f64_diffusion_nested"), 100, || {
        black_box(&mut nested).advance(1);
        black_box(nested.field(nested_u).unwrap());
    });
    let mut nested_current = initial.clone();
    let mut nested_scratch = vec![0.0; initial.len()];
    measure(
        &format!("{workers}t_f64_diffusion_nested_concrete"),
        100,
        || {
            geometry
                .laplacian(black_box(&nested_current), 1, &mut nested_scratch)
                .unwrap();
            let update = |start: usize, chunk: &mut [f64]| {
                for (offset, value) in chunk.iter_mut().enumerate() {
                    *value = (nested_current[start + offset] + 0.0) + 0.01 * *value;
                }
            };
            if workers == 1 || nested_current.len() < 16_384 {
                update(0, &mut nested_scratch);
            } else {
                let chunk_len = nested_current.len().div_ceil(workers);
                nested_scratch
                    .par_chunks_mut(chunk_len)
                    .enumerate()
                    .for_each(|(index, chunk)| update(index * chunk_len, chunk));
            }
            std::mem::swap(&mut nested_current, &mut nested_scratch);
            black_box(&nested_current);
        },
    );
    assert_eq!(
        current,
        prepared.field(u).unwrap().values().collect::<Vec<_>>()
    );
    assert_eq!(
        current,
        nested.field(nested_u).unwrap().values().collect::<Vec<_>>()
    );
    assert_eq!(current, nested_current);
}

fn qualify_conversions() {
    for n in [4_099, 262_147] {
        let input = Tensor::from_values(
            &[n],
            Backend::Dense,
            (0..n).map(|i| (i % 97) as f64 * 0.125).collect(),
        )
        .unwrap();
        measure(&format!("cast_f64_to_f32_clone_{n}"), 30, || {
            black_box(black_box(&input).try_clone_as::<f32>().unwrap());
        });
        // Acquiring the owned source is not part of a consuming cast. Recreate
        // that source before starting the timer and destroy the output after it.
        let mut samples = [0.0_f64; 9];
        for sample in &mut samples {
            let mut elapsed = std::time::Duration::ZERO;
            for _ in 0..30 {
                let owned = input.clone();
                let start = Instant::now();
                let output = black_box(owned).try_cast::<f32>().unwrap();
                elapsed += start.elapsed();
                black_box(output);
            }
            *sample = elapsed.as_secs_f64() * 1e9 / 30.0;
        }
        samples.sort_by(f64::total_cmp);
        println!(
            "cast_f64_to_f32_consume_{n},{:.1},{:.1},{:.1}",
            samples[4], samples[0], samples[8]
        );
    }
}

fn main() {
    if !std::env::args().any(|arg| arg == "--run") {
        return;
    }
    println!("case,median_ns,min_ns,max_ns");
    for workers in [1, 4] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| qualify(workers));
    }
    qualify_conversions();
}
