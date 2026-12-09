use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use ndarray::{array, Array1, Array2, Array3};

use gstools_core::mps::{
    dist_block_categorical, dist_block_categorical_masked, dist_block_categorical_masked_rayon,
    dist_block_categorical_rayon,
};

fn categorical_candidate_benchmark(c: &mut Criterion) {
    let mut group = c.benchmark_group("mps categorical candidate block");
    let rayon_threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .min(4);
    let rayon_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(rayon_threads)
        .build()
        .expect("MPS benchmark Rayon pool");
    let one_thread_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("MPS benchmark one-thread pool");

    for n_lags in [8_usize, 16] {
        let de_sim = Array1::from_iter((0..n_lags).map(|index| (index % 3) as f64));
        let lag_flat = Array1::from_iter((0..n_lags).map(|index| index as i64));
        let weights = Array1::from_elem(n_lags, 1.0 / n_lags as f64);

        for candidate_count in [64_usize, 1024, 4096] {
            let ti_flat = Array1::from_iter(
                (0..candidate_count * n_lags).map(|index| ((index / 5) % 3) as f64),
            );
            let mut ti_masked = ti_flat.clone();
            for index in (0..ti_masked.len()).step_by(10) {
                ti_masked[index] = f64::NAN;
            }
            let base_flat =
                Array1::from_iter((0..candidate_count).map(|index| (index * n_lags) as i64));
            group.throughput(Throughput::Elements(candidate_count as u64));

            let parameter = format!("B={candidate_count},n={n_lags}");
            group.bench_with_input(
                BenchmarkId::new("serial", &parameter),
                &candidate_count,
                |b, _| {
                    b.iter(|| {
                        dist_block_categorical(
                            black_box(de_sim.view()),
                            black_box(ti_flat.view()),
                            black_box(base_flat.view()),
                            black_box(lag_flat.view()),
                            black_box(weights.view()),
                        )
                    })
                },
            );
            group.bench_with_input(
                BenchmarkId::new("rayon-1", &parameter),
                &candidate_count,
                |b, _| {
                    b.iter(|| {
                        one_thread_pool.install(|| {
                            dist_block_categorical_rayon(
                                black_box(de_sim.view()),
                                black_box(ti_flat.view()),
                                black_box(base_flat.view()),
                                black_box(lag_flat.view()),
                                black_box(weights.view()),
                            )
                        })
                    })
                },
            );
            group.bench_with_input(
                BenchmarkId::new(format!("rayon-{rayon_threads}"), &parameter),
                &candidate_count,
                |b, _| {
                    b.iter(|| {
                        rayon_pool.install(|| {
                            dist_block_categorical_rayon(
                                black_box(de_sim.view()),
                                black_box(ti_flat.view()),
                                black_box(base_flat.view()),
                                black_box(lag_flat.view()),
                                black_box(weights.view()),
                            )
                        })
                    })
                },
            );
            group.bench_with_input(
                BenchmarkId::new("masked-serial", &parameter),
                &candidate_count,
                |b, _| {
                    b.iter(|| {
                        dist_block_categorical_masked(
                            black_box(de_sim.view()),
                            black_box(ti_masked.view()),
                            black_box(base_flat.view()),
                            black_box(lag_flat.view()),
                            black_box(weights.view()),
                        )
                    })
                },
            );
            group.bench_with_input(
                BenchmarkId::new(format!("masked-rayon-{rayon_threads}"), &parameter),
                &candidate_count,
                |b, _| {
                    b.iter(|| {
                        rayon_pool.install(|| {
                            dist_block_categorical_masked_rayon(
                                black_box(de_sim.view()),
                                black_box(ti_masked.view()),
                                black_box(base_flat.view()),
                                black_box(lag_flat.view()),
                                black_box(weights.view()),
                            )
                        })
                    })
                },
            );
        }
    }
    group.finish();
}

fn native_engine_benchmark(c: &mut Criterion) {
    use gstools_core::mps_engine::{cleanup_pass_engine, simulate_engine};

    let mut group = c.benchmark_group("mps native engine");
    for (name, shape, ti_shape, variables) in [
        ("categorical", vec![24, 24], vec![20, 20], 1),
        ("continuous-variation", vec![8, 8, 9], vec![10, 10, 10], 2),
    ] {
        let dim = shape.len();
        let size = shape.iter().product::<usize>();
        let ti_size = ti_shape.iter().product::<usize>();
        let ti = Array2::from_shape_fn((variables, ti_size), |(v, i)| {
            if variables == 1 {
                ((i * 13 + i / 7) % 3) as f64
            } else {
                (((i * 29 + v * 13) % 311) as f64) / 311.0
            }
        });
        let path = Array2::from_shape_fn((size, dim), |(node, axis)| {
            let flat = (137 * node + 11) % size;
            ((flat / shape[axis + 1..].iter().product::<usize>()) % shape[axis]) as i64
        });
        let initial = Array2::from_elem((variables, size), f64::NAN);
        let hard = Array2::zeros(initial.dim());
        let complete = Array2::from_shape_fn(initial.dim(), |(v, i)| ti[(v, i % ti_size)]);
        let shape = Array1::from_iter(shape.into_iter().map(|n| n as i64));
        let ti_shape = Array1::from_iter(ti_shape.into_iter().map(|n| n as i64));
        let matrices = Array3::zeros((0, dim, dim));
        let uniforms = Array1::from_shape_fn(size, |i| ((i * 37 + 3) % 997) as f64 / 997.0);
        let fallback = Array2::from_elem((size, dim), 0.3);
        let offsets = Array2::from_shape_fn((2 * dim, dim), |(i, a)| {
            if i / 2 == a {
                if i % 2 == 0 {
                    -1
                } else {
                    1
                }
            } else {
                0
            }
        });
        let neighbors = Array1::from_elem(variables, 6);
        let radii = Array1::from_elem(variables, f64::NAN);
        let weights = Array1::from_elem(variables, 1.0 / variables as f64);
        let metrics = if variables == 1 {
            array![3]
        } else {
            array![1, 2]
        };
        let missing = Array1::zeros(variables);
        let ranges = Array1::ones(variables);
        let exponents = Array1::from_elem(variables, 2.0);
        let penalties = if variables == 1 {
            array![0.0, 0.3, 0.7, 0.8, 0.0, 0.1, 0.2, 0.4, 0.0]
        } else {
            Array1::zeros(0)
        };
        let penalty_offsets = Array1::zeros(variables);
        let penalty_categories = Array1::from_elem(variables, if variables == 1 { 3 } else { 0 });
        let powers = Array1::zeros(variables);
        let condition_weights = Array1::ones(variables);
        let zones = Array2::zeros((variables, 0));
        let zone_offsets = array![0];
        let zone_shapes = Array2::zeros((0, dim));
        let zone_ranges = Array2::zeros((0, variables));
        let domains = Array1::zeros(size);
        group.throughput(Throughput::Elements(size as u64));

        // Time native validation, scheduler, allocation, and execution.
        // Generate all inputs before timing and verify actual worker use.
        for threads in [1, 4] {
            let simulation = || {
                simulate_engine(
                    ti.view(),
                    ti_shape.view(),
                    black_box(initial.view()),
                    hard.view(),
                    shape.view(),
                    path.view(),
                    matrices.view(),
                    uniforms.view(),
                    fallback.view(),
                    offsets.view(),
                    neighbors.view(),
                    radii.view(),
                    weights.view(),
                    metrics.view(),
                    missing.view(),
                    ranges.view(),
                    exponents.view(),
                    penalties.view(),
                    penalty_offsets.view(),
                    penalty_categories.view(),
                    0.0,
                    0.22,
                    true,
                    powers.view(),
                    condition_weights.view(),
                    true,
                    threads,
                    zones.view(),
                    zone_offsets.view(),
                    zone_shapes.view(),
                    zone_ranges.view(),
                    domains.view(),
                    None,
                )
                .unwrap()
            };
            let probe = simulation();
            assert_eq!(probe.used_threads, threads);
            assert!(probe.max_ready_width > 1);
            group.bench_function(BenchmarkId::new(format!("{name}/simulate"), threads), |b| {
                b.iter(&simulation)
            });
            if variables == 1 {
                let cleanup = || {
                    cleanup_pass_engine(
                        ti.view(),
                        ti_shape.view(),
                        black_box(complete.view()),
                        hard.view(),
                        shape.view(),
                        path.view(),
                        matrices.view(),
                        uniforms.view(),
                        fallback.view(),
                        offsets.view(),
                        neighbors.view(),
                        radii.view(),
                        weights.view(),
                        metrics.view(),
                        missing.view(),
                        ranges.view(),
                        exponents.view(),
                        penalties.view(),
                        penalty_offsets.view(),
                        penalty_categories.view(),
                        0.0,
                        0.22,
                        true,
                        powers.view(),
                        condition_weights.view(),
                        true,
                        threads,
                        zones.view(),
                        zone_offsets.view(),
                        zone_shapes.view(),
                        zone_ranges.view(),
                        domains.view(),
                        None,
                    )
                    .unwrap()
                };
                assert_eq!(cleanup().3, threads);
                group.bench_function(BenchmarkId::new("categorical/cleanup", threads), |b| {
                    b.iter(&cleanup)
                });
            }
        }
    }
    group.finish();
}

criterion_group!(
    benches,
    categorical_candidate_benchmark,
    native_engine_benchmark
);
criterion_main!(benches);
