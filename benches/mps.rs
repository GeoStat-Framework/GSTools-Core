use std::hint::black_box;
use std::sync::OnceLock;

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use gstools_core::mps::{dist_block, BlockInputs, Metric};
use gstools_core::mps_engine::{
    cleanup_pass_engine, simulate_engine, Grid, PassInputs, PathInputs, SearchParams,
    SimulationOutput, TrainingImages, VariableConfig, Variables, ZoneInputs,
};
use ndarray::{array, s, Array1, Array2};

const SEED: u64 = 1837;

fn block_bench(c: &mut Criterion) {
    let mut group = c.benchmark_group("mps categorical candidate block");
    let values = Array1::from_shape_fn(8, |i| (i % 3) as f64);
    let lags = Array1::from_iter(0_i64..8);
    let weights = Array1::from_elem(8, 0.125);
    let bases = Array1::from_shape_fn(1024, |i| (8 * i) as i64);
    let ti = Array1::from_shape_fn(8192, |i| ((i / 5) % 3) as f64);
    let mut masked = ti.clone();
    for index in (0..masked.len()).step_by(10) {
        masked[index] = f64::NAN;
    }
    group.throughput(Throughput::Elements(bases.len() as u64));
    // Timing includes the validation done for every Python call.
    for (name, image, masked) in [
        ("serial/B=1024,n=8", ti.view(), false),
        ("masked-serial/B=1024,n=8", masked.view(), true),
        ("strided-serial/B=1024,n=8", ti.slice(s![..;-1]), false),
    ] {
        group.bench_function(name, |b| {
            b.iter(|| {
                dist_block(&BlockInputs {
                    values: values.view(),
                    ti: black_box(image),
                    bases: bases.view(),
                    lags: lags.view(),
                    weights: weights.view(),
                    metric: Metric::Categorical,
                    masked,
                    range: 1.0,
                })
                .expect("valid block")
            })
        });
    }
    group.finish();
}

#[derive(Clone, Copy)]
enum Workload {
    Categorical,
    LpVariation,
    Zoned,
}

impl Workload {
    fn name(self) -> &'static str {
        match self {
            Self::Categorical => "categorical",
            Self::LpVariation => "lp17-variation",
            Self::Zoned => "masked-penalty-lp17-variation-zoned",
        }
    }

    fn variables(self) -> usize {
        match self {
            Self::Categorical => 1,
            Self::LpVariation => 2,
            Self::Zoned => 3,
        }
    }
}

struct Case<'a> {
    shape: &'a [usize],
    nodes: usize,
    workload: Workload,
    neighbors: i64,
    raster: bool,
    budget_one: bool,
}

struct Fixture {
    ti: Array2<f64>,
    ti_shape: Array1<usize>,
    initial: Array2<f64>,
    complete: Array2<f64>,
    hard: Array2<u8>,
    shape: Array1<usize>,
    path: Array2<i64>,
    uniforms: Array1<f64>,
    fallback: Array2<f64>,
    offsets: Array2<i64>,
    neighbors: Array1<i64>,
    radius: Array1<f64>,
    weights: Array1<f64>,
    metrics: Array1<i64>,
    ranges: Array1<f64>,
    powers: Array1<f64>,
    penalties: Array1<f64>,
    penalty_offsets: Array1<i64>,
    categories: Array1<i64>,
    distance_power: Array1<f64>,
    condition_weight: Array1<f64>,
    zones: Array2<f64>,
    zone_offsets: Array1<i64>,
    zone_shapes: Array2<usize>,
    zone_ranges: Array2<f64>,
    domains: Array1<i64>,
    mask: Array1<u8>,
    fraction: f64,
    id: u64,
}

fn shuffle(path: &mut [usize]) {
    let mut state = SEED;
    for i in (1..path.len()).rev() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        path.swap(i, ((state >> 32) % (i as u64 + 1)) as usize);
    }
}

impl Fixture {
    fn new(case: &Case<'_>) -> Self {
        let dim = case.shape.len();
        let size = case.shape.iter().product();
        let variables = case.workload.variables();
        let zoned = matches!(case.workload, Workload::Zoned);
        let mut visit: Vec<_> = (0..case.nodes).collect();
        if !case.raster {
            shuffle(&mut visit);
        }
        let path = Array2::from_shape_fn((visit.len(), dim), |(node, axis)| {
            let stride = case.shape[axis + 1..].iter().product::<usize>();
            ((visit[node] / stride) % case.shape[axis]) as i64
        });
        let shape = Array1::from_iter(case.shape.iter().copied());
        let mask = Array1::from_shape_fn(size, |i| u8::from(i < case.nodes));
        let ti_side: usize = if dim == 2 { 24 } else { 12 };
        let ti_shape = Array1::from_elem(dim, ti_side);
        let ti_size = ti_side.pow(dim as u32);
        let categorical = matches!(case.workload, Workload::Categorical);
        let data = |v, i: usize| {
            if categorical || (zoned && v == 0) {
                ((i * 13 + i / 7) % 3) as f64
            } else {
                ((i * 29 + v * 13) % 311) as f64 / 311.0
            }
        };
        let ti = Array2::from_shape_fn((variables, ti_size), |(v, i)| data(v, i));
        let complete = Array2::from_shape_fn((variables, size), |(v, i)| {
            if mask[i] == 0 {
                f64::NAN
            } else {
                data(v, i % ti_size)
            }
        });
        let hard = Array2::from_shape_fn(complete.dim(), |(v, i)| {
            u8::from(zoned && mask[i] != 0 && i % 17 == v)
        });
        let initial = Array2::from_shape_fn(complete.dim(), |index| {
            if hard[index] == 0 {
                f64::NAN
            } else {
                complete[index]
            }
        });
        let radius: i64 = if dim == 2 { 6 } else { 3 };
        let mut stencil = Vec::new();
        for x in -radius..=radius {
            for y in -radius..=radius {
                let depth = if dim == 3 { radius } else { 0 };
                for z in -depth..=depth {
                    if x != 0 || y != 0 || z != 0 {
                        stencil.push((x * x + y * y + z * z, [x, y, z]));
                    }
                }
            }
        }
        stencil.sort_unstable();
        let offsets = Array2::from_shape_fn((stencil.len(), dim), |(i, a)| stencil[i].1[a]);
        assert!(offsets.nrows() >= case.neighbors as usize);
        let uniforms = Array1::from_shape_fn(visit.len(), |i| ((i * 37 + 3) % 997) as f64 / 997.0);
        let (metrics, powers) = match case.workload {
            Workload::Categorical => (array![0], array![1.0]),
            Workload::LpVariation => (array![1, 2], array![1.7, 2.0]),
            Workload::Zoned => (array![3, 1, 2], array![1.0, 1.7, 2.0]),
        };
        let (zones, zone_offsets, zone_shapes, zone_ranges) = if zoned {
            let side: usize = 18;
            let n = side.pow(dim as u32);
            (
                Array2::from_shape_fn((variables, n), |(v, i)| {
                    if (i + 11 * v) % 29 == 0 {
                        f64::NAN
                    } else {
                        data(v, i)
                    }
                }),
                array![0, n as i64],
                Array2::from_elem((1, dim), side),
                array![[1.0, 1.3, 1.2]],
            )
        } else {
            (
                Array2::zeros((variables, 0)),
                array![0],
                Array2::zeros((0, dim)),
                Array2::zeros((0, variables)),
            )
        };
        let domains = Array1::from_iter(visit.iter().map(|&i| i64::from(zoned && i % 5 == 0)));
        let id = visit
            .iter()
            .map(|&v| v as u64)
            .chain(offsets.iter().map(|&v| v as u64))
            .chain(
                ti.iter()
                    .chain(initial.iter())
                    .chain(complete.iter())
                    .chain(zones.iter())
                    .map(|v| v.to_bits()),
            )
            .chain(uniforms.iter().map(|v| v.to_bits()))
            .fold(SEED, |hash, value| {
                (hash ^ value).wrapping_mul(1099511628211)
            });
        Self {
            ti,
            ti_shape,
            initial,
            complete,
            hard,
            shape,
            path,
            uniforms,
            fallback: Array2::from_elem((visit.len(), dim), 0.3),
            offsets,
            neighbors: Array1::from_elem(variables, case.neighbors),
            radius: Array1::from_elem(variables, if case.budget_one { 6.0 } else { f64::NAN }),
            weights: Array1::from_elem(variables, 1.0 / variables as f64),
            metrics,
            ranges: Array1::ones(variables),
            powers,
            penalties: if zoned {
                array![0.0, 0.3, 0.7, 0.8, 0.0, 0.1, 0.2, 0.4, 0.0]
            } else {
                Array1::zeros(0)
            },
            penalty_offsets: Array1::zeros(variables),
            categories: Array1::from_shape_fn(variables, |v| if zoned && v == 0 { 3 } else { 0 }),
            distance_power: Array1::from_elem(variables, 0.5),
            condition_weight: Array1::ones(variables),
            zones,
            zone_offsets,
            zone_shapes,
            zone_ranges,
            domains,
            mask,
            fraction: if case.budget_one { 0.0001 } else { 0.03 },
            id,
        }
    }

    fn check(&self, fields: &Array2<f64>) {
        assert_eq!(fields.dim(), self.initial.dim());
        for ((v, i), field) in fields.indexed_iter() {
            if self.mask[i] == 0 {
                assert!(field.is_nan());
            } else if self.hard[(v, i)] != 0 {
                assert_eq!(field.to_bits(), self.complete[(v, i)].to_bits());
            } else {
                assert!(field.is_finite());
            }
        }
    }
}

// The API-specific wiring keeps the fixture and Criterion case bodies shared.
fn benchmark_configs(f: &Fixture) -> Vec<VariableConfig> {
    (0..f.ti.nrows())
        .map(|v| VariableConfig {
            n_neighbors: usize::try_from(f.neighbors[v]).unwrap(),
            max_radius: f.radius[v].is_finite().then_some(f.radius[v]),
            weight: f.weights[v],
            metric: match f.metrics[v] {
                0 => Metric::Categorical,
                1 => Metric::Lp { p: f.powers[v] },
                2 => Metric::Variation { p: f.powers[v] },
                3 => Metric::CategoricalPenalty {
                    offset: f.penalty_offsets[v] as usize,
                    ncat: f.categories[v] as usize,
                },
                _ => unreachable!("synthetic benchmark metric"),
            },
            distance_power: f.distance_power[v],
            cond_weight: f.condition_weight[v],
        })
        .collect()
}

macro_rules! pass {
    ($function:ident, $f:ident, $fields:ident, $threads:ident, $configs:ident) => {{
        // The engine updates the fields in place; the copy stands in for the
        // caller's state buffer and is part of the measured call.
        let mut fields = black_box($f.$fields.clone());
        let output = $function(
            &PassInputs {
                training: TrainingImages {
                    rows: $f.ti.view(),
                    shape: $f.ti_shape.view(),
                    ranges: $f.ranges.view(),
                    zones: ($f.zone_offsets.len() > 1).then(|| ZoneInputs {
                        rows: $f.zones.view(),
                        offsets: $f.zone_offsets.view(),
                        shapes: $f.zone_shapes.view(),
                        ranges: $f.zone_ranges.view(),
                    }),
                },
                grid: Grid {
                    shape: $f.shape.view(),
                    conditioned: $f.hard.view(),
                    active_mask: Some($f.mask.view()),
                },
                path: PathInputs {
                    coords: $f.path.view(),
                    u_start: $f.uniforms.view(),
                    u_fallback: $f.fallback.view(),
                    domain: $f.domains.view(),
                    lag_matrices: None,
                },
                offsets: $f.offsets.view(),
                variables: Variables {
                    configs: &$configs,
                    penalty: $f.penalties.view(),
                },
                search: SearchParams {
                    threshold: 0.0,
                    scan_fraction: $f.fraction,
                    random_scan: true,
                    partial_boundary: true,
                    num_threads: Some($threads),
                },
            },
            fields.view_mut(),
        )
        .expect("valid production benchmark fixture");
        (fields, output)
    }};
}

fn engine_case(c: &mut Criterion, suite: &str, case: &Case<'_>, workers: &[usize]) {
    let group_name = format!("mps native {suite}");
    let mut group = c.benchmark_group(&group_name);
    let fixture = OnceLock::new();
    let configs = OnceLock::new();
    let shape = case
        .shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join("x");
    let order = if case.raster { "raster" } else { "shuffled" };
    let workload = case.workload.name();
    let budget = if case.budget_one { "cache" } else { "scan" };
    group.throughput(Throughput::Elements(case.nodes as u64));
    let available = std::thread::available_parallelism().map_or(1, usize::from);
    for &threads in workers.iter().filter(|&&w| w <= available) {
        let expected = if case.nodes >= 512 { threads } else { 1 };
        let suffix = format!(
            "{workload}-{shape}-n{}-k{}-{order}-{budget}-w{threads}",
            case.nodes, case.neighbors
        );
        let id = format!("simulate/{suffix}");
        let mut preflight = false;
        group.bench_function(&id, |b| {
            let fixture = fixture.get_or_init(|| Fixture::new(case));
            let configs = configs.get_or_init(|| benchmark_configs(fixture));
            let simulate = || pass!(simulate_engine, fixture, initial, threads, configs);
            if !preflight {
                let (fields, SimulationOutput { strict_fallback_count, level_count, max_ready_width, used_threads, collapsed_lag_count }) = simulate();
                fixture.check(&fields);
                assert_eq!(used_threads, expected);
                eprintln!("MPS_CASE\t{group_name}/{id}\t{threads}\t{used_threads}\t{}\t{level_count}\t{max_ready_width}\t{strict_fallback_count}\t{collapsed_lag_count}\t{:016x}", case.nodes, fixture.id);
                preflight = true;
            }
            b.iter(&simulate);
        });

        let id = format!("cleanup/{suffix}");
        let mut preflight = false;
        group.bench_function(&id, |b| {
            let fixture = fixture.get_or_init(|| Fixture::new(case));
            let configs = configs.get_or_init(|| benchmark_configs(fixture));
            let cleanup = || pass!(cleanup_pass_engine, fixture, complete, threads, configs);
            if !preflight {
                let (fields, output) = cleanup();
                fixture.check(&fields);
                assert_eq!(output.used_threads, expected);
                // Cleanup does not report levels.
                eprintln!(
                    "MPS_CASE\t{group_name}/{id}\t{threads}\t{}\t{}\t-\t-\t{}\t{}\t{:016x}",
                    output.used_threads,
                    case.nodes,
                    output.strict_fallback_count,
                    output.collapsed_lag_count,
                    fixture.id
                );
                preflight = true;
            }
            b.iter(&cleanup);
        });
    }
    group.finish();
}

fn engine_bench(c: &mut Criterion) {
    use Workload::*;
    let case = |shape, nodes, workload, neighbors, raster, budget_one| Case {
        shape,
        nodes,
        workload,
        neighbors,
        raster,
        budget_one,
    };
    for (fixture, workers) in [
        (
            case(&[16, 16], 256, Categorical, 16, false, false),
            &[1][..],
        ),
        (
            case(&[64, 64], 4096, Categorical, 16, false, false),
            &[1, 2, 4, 8][..],
        ),
        (
            case(&[8, 8, 9], 576, LpVariation, 16, false, false),
            &[1, 4][..],
        ),
    ] {
        engine_case(c, "engine", &fixture, workers);
    }
    for (fixture, workers) in [
        (
            case(&[64, 64], 4096, Categorical, 16, true, false),
            &[1, 4][..],
        ),
        (
            case(&[64, 64], 4096, Categorical, 64, false, true),
            &[1, 4][..],
        ),
        (case(&[64, 64], 4096, Zoned, 16, false, false), &[1][..]),
        (case(&[256, 256], 65536, Zoned, 16, false, true), &[1][..]),
    ] {
        engine_case(c, "extended", &fixture, workers);
    }
    for nodes in [256, 511, 512, 513, 1024] {
        for raster in [false, true] {
            engine_case(
                c,
                "cutoff",
                &case(&[32, 32], nodes, Categorical, 16, raster, true),
                &[4],
            );
        }
    }
}

criterion_group!(benches, block_bench, engine_bench);
criterion_main!(benches);
