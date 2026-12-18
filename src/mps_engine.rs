//! Rust-owned Direct Sampling simulation engine.
//!
//! The caller supplies the path and the random numbers. This module owns the
//! per-node computation and a deterministic level scheduler: neighbour
//! selection, search-window construction, candidate scanning, retrieval,
//! variation adjustment, and SG writes. Nodes in one dependency level are
//! independent and may be evaluated in parallel; their results are committed
//! in path order after the level completes.

mod input;
mod node;
mod schedule;

use crate::mps::MpsError;
use input::PreparedPass;
pub use input::{
    Grid, PassInputs, PathInputs, SearchParams, TrainingImages, VariableConfig, Variables,
    ZoneInputs,
};
use ndarray::{ArrayView1, ArrayViewMut2};
use node::{simulate_node, NodeScratch};
use rayon::prelude::{IntoParallelRefIterator, ParallelIterator};
use rayon::{ThreadPool, ThreadPoolBuilder};
use schedule::{cleanup_levels, group_levels, simulation_levels};
use std::sync::{Arc, Mutex, OnceLock};

/// Where the nodes of a level are evaluated.
enum Workers {
    Serial,
    /// The current Rayon pool, used for the default thread count.
    Current,
    /// A pool for an explicit thread count, shared by all passes.
    Pool(Arc<ThreadPool>),
}

/// Cache of the most recently used explicit-count pool.
///
/// Only one pool is kept, so idle workers cannot accumulate. A
/// replaced pool is dropped once the last pass using it finishes.
#[derive(Default)]
struct PoolCache {
    slot: Option<(usize, Arc<ThreadPool>)>,
}

impl PoolCache {
    fn get(&mut self, threads: usize) -> Result<Arc<ThreadPool>, MpsError> {
        if let Some((cached, pool)) = &self.slot {
            if *cached == threads {
                return Ok(Arc::clone(pool));
            }
        }
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|error| format!("could not build MPS Rayon pool: {error}"))?;
        let pool = Arc::new(pool);
        self.slot = Some((threads, Arc::clone(&pool)));
        Ok(pool)
    }
}

/// Pool with `threads` workers, built on first use and then reused by every
/// pass of every run with the same count, cleanup passes included.
fn shared_pool(threads: usize) -> Result<Arc<ThreadPool>, MpsError> {
    static POOL: OnceLock<Mutex<PoolCache>> = OnceLock::new();
    // No code panics while holding the lock, so a poisoned cache is still valid.
    POOL.get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(threads)
}

/// Scheduler diagnostics from one simulation.
pub struct SimulationOutput {
    /// Number of variable events that did not fit the TI under the strict
    /// boundary policy and were cut to their leading lags that fit.
    pub strict_fallback_count: usize,
    /// Number of deterministic dependency levels executed.
    pub level_count: usize,
    /// Largest number of mutually independent nodes in one level.
    pub max_ready_width: usize,
    /// Worker count of the pass: the requested or default count, or one below
    /// the small-path cutoff.
    pub used_threads: usize,
    /// Transformed event lags removed because multiple SG lags collapsed.
    pub collapsed_lag_count: usize,
}

/// Diagnostics from one cleanup pass.
pub struct CleanupOutput {
    /// Number of variable events that did not fit the TI under the strict
    /// boundary policy and were cut to their leading lags that fit.
    pub strict_fallback_count: usize,
    /// Transformed event lags removed because multiple SG lags collapsed.
    pub collapsed_lag_count: usize,
    /// Worker count of the pass: the requested or default count, or one below
    /// the small-path cutoff.
    pub used_threads: usize,
}

/// C-order strides. Valid for shapes whose product was checked to fit `i64`.
fn c_strides(shape: ArrayView1<'_, usize>) -> Vec<usize> {
    let mut strides = vec![1_usize; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    strides
}

/// Run one complete Direct Sampling simulation with deterministic level scheduling.
///
/// `fields` holds the initial fields, one C-order row of shape `sg_size` per
/// variable, with NaN for undefined cells; they are simulated in place.
/// Independent nodes read the same grid snapshot and commit in path order.
/// Returns a controlled error for malformed grouped inputs, before any write,
/// or for a nonfinite result, which leaves the fields partly updated.
pub fn simulate_engine(
    inputs: &PassInputs<'_>,
    mut fields: ArrayViewMut2<'_, f64>,
) -> Result<SimulationOutput, MpsError> {
    let mode = PassMode::Simulation;
    let pass = inputs.prepare(fields.view(), mode)?;
    let levels = group_levels(&simulation_levels(&pass));
    let output = run_pass(&pass, &levels, mode, &mut fields)?;
    Ok(SimulationOutput {
        strict_fallback_count: output.strict_fallback_count,
        level_count: levels.len(),
        max_ready_width: levels.iter().map(Vec::len).max().unwrap_or(0),
        used_threads: output.used_threads,
        collapsed_lag_count: output.collapsed_lag_count,
    })
}

/// Run a deterministic Gauss–Seidel cleanup pass over a complete active field.
///
/// Inputs describe this pass's visit order, draws and effective metric
/// configuration. `fields` is refreshed in place, with the same error
/// behaviour as [`simulate_engine`].
pub fn cleanup_pass_engine(
    inputs: &PassInputs<'_>,
    mut fields: ArrayViewMut2<'_, f64>,
) -> Result<CleanupOutput, MpsError> {
    let mode = PassMode::Cleanup;
    let pass = inputs.prepare(fields.view(), mode)?;
    let levels = group_levels(&cleanup_levels(&pass));
    let output = run_pass(&pass, &levels, mode, &mut fields)?;
    Ok(CleanupOutput {
        strict_fallback_count: output.strict_fallback_count,
        collapsed_lag_count: output.collapsed_lag_count,
        used_threads: output.used_threads,
    })
}

#[derive(Clone, Copy)]
enum PassMode {
    Simulation,
    Cleanup,
}

impl PassMode {
    fn is_cleanup(self) -> bool {
        matches!(self, Self::Cleanup)
    }
}

/// Paths below this many visits stay serial: building and waking a pool
/// regressed the measured 256-node case.
const MIN_PARALLEL_NODES: usize = 512;

/// Counters of one executed pass.
struct PassOutput {
    strict_fallback_count: usize,
    collapsed_lag_count: usize,
    used_threads: usize,
    /// Distinct Rayon workers that evaluated nodes.
    #[cfg(test)]
    workers: usize,
}

/// Evaluate the levels in order. Nodes of one level read the same snapshot.
fn run_pass(
    inputs: &PreparedPass<'_>,
    levels: &[Vec<usize>],
    mode: PassMode,
    fields: &mut ArrayViewMut2<'_, f64>,
) -> Result<PassOutput, MpsError> {
    let num_threads = inputs
        .search
        .num_threads
        .filter(|&threads| threads > 0)
        .unwrap_or_else(rayon::current_num_threads);
    let used_threads = if num_threads > 1 && inputs.path_flat.len() >= MIN_PARALLEL_NODES {
        num_threads
    } else {
        1
    };
    let workers_used = if used_threads == 1 {
        Workers::Serial
    } else if used_threads == rayon::current_num_threads() {
        Workers::Current
    } else {
        Workers::Pool(shared_pool(used_threads)?)
    };

    let pass = match mode {
        PassMode::Simulation => "simulation",
        PassMode::Cleanup => "cleanup",
    };
    let mut strict_fallback_count = 0_usize;
    let mut collapsed_lag_count = 0_usize;
    #[cfg(test)]
    let workers = std::sync::Mutex::new(std::collections::HashSet::new());
    // The serial path keeps one scratch for the whole pass; parallel jobs
    // each get their own. Scratch is cleared per node, so results do not depend
    // on how nodes are split among jobs.
    let mut serial_scratch = NodeScratch::default();
    for ready in levels {
        let snapshot = fields.view();
        let calculate = |scratch: &mut NodeScratch, &node: &usize| {
            #[cfg(test)]
            if let Some(worker) = rayon::current_thread_index() {
                workers.lock().unwrap().insert(worker);
            }
            let domain = &inputs.domains[inputs.path_domain[node]];
            simulate_node(node, snapshot, inputs, domain, mode, scratch)
        };
        let parallel = || -> Vec<_> {
            ready
                .par_iter()
                .map_init(NodeScratch::default, calculate)
                .collect()
        };
        let results: Vec<_> = match &workers_used {
            Workers::Serial => ready
                .iter()
                .map(|node| calculate(&mut serial_scratch, node))
                .collect(),
            Workers::Current => parallel(),
            Workers::Pool(pool) => pool.install(parallel),
        };
        // All nodes in a level read the same snapshot. Commit in ready-node
        // order after the serial or indexed-parallel calculation finishes, so
        // the same error, the first in level-then-commit order, is reported at
        // any thread count. Earlier levels are already written by then.
        for result in results {
            let result = result?;
            strict_fallback_count += result.strict_fallback_count;
            collapsed_lag_count += result.collapsed_lag_count;
            for (variable, value) in result.values {
                if !value.is_finite() {
                    return Err(format!(
                        "{pass} produced a non-finite value for variable {variable} at flat node {}",
                        result.flat
                    )
                    .into());
                }
                fields[(variable, result.flat)] = value;
            }
        }
    }

    Ok(PassOutput {
        strict_fallback_count,
        collapsed_lag_count,
        used_threads,
        #[cfg(test)]
        workers: workers.into_inner().unwrap().len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mps::Metric;
    use ndarray::{array, Array1, Array2};

    fn categorical_fixture(
        num_threads: Option<usize>,
        nodes: usize,
    ) -> (Array2<f64>, SimulationOutput) {
        let visit = (1..=nodes).step_by(2).chain((2..=nodes).step_by(2));
        let path = Array2::from_shape_vec((nodes, 1), visit.map(|i| i as i64).collect()).unwrap();
        let mut fields =
            Array2::from_shape_fn((1, nodes + 1), |(_, i)| if i == 0 { 0.0 } else { f64::NAN });
        let hard = Array2::from_shape_fn(fields.dim(), |(_, i)| u8::from(i == 0));
        let output = simulate_engine(
            &PassInputs {
                training: TrainingImages {
                    rows: array![[0.0, 1.0, 1.0, 0.0]].view(),
                    shape: array![4_usize].view(),
                    ranges: array![1.0].view(),
                    zones: None,
                },
                grid: Grid {
                    conditioned: hard.view(),
                    shape: array![nodes + 1].view(),
                    active_mask: None,
                },
                path: PathInputs {
                    coords: path.view(),
                    lag_matrices: None,
                    u_start: Array1::from_shape_fn(nodes, |i| (i % 7) as f64 / 7.0).view(),
                    u_fallback: Array2::from_elem((nodes, 1), 0.25).view(),
                    domain: Array1::zeros(nodes).view(),
                },
                offsets: array![[-1_i64], [1_i64]].view(),
                variables: Variables {
                    configs: &[VariableConfig {
                        n_neighbors: 1,
                        max_radius: None,
                        weight: 1.0,
                        metric: Metric::Categorical,
                        distance_power: 0.0,
                        cond_weight: 1.0,
                    }],
                    penalty: Array1::<f64>::zeros(0).view(),
                },
                search: SearchParams {
                    threshold: 0.0,
                    scan_fraction: 1.0,
                    random_scan: false,
                    partial_boundary: false,
                    num_threads,
                },
            },
            fields.view_mut(),
        )
        .expect("valid fixture");
        (fields, output)
    }

    #[test]
    fn stationary_engine_preserves_conditioning_and_is_thread_independent() {
        let (serial_fields, serial) = categorical_fixture(Some(1), 2);
        let (parallel_fields, parallel) = categorical_fixture(Some(4), 2);
        assert_eq!(serial_fields, parallel_fields);
        assert_eq!(serial_fields[(0, 0)], 0.0);
        assert!(serial_fields.iter().all(|value| value.is_finite()));
        assert_eq!(serial.level_count, parallel.level_count);
        assert_eq!(parallel.used_threads, 1);
    }

    #[test]
    fn small_paths_stay_serial_and_none_uses_the_current_pool() {
        for nodes in [MIN_PARALLEL_NODES - 1, MIN_PARALLEL_NODES] {
            let (explicit_fields, explicit) = categorical_fixture(Some(3), nodes);
            let (serial_fields, serial) = categorical_fixture(Some(1), nodes);
            let expected = if nodes < MIN_PARALLEL_NODES { 1 } else { 3 };
            assert_eq!(explicit.used_threads, expected);
            assert_eq!(serial.used_threads, 1);
            assert_eq!(explicit_fields, serial_fields);
            // `None` resolves to the pool the call runs in.
            let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
            let (default_fields, default) = pool.install(|| categorical_fixture(None, nodes));
            assert_eq!(default.used_threads, expected.min(2));
            assert_eq!(default_fields, serial_fields);
        }
        // `Some(0)` means the default count, like `None`.
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let (zero_fields, zero) = pool.install(|| categorical_fixture(Some(0), MIN_PARALLEL_NODES));
        let (_, default) = pool.install(|| categorical_fixture(None, MIN_PARALLEL_NODES));
        assert_eq!(zero.used_threads, 2);
        assert_eq!(zero.used_threads, default.used_threads);
        assert_eq!(
            zero_fields,
            categorical_fixture(Some(1), MIN_PARALLEL_NODES).0
        );
    }

    #[test]
    fn explicit_thread_counts_reuse_one_pool() {
        let (fields, output) = categorical_fixture(Some(5), MIN_PARALLEL_NODES);
        let (again, _) = categorical_fixture(Some(5), MIN_PARALLEL_NODES);
        assert_eq!(output.used_threads, 5);
        assert_eq!(fields, again);
        // A local cache: the global one is shared with concurrently running tests.
        let mut cache = PoolCache::default();
        let first = cache.get(5).unwrap();
        assert!(Arc::ptr_eq(&first, &cache.get(5).unwrap()));
        let other = cache.get(6).unwrap();
        assert!(!Arc::ptr_eq(&first, &other));
        // Only the latest count is kept: the cache no longer holds the first pool.
        assert_eq!(Arc::strong_count(&first), 1);
        assert!(Arc::ptr_eq(&other, &cache.get(6).unwrap()));
    }

    #[test]
    fn invalid_inputs_leave_the_fields_untouched() {
        let mut fields = array![[0.0, f64::NAN, f64::NAN]];
        let before = fields.clone();
        let result = simulate_engine(
            &PassInputs {
                training: TrainingImages {
                    rows: array![[0.0, 1.0, 1.0, 0.0]].view(),
                    shape: array![4_usize].view(),
                    ranges: array![1.0].view(),
                    zones: None,
                },
                grid: Grid {
                    conditioned: array![[1_u8, 0, 0]].view(),
                    shape: array![3_usize].view(),
                    active_mask: None,
                },
                path: PathInputs {
                    coords: array![[1_i64], [2_i64]].view(),
                    lag_matrices: None,
                    u_start: array![0.25, 0.5].view(),
                    // Out of [0, 1): rejected during validation.
                    u_fallback: array![[0.25], [1.5]].view(),
                    domain: array![0_i64, 0_i64].view(),
                },
                offsets: array![[-1_i64], [1_i64]].view(),
                variables: Variables {
                    configs: &[VariableConfig {
                        n_neighbors: 1,
                        max_radius: None,
                        weight: 1.0,
                        metric: Metric::Categorical,
                        distance_power: 0.0,
                        cond_weight: 1.0,
                    }],
                    penalty: Array1::<f64>::zeros(0).view(),
                },
                search: SearchParams {
                    threshold: 0.0,
                    scan_fraction: 1.0,
                    random_scan: false,
                    partial_boundary: false,
                    num_threads: Some(1),
                },
            },
            fields.view_mut(),
        );
        assert!(result.is_err());
        assert_eq!(fields.mapv(f64::to_bits), before.mapv(f64::to_bits));
    }

    fn cleanup_fixture(u_start: Array1<f64>, num_threads: usize) -> (Array2<f64>, usize, usize) {
        let mut fields = array![[0.0, 0.0, 1.0]];
        let output = cleanup_pass_engine(
            &PassInputs {
                training: TrainingImages {
                    rows: array![[0.0, 1.0, 1.0, 0.0]].view(),
                    shape: array![4_usize].view(),
                    ranges: array![1.0].view(),
                    zones: None,
                },
                grid: Grid {
                    conditioned: array![[1_u8, 0, 0]].view(),
                    shape: array![3_usize].view(),
                    active_mask: None,
                },
                path: PathInputs {
                    coords: array![[1_i64], [2_i64]].view(),
                    lag_matrices: None,
                    u_start: u_start.view(),
                    u_fallback: array![[0.25], [0.75]].view(),
                    domain: array![0_i64, 0_i64].view(),
                },
                offsets: array![[-1_i64], [1_i64]].view(),
                variables: Variables {
                    configs: &[VariableConfig {
                        n_neighbors: 1,
                        max_radius: None,
                        weight: 1.0,
                        metric: Metric::Categorical,
                        distance_power: 0.0,
                        cond_weight: 1.0,
                    }],
                    penalty: Array1::<f64>::zeros(0).view(),
                },
                search: SearchParams {
                    threshold: 0.0,
                    scan_fraction: 1.0,
                    random_scan: false,
                    partial_boundary: false,
                    num_threads: Some(num_threads),
                },
            },
            fields.view_mut(),
        )
        .expect("valid cleanup fixture");
        (
            fields,
            output.strict_fallback_count,
            output.collapsed_lag_count,
        )
    }

    #[test]
    fn cleanup_pass_preserves_hard_data_and_is_gauss_seidel() {
        let (fields, strict, collapsed) = cleanup_fixture(array![0.25, 0.5], 1);
        // Node 0 is hard-conditioned and must be untouched.
        assert_eq!(fields[(0, 0)], 0.0);
        // Node 1 reopens, its only neighbour is the hard 0 at lag -1; the unique
        // distance-0 TI anchor is y=1 (TI[0]==0), pasting TI[1]==1. Node 2 then
        // reads node 1's refreshed 1 (Gauss-Seidel) and pastes 1 as well.
        assert_eq!(fields, array![[0.0, 1.0, 1.0]]);
        assert_eq!(strict, 0);
        assert_eq!(collapsed, 0);
    }

    /// Small deterministic generator for fixtures.
    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state >> 11
    }

    fn uniform(state: &mut u64) -> f64 {
        lcg(state) as f64 / (1_u64 << 53) as f64
    }

    fn shuffled(mut cells: Vec<usize>, state: &mut u64) -> Vec<usize> {
        for i in (1..cells.len()).rev() {
            cells.swap(i, (lcg(state) % (i as u64 + 1)) as usize);
        }
        cells
    }

    const SIDE: usize = 36;

    /// Two-variable 2D problem that tells schedules apart: partial hard data
    /// that differs per variable, a shuffled path over every open cell, several
    /// neighbours with different counts and radii, and a random scan.
    struct ScheduleFixture {
        ti: Array2<f64>,
        fields: Array2<f64>,
        conditioned: Array2<u8>,
        path: Array2<i64>,
        u_start: Array1<f64>,
        u_fallback: Array2<f64>,
        offsets: Array2<i64>,
        configs: [VariableConfig; 2],
    }

    impl ScheduleFixture {
        fn new(seed: u64) -> Self {
            let mut state = seed;
            let ti_side = 30;
            let ti = Array2::from_shape_fn((2, ti_side * ti_side), |(variable, flat)| {
                let (i, j) = ((flat / ti_side) as f64, (flat % ti_side) as f64);
                if variable == 0 {
                    ((i / 5.0).floor() + (j / 7.0).floor()) % 3.0
                } else {
                    (i / 4.0).sin() + (j / 5.0).cos()
                }
            });
            let cells = SIDE * SIDE;
            let conditioned = Array2::from_shape_fn((2, cells), |(variable, flat)| {
                let (i, j) = (flat / SIDE, flat % SIDE);
                u8::from(if variable == 0 {
                    (7 * i + 13 * j) % 11 == 0
                } else {
                    (5 * i + 3 * j) % 13 == 0
                })
            });
            let fields = Array2::from_shape_fn((2, cells), |(variable, flat)| {
                if conditioned[(variable, flat)] == 0 {
                    f64::NAN
                } else {
                    ti[(variable, (flat * 7) % (ti_side * ti_side))]
                }
            });
            let open = (0..cells)
                .filter(|&flat| conditioned.column(flat).iter().any(|&hard| hard == 0))
                .collect();
            let order = shuffled(open, &mut state);
            assert!(order.len() >= MIN_PARALLEL_NODES);
            let path = Array2::from_shape_fn((order.len(), 2), |(row, axis)| {
                let flat = order[row];
                (if axis == 0 { flat / SIDE } else { flat % SIDE }) as i64
            });
            let u_start = Array1::from_shape_fn(order.len(), |_| uniform(&mut state));
            let u_fallback = Array2::from_shape_fn((order.len(), 2), |_| uniform(&mut state));
            let mut lags: Vec<[i64; 2]> = (-4..=4_i64)
                .flat_map(|a| (-4..=4_i64).map(move |b| [a, b]))
                .filter(|lag| *lag != [0, 0])
                .collect();
            lags.sort_by_key(|lag| (lag[0] * lag[0] + lag[1] * lag[1], *lag));
            let offsets = Array2::from_shape_fn((lags.len(), 2), |(row, axis)| lags[row][axis]);
            let configs = [
                VariableConfig {
                    n_neighbors: 8,
                    max_radius: None,
                    weight: 1.0,
                    metric: Metric::Categorical,
                    distance_power: 0.0,
                    cond_weight: 1.0,
                },
                VariableConfig {
                    n_neighbors: 5,
                    max_radius: Some(3.0),
                    weight: 0.5,
                    metric: Metric::Lp { p: 2.0 },
                    distance_power: 1.0,
                    cond_weight: 2.0,
                },
            ];
            Self {
                ti,
                fields,
                conditioned,
                path,
                u_start,
                u_fallback,
                offsets,
                configs,
            }
        }

        fn inputs(&self, num_threads: usize) -> PassInputs<'_> {
            PassInputs {
                training: TrainingImages {
                    rows: self.ti.view(),
                    shape: ArrayView1::from(&[30_usize, 30][..]),
                    ranges: ArrayView1::from(&[1.0, 4.0][..]),
                    zones: None,
                },
                grid: Grid {
                    conditioned: self.conditioned.view(),
                    shape: ArrayView1::from(&[SIDE, SIDE][..]),
                    active_mask: None,
                },
                path: PathInputs {
                    coords: self.path.view(),
                    lag_matrices: None,
                    u_start: self.u_start.view(),
                    u_fallback: self.u_fallback.view(),
                    domain: ArrayView1::from(&ZERO_DOMAINS[..self.path.nrows()]),
                },
                offsets: self.offsets.view(),
                variables: Variables {
                    configs: &self.configs,
                    penalty: ArrayView1::from(&[][..]),
                },
                search: SearchParams {
                    threshold: 0.02,
                    scan_fraction: 0.3,
                    random_scan: true,
                    partial_boundary: false,
                    num_threads: Some(num_threads),
                },
            }
        }

        /// The same problem as a cleanup pass over `complete` fields.
        fn cleanup(&self, complete: Array2<f64>, seed: u64) -> Self {
            let mut state = seed;
            let order: Vec<usize> = self
                .path
                .rows()
                .into_iter()
                .map(|row| row[0] as usize * SIDE + row[1] as usize)
                .collect();
            let order = shuffled(order, &mut state);
            Self {
                fields: complete,
                path: Array2::from_shape_fn((order.len(), 2), |(row, axis)| {
                    let flat = order[row];
                    (if axis == 0 { flat / SIDE } else { flat % SIDE }) as i64
                }),
                u_start: Array1::from_shape_fn(order.len(), |_| uniform(&mut state)),
                u_fallback: Array2::from_shape_fn((order.len(), 2), |_| uniform(&mut state)),
                ti: self.ti.clone(),
                conditioned: self.conditioned.clone(),
                offsets: self.offsets.clone(),
                configs: self.configs.clone(),
            }
        }
    }

    static ZERO_DOMAINS: [i64; SIDE * SIDE] = [0; SIDE * SIDE];

    fn bits(fields: &Array2<f64>) -> Vec<u64> {
        fields.iter().map(|value| value.to_bits()).collect()
    }

    /// Run `fixture` with one node per level as the plain sequential
    /// reference, then with the grouped levels at 1 and 4 threads.
    fn compare_with_sequential(fixture: &ScheduleFixture, mode: PassMode) -> Array2<f64> {
        let run = |threads: usize, sequential: bool| {
            let pass = fixture
                .inputs(threads)
                .prepare(fixture.fields.view(), mode)
                .unwrap();
            let node_level = match mode {
                PassMode::Simulation => simulation_levels(&pass),
                PassMode::Cleanup => cleanup_levels(&pass),
            };
            let levels: Vec<Vec<usize>> = if sequential {
                (0..pass.path_flat.len()).map(|node| vec![node]).collect()
            } else {
                group_levels(&node_level)
            };
            let width = levels.iter().map(Vec::len).max().unwrap();
            let mut fields = fixture.fields.clone();
            let output = run_pass(&pass, &levels, mode, &mut fields.view_mut()).unwrap();
            (fields, output, width, levels.len())
        };
        let (reference_fields, reference, _, _) = run(1, true);
        assert!(reference_fields.iter().all(|value| value.is_finite()));
        for threads in [1, 4] {
            let (fields, grouped, width, level_count) = run(threads, false);
            assert!(width > 1 && level_count < fixture.path.nrows());
            assert_eq!(bits(&fields), bits(&reference_fields));
            assert_eq!(
                grouped.strict_fallback_count,
                reference.strict_fallback_count
            );
            assert_eq!(grouped.collapsed_lag_count, reference.collapsed_lag_count);
            assert_eq!(grouped.used_threads, threads);
            // The parallel run really spread nodes over several workers.
            assert_eq!(grouped.workers > 1, threads > 1);
        }
        // All visits in one level read only the starting fields, which this
        // fixture must detect.
        let pass = fixture
            .inputs(1)
            .prepare(fixture.fields.view(), mode)
            .unwrap();
        let one_level = vec![(0..pass.path_flat.len()).collect::<Vec<_>>()];
        let mut wrong = fixture.fields.clone();
        run_pass(&pass, &one_level, mode, &mut wrong.view_mut()).unwrap();
        assert_ne!(bits(&wrong), bits(&reference_fields));
        reference_fields
    }

    #[test]
    fn grouped_levels_reproduce_sequential_simulation_and_cleanup() {
        let fixture = ScheduleFixture::new(11);
        let simulated = compare_with_sequential(&fixture, PassMode::Simulation);
        let cleanup = fixture.cleanup(simulated, 23);
        compare_with_sequential(&cleanup, PassMode::Cleanup);
    }

    #[test]
    fn cleanup_pass_is_deterministic() {
        let a = cleanup_fixture(array![0.25, 0.5], 1).0;
        let b = cleanup_fixture(array![0.25, 0.5], 1).0;
        assert_eq!(a, b);
    }
}
