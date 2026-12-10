//! Rust-owned Direct Sampling simulation engine.
//!
//! The caller supplies the path and the random numbers. This module owns the
//! per-node computation and a deterministic level scheduler: neighbour
//! selection, search-window construction, candidate scanning, retrieval,
//! variation adjustment, and SG writes. Nodes in one dependency level are
//! independent and may be evaluated by one simulation-local Rayon pool; their
//! results are committed in path order after the level completes.

mod input;
mod node;
mod schedule;

use crate::mps::MpsError;
use input::PreparedPass;
pub use input::{
    Grid, PassInputs, PathInputs, SearchParams, TrainingImages, VariableConfig, Variables,
    ZoneInputs,
};
use ndarray::{Array2, ArrayView1};
use node::simulate_node;
use rayon::prelude::{IntoParallelRefIterator, ParallelIterator};
use rayon::{ThreadPool, ThreadPoolBuilder};
use schedule::{
    build_cleanup_levels, build_cleanup_neighbor_cache, build_neighbor_cache, group_levels,
    CachedNode,
};

/// Result and scheduler diagnostics from one Rust-owned simulation.
pub struct SimulationOutput {
    /// Simulated variables as C-order rows, shape `(n_variables, sg_size)`.
    pub fields: Array2<f64>,
    /// Number of variable events that did not fit the TI under the strict
    /// boundary policy and were cut to their leading lags that fit.
    pub strict_fallback_count: usize,
    /// Number of deterministic dependency levels executed.
    pub level_count: usize,
    /// Largest number of mutually independent nodes in one level.
    pub max_ready_width: usize,
    /// Effective Rayon worker count after the measured small-path cutoff.
    pub used_threads: usize,
    /// Transformed event lags removed because multiple SG lags collapsed.
    pub collapsed_lag_count: usize,
}

/// Result and diagnostics from one cleanup pass.
pub struct CleanupOutput {
    /// Refreshed variables as C-order rows, shape `(n_variables, sg_size)`.
    pub fields: Array2<f64>,
    /// Number of variable events that did not fit the TI under the strict
    /// boundary policy and were cut to their leading lags that fit.
    pub strict_fallback_count: usize,
    /// Transformed event lags removed because multiple SG lags collapsed.
    pub collapsed_lag_count: usize,
    /// Effective Rayon worker count after the measured small-path cutoff.
    pub used_threads: usize,
}

/// C-order strides. Valid for shapes whose product was checked to fit `i64`.
fn c_strides(shape: ArrayView1<'_, i64>) -> Vec<i64> {
    let mut strides = vec![1_i64; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    strides
}

/// Run one complete Direct Sampling simulation with deterministic level scheduling.
///
/// Independent nodes read the same grid snapshot and commit in path order.
/// Returns a controlled error for malformed grouped inputs or nonfinite output.
pub fn simulate_engine(inputs: &PassInputs<'_>) -> Result<SimulationOutput, MpsError> {
    let mode = PassMode::Simulation;
    let pass = inputs.prepare(mode)?;
    let (cache, node_level) = build_neighbor_cache(&pass);
    let levels = group_levels(&node_level);
    let output = run_pass(&pass, &cache, &levels, mode)?;
    Ok(SimulationOutput {
        fields: output.fields,
        strict_fallback_count: output.strict_fallback_count,
        level_count: levels.len(),
        max_ready_width: levels.iter().map(Vec::len).max().unwrap_or(0),
        used_threads: output.used_threads,
        collapsed_lag_count: output.collapsed_lag_count,
    })
}

/// Run a deterministic Gauss–Seidel cleanup pass over a complete active field.
///
/// Inputs describe this pass's visit order, draws and effective metric configuration.
pub fn cleanup_pass_engine(inputs: &PassInputs<'_>) -> Result<CleanupOutput, MpsError> {
    let mode = PassMode::Cleanup;
    let pass = inputs.prepare(mode)?;
    // One neighbour cache feeds both the dependency DAG and the per-node scan.
    let cache = build_cleanup_neighbor_cache(&pass);
    let levels = group_levels(&build_cleanup_levels(&cache, &pass.positions));
    run_pass(&pass, &cache, &levels, mode)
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

fn run_pass(
    inputs: &PreparedPass<'_>,
    cache: &[CachedNode],
    levels: &[Vec<usize>],
    mode: PassMode,
) -> Result<CleanupOutput, MpsError> {
    let num_threads = inputs.search.num_threads;
    let used_threads = if num_threads > 1 && inputs.path_flat.len() >= MIN_PARALLEL_NODES {
        num_threads
    } else {
        1
    };
    let pool: Option<ThreadPool> = if used_threads > 1 {
        Some(
            ThreadPoolBuilder::new()
                .num_threads(used_threads)
                .build()
                .map_err(|error| format!("could not build MPS Rayon pool: {error}"))?,
        )
    } else {
        None
    };

    let pass = match mode {
        PassMode::Simulation => "simulation",
        PassMode::Cleanup => "cleanup",
    };
    let mut fields = inputs.grid.fields.to_owned();
    let mut strict_fallback_count = 0_usize;
    let mut collapsed_lag_count = 0_usize;
    for ready in levels {
        let calculate = |&node: &usize| {
            let domain = &inputs.domains[inputs.path_domain[node]];
            simulate_node(node, &cache[node], fields.view(), inputs, domain, mode)
        };
        let results: Vec<_> = if let Some(pool) = &pool {
            pool.install(|| ready.par_iter().map(calculate).collect())
        } else {
            ready.iter().map(calculate).collect()
        };
        // All nodes in a level read the same snapshot. Commit in ready-node
        // order after the serial or indexed-parallel calculation finishes, so
        // the first error in path order is reported at any thread count.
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

    Ok(CleanupOutput {
        fields,
        strict_fallback_count,
        collapsed_lag_count,
        used_threads,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mps::Metric;
    use ndarray::{array, Array1};

    fn categorical_fixture(num_threads: usize, nodes: usize) -> SimulationOutput {
        let visit = (1..=nodes).step_by(2).chain((2..=nodes).step_by(2));
        let path = Array2::from_shape_vec((nodes, 1), visit.map(|i| i as i64).collect()).unwrap();
        let initial =
            Array2::from_shape_fn((1, nodes + 1), |(_, i)| if i == 0 { 0.0 } else { f64::NAN });
        let hard = Array2::from_shape_fn(initial.dim(), |(_, i)| u8::from(i == 0));
        simulate_engine(&PassInputs {
            training: TrainingImages {
                rows: array![[0.0, 1.0, 1.0, 0.0]].view(),
                shape: array![4_i64].view(),
                ranges: array![1.0].view(),
                zones: None,
            },
            grid: Grid {
                fields: initial.view(),
                conditioned: hard.view(),
                shape: array![(nodes + 1) as i64].view(),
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
        })
        .expect("valid fixture")
    }

    #[test]
    fn stationary_engine_preserves_conditioning_and_is_thread_independent() {
        let serial = categorical_fixture(1, 2);
        let parallel = categorical_fixture(4, 2);
        assert_eq!(serial.fields, parallel.fields);
        assert_eq!(serial.fields[(0, 0)], 0.0);
        assert!(serial.fields.iter().all(|value| value.is_finite()));
        assert_eq!(serial.level_count, parallel.level_count);
        assert_eq!(parallel.used_threads, 1);
    }

    #[test]
    fn scheduler_is_thread_independent_at_parallel_cutoff() {
        for nodes in [
            MIN_PARALLEL_NODES - 1,
            MIN_PARALLEL_NODES,
            MIN_PARALLEL_NODES + 1,
        ] {
            let serial = categorical_fixture(1, nodes);
            let requested_parallel = categorical_fixture(4, nodes);
            assert_eq!(serial.used_threads, 1);
            assert_eq!(
                requested_parallel.used_threads,
                if nodes < MIN_PARALLEL_NODES { 1 } else { 4 }
            );
            assert!(serial.max_ready_width > 1);
            assert_eq!(serial.fields, requested_parallel.fields);
            assert_eq!(serial.level_count, requested_parallel.level_count);
            assert_eq!(serial.max_ready_width, requested_parallel.max_ready_width);
            assert_eq!(
                serial.strict_fallback_count,
                requested_parallel.strict_fallback_count
            );
            assert_eq!(
                serial.collapsed_lag_count,
                requested_parallel.collapsed_lag_count
            );
        }
    }

    fn cleanup_fixture(u_start: Array1<f64>, num_threads: usize) -> (Array2<f64>, usize, usize) {
        let output = cleanup_pass_engine(&PassInputs {
            training: TrainingImages {
                rows: array![[0.0, 1.0, 1.0, 0.0]].view(),
                shape: array![4_i64].view(),
                ranges: array![1.0].view(),
                zones: None,
            },
            grid: Grid {
                fields: array![[0.0, 0.0, 1.0]].view(),
                conditioned: array![[1_u8, 0, 0]].view(),
                shape: array![3_i64].view(),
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
                num_threads,
            },
        })
        .expect("valid cleanup fixture");
        (
            output.fields,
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

    /// Cleanup over `nodes + 1` cells, visiting odd cells and then even cells.
    fn wide_cleanup(num_threads: usize, nodes: usize) -> (CleanupOutput, usize) {
        let visit = (1..=nodes).step_by(2).chain((2..=nodes).step_by(2));
        let path = Array2::from_shape_vec((nodes, 1), visit.map(|i| i as i64).collect()).unwrap();
        let fields = Array2::from_shape_fn((1, nodes + 1), |(_, i)| ((i / 3) % 2) as f64);
        let hard = Array2::from_shape_fn(fields.dim(), |(_, i)| u8::from(i == 0));
        let shape = array![(nodes + 1) as i64];
        let u_start = Array1::from_shape_fn(nodes, |i| (i % 7) as f64 / 7.0);
        let u_fallback = Array2::from_elem((nodes, 1), 0.25);
        let domain = Array1::zeros(nodes);
        let ti = array![[0.0, 0.0, 1.0, 1.0, 1.0, 0.0]];
        let ti_shape = array![6_i64];
        let ranges = array![1.0];
        let offsets = array![[-1_i64], [1_i64]];
        let penalty = Array1::<f64>::zeros(0);
        let configs = [VariableConfig {
            n_neighbors: 2,
            max_radius: None,
            weight: 1.0,
            metric: Metric::Categorical,
            distance_power: 0.0,
            cond_weight: 1.0,
        }];
        let inputs = PassInputs {
            training: TrainingImages {
                rows: ti.view(),
                shape: ti_shape.view(),
                ranges: ranges.view(),
                zones: None,
            },
            grid: Grid {
                fields: fields.view(),
                conditioned: hard.view(),
                shape: shape.view(),
                active_mask: None,
            },
            path: PathInputs {
                coords: path.view(),
                lag_matrices: None,
                u_start: u_start.view(),
                u_fallback: u_fallback.view(),
                domain: domain.view(),
            },
            offsets: offsets.view(),
            variables: Variables {
                configs: &configs,
                penalty: penalty.view(),
            },
            search: SearchParams {
                threshold: 0.0,
                scan_fraction: 1.0,
                random_scan: false,
                partial_boundary: false,
                num_threads,
            },
        };
        let pass = inputs.prepare(PassMode::Cleanup).unwrap();
        let cache = build_cleanup_neighbor_cache(&pass);
        let levels = group_levels(&build_cleanup_levels(&cache, &pass.positions));
        let width = levels.iter().map(Vec::len).max().unwrap_or(0);
        (cleanup_pass_engine(&inputs).unwrap(), width)
    }

    #[test]
    fn cleanup_is_thread_independent_around_parallel_cutoff() {
        for nodes in [
            MIN_PARALLEL_NODES - 1,
            MIN_PARALLEL_NODES,
            2 * MIN_PARALLEL_NODES,
        ] {
            let (serial, width) = wide_cleanup(1, nodes);
            assert!(width > 1);
            assert_eq!(serial.used_threads, 1);
            for threads in [2, 4] {
                let (parallel, _) = wide_cleanup(threads, nodes);
                let expected = if nodes < MIN_PARALLEL_NODES {
                    1
                } else {
                    threads
                };
                assert_eq!(parallel.used_threads, expected);
                assert_eq!(serial.fields, parallel.fields);
                assert_eq!(serial.strict_fallback_count, parallel.strict_fallback_count);
                assert_eq!(serial.collapsed_lag_count, parallel.collapsed_lag_count);
            }
        }
    }

    #[test]
    fn cleanup_pass_is_deterministic() {
        let a = cleanup_fixture(array![0.25, 0.5], 1).0;
        let b = cleanup_fixture(array![0.25, 0.5], 1).0;
        assert_eq!(a, b);
    }
}
