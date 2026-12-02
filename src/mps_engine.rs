//! Rust-owned Direct Sampling simulation engine.
//!
//! Python supplies path and random-number generation. This module owns the per-node computation and a
//! deterministic level scheduler: neighbour selection, search-window
//! construction, candidate scanning, retrieval, variation adjustment, and SG
//! writes. Nodes in one dependency level are independent and may be evaluated
//! by one simulation-local Rayon pool; their results are committed in path
//! order after the level completes.

mod input;
mod node;
mod schedule;

use input::{Domain, PassInputs};
use ndarray::{Array2, ArrayView1, ArrayView2, ArrayView3};
use node::simulate_node;
use rayon::prelude::{IntoParallelRefIterator, ParallelIterator};
use rayon::{ThreadPool, ThreadPoolBuilder};
use schedule::{
    build_cleanup_levels, build_cleanup_neighbor_cache, build_neighbor_cache, CachedNode,
};

/// Result and scheduler diagnostics from one Rust-owned simulation.
pub struct SimulationOutput {
    /// Simulated variables as C-order rows, shape `(n_variables, sg_size)`.
    pub fields: Array2<f64>,
    /// Number of strict windows that required the established partial fallback.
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

fn c_strides(shape: ArrayView1<'_, i64>) -> Vec<i64> {
    let mut strides = vec![1_i64; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    strides
}

fn flat_index(coords: &[i64], strides: &[i64]) -> usize {
    flat_index_iter(coords.iter().copied(), strides)
}

fn flat_index_iter(coords: impl Iterator<Item = i64>, strides: &[i64]) -> usize {
    coords
        .zip(strides.iter())
        .map(|(coordinate, &stride)| coordinate * stride)
        .sum::<i64>() as usize
}

/// Run one complete MPS simulation with a deterministic scheduler.
///
/// Python supplies the simulation path and per-node random values so seeded
/// behavior follows the frontend random-stream contract. Rust owns all
/// per-node work. The
/// path-derived neighbour graph is converted to fixed dependency levels;
/// nodes inside one level are independent, calculated in parallel, and then
/// committed in path order. Candidate/lag reductions remain sequential.
///
/// `max_radius` uses `NaN` to represent Python's `None`. `metric_kinds` uses
/// `0` for categorical, `1` for continuous Lp, `2` for variation, and `3` for
/// categorical with a per-variable penalty matrix.
/// `partial_boundary == false` means strict mode with the established partial
/// fallback when the complete event cannot fit.
///
/// # Arguments
///
/// * `ti` – Float64 TI rows, shape `(n_variables, ti_size)`.
/// * `ti_shape` – Shared TI shape.
/// * `initial_fields` – Initial SG rows with unknown cells as `NaN`.
/// * `conditioned` – Conditioning mask, shape matching `initial_fields`.
/// * `sim_shape` – Shared SG shape.
/// * `path` – Pre-generated unknown-node path, shape `(n_nodes, dim)`.
/// * `lag_matrices` – Optional per-node SG-to-TI matrices, shape `(n_nodes, dim, dim)`;
///   an empty first axis selects the stationary identity path.
/// * `u_start` – Per-node scan-start uniforms.
/// * `u_fallback` – Per-node fallback uniforms, shape `(n_nodes, dim)`.
/// * `offsets` – Canonically ordered nonzero SG offsets.
/// * `n_neighbors` – Maximum event size per variable.
/// * `max_radius` – Radius per variable (`NaN` means unlimited).
/// * `variable_weights` – Normalized multivariate weights.
/// * `metric_kinds` – Distance kind per variable.
/// * `has_nan`: compatibility flags, one per variable. Missingness is recomputed
///   from the actual TI of each domain.
/// * `d_max` – Continuous normalization ranges.
/// * `p_norm` – Lp or variation exponent per variable.
/// * `threshold` – Best within the capped candidate budget when zero;
///   strict early acceptance for a positive DS threshold.
/// * `scan_fraction` – Candidate budget relative to selected TI size, capped
///   to the valid window; cleanup effort may produce a value above one.
/// * `distance_power` – Spatial event-weight exponent.
/// * `cond_weight` – Conditioning-event weight multiplier.
/// * `partial_boundary` – Select partial instead of strict-first geometry.
/// * `num_threads` – Size of the one simulation-local Rayon pool.
///
/// # Returns
///
/// Simulated fields plus deterministic scheduler diagnostics, or an error for
/// inconsistent internal inputs or a generated `NaN` value.
#[allow(clippy::too_many_arguments)]
pub fn simulate_engine(
    ti: ArrayView2<'_, f64>,
    ti_shape: ArrayView1<'_, i64>,
    initial_fields: ArrayView2<'_, f64>,
    conditioned: ArrayView2<'_, u8>,
    sim_shape: ArrayView1<'_, i64>,
    path: ArrayView2<'_, i64>,
    lag_matrices: ArrayView3<'_, f64>,
    u_start: ArrayView1<'_, f64>,
    u_fallback: ArrayView2<'_, f64>,
    offsets: ArrayView2<'_, i64>,
    n_neighbors: ArrayView1<'_, i64>,
    max_radius: ArrayView1<'_, f64>,
    variable_weights: ArrayView1<'_, f64>,
    metric_kinds: ArrayView1<'_, i64>,
    has_nan: ArrayView1<'_, u8>,
    d_max: ArrayView1<'_, f64>,
    p_norm: ArrayView1<'_, f64>,
    penalty_flat: ArrayView1<'_, f64>,
    penalty_offsets: ArrayView1<'_, i64>,
    penalty_ncat: ArrayView1<'_, i64>,
    threshold: f64,
    scan_fraction: f64,
    random_scan: bool,
    distance_power: ArrayView1<'_, f64>,
    cond_weight: ArrayView1<'_, f64>,
    partial_boundary: bool,
    num_threads: usize,
    zone_ti: ArrayView2<'_, f64>,
    zone_offsets: ArrayView1<'_, i64>,
    zone_shapes: ArrayView2<'_, i64>,
    zone_d_max: ArrayView2<'_, f64>,
    node_domain: ArrayView1<'_, i64>,
    active_mask: Option<ArrayView1<'_, u8>>,
) -> Result<SimulationOutput, String> {
    let inputs = PassInputs {
        ti,
        ti_shape,
        fields: initial_fields,
        conditioned,
        sim_shape,
        path,
        lag_matrices,
        u_start,
        u_fallback,
        offsets,
        n_neighbors,
        max_radius,
        variable_weights,
        metric_kinds,
        has_nan,
        d_max,
        p_norm,
        penalty_flat,
        penalty_offsets,
        penalty_ncat,
        threshold,
        scan_fraction,
        random_scan,
        distance_power,
        cond_weight,
        partial_boundary,
        zone_ti,
        zone_offsets,
        zone_shapes,
        zone_d_max,
        node_domain,
        active_mask,
    };
    let mode = PassMode::Simulation;
    let domains = inputs.prepare(mode)?;
    let cache = build_neighbor_cache(
        path,
        sim_shape,
        offsets,
        conditioned,
        n_neighbors,
        max_radius,
        active_mask,
    );
    let level_count = cache
        .iter()
        .map(|node| node.level)
        .max()
        .map_or(0, |level| level + 1);
    let mut levels = vec![Vec::new(); level_count];
    for (node, cached) in cache.iter().enumerate() {
        levels[cached.level].push(node);
    }
    let max_ready_width = levels.iter().map(Vec::len).max().unwrap_or(0);
    let output = run_pass(&inputs, &domains, &cache, &levels, num_threads, mode)?;
    Ok(SimulationOutput {
        fields: output.fields,
        strict_fallback_count: output.strict_fallback_count,
        level_count,
        max_ready_width,
        used_threads: output.used_threads,
        collapsed_lag_count: output.collapsed_lag_count,
    })
}

/// Run one deterministic post-processing (cleanup) pass (Meerschman et al.
/// 2013, Sect. 4).
///
/// Re-simulates every node of `path` against an already-complete field as a
/// Gauss-Seidel sweep: each node reads the refreshed values of earlier-visited
/// neighbours and the stale values of later ones, so one pass refines the
/// realization instead of redrawing it. The sweep is expressed as the
/// position-oriented dependency DAG of `build_cleanup_levels` and run with
/// the same level scheduler as [`simulate_engine`], so the output is
/// **bit-identical for any `num_threads`** (serial == parallel).
///
/// Each node's non-conditioned variables are its scan targets (their stale
/// value suppressed as a self-constraint via `simulate_node`'s `cleanup`
/// mode); conditioned (hard) variables are never rewritten and still act as
/// `h = 0` collocated constraints. The search config (TI, metrics, weights,
/// `n_neighbors`, `scan_fraction`, penalties) is the caller's *effective*
/// post-pass config, so a `metric_kinds`/paste-rule override (e.g.
/// variation↔Lp) takes effect here, including the variation mean-shift which
/// `simulate_node` keys off `metric_kinds`.
///
/// `fields_in` is the complete current field; the returned array is the updated
/// field. Arguments mirror [`simulate_engine`]; `path` is this pass's
/// eligible-node visit order and `u_start`/`u_fallback` are its per-node draws.
/// Returns the field plus the strict-fallback count, collapsed-lag count, and
/// the effective thread count after the small-path cutoff.
#[allow(clippy::too_many_arguments)]
pub fn cleanup_pass_engine(
    ti: ArrayView2<'_, f64>,
    ti_shape: ArrayView1<'_, i64>,
    fields_in: ArrayView2<'_, f64>,
    conditioned: ArrayView2<'_, u8>,
    sim_shape: ArrayView1<'_, i64>,
    path: ArrayView2<'_, i64>,
    lag_matrices: ArrayView3<'_, f64>,
    u_start: ArrayView1<'_, f64>,
    u_fallback: ArrayView2<'_, f64>,
    offsets: ArrayView2<'_, i64>,
    n_neighbors: ArrayView1<'_, i64>,
    max_radius: ArrayView1<'_, f64>,
    variable_weights: ArrayView1<'_, f64>,
    metric_kinds: ArrayView1<'_, i64>,
    has_nan: ArrayView1<'_, u8>,
    d_max: ArrayView1<'_, f64>,
    p_norm: ArrayView1<'_, f64>,
    penalty_flat: ArrayView1<'_, f64>,
    penalty_offsets: ArrayView1<'_, i64>,
    penalty_ncat: ArrayView1<'_, i64>,
    threshold: f64,
    scan_fraction: f64,
    random_scan: bool,
    distance_power: ArrayView1<'_, f64>,
    cond_weight: ArrayView1<'_, f64>,
    partial_boundary: bool,
    num_threads: usize,
    zone_ti: ArrayView2<'_, f64>,
    zone_offsets: ArrayView1<'_, i64>,
    zone_shapes: ArrayView2<'_, i64>,
    zone_d_max: ArrayView2<'_, f64>,
    node_domain: ArrayView1<'_, i64>,
    active_mask: Option<ArrayView1<'_, u8>>,
) -> Result<(Array2<f64>, usize, usize, usize), String> {
    let inputs = PassInputs {
        ti,
        ti_shape,
        fields: fields_in,
        conditioned,
        sim_shape,
        path,
        lag_matrices,
        u_start,
        u_fallback,
        offsets,
        n_neighbors,
        max_radius,
        variable_weights,
        metric_kinds,
        has_nan,
        d_max,
        p_norm,
        penalty_flat,
        penalty_offsets,
        penalty_ncat,
        threshold,
        scan_fraction,
        random_scan,
        distance_power,
        cond_weight,
        partial_boundary,
        zone_ti,
        zone_offsets,
        zone_shapes,
        zone_d_max,
        node_domain,
        active_mask,
    };
    let mode = PassMode::Cleanup;
    let domains = inputs.prepare(mode)?;
    // One neighbour cache feeds both the dependency DAG and the per-node scan.
    let cache = build_cleanup_neighbor_cache(
        path,
        sim_shape,
        offsets,
        n_neighbors,
        max_radius,
        ti.nrows(),
        active_mask,
    );
    let (levels, _level_count, _max_width) = build_cleanup_levels(&cache, path, sim_shape);

    let output = run_pass(&inputs, &domains, &cache, &levels, num_threads, mode)?;
    Ok((
        output.fields,
        output.strict_fallback_count,
        output.collapsed_lag_count,
        output.used_threads,
    ))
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

struct PassOutput {
    fields: Array2<f64>,
    strict_fallback_count: usize,
    collapsed_lag_count: usize,
    used_threads: usize,
}

fn run_pass(
    inputs: &PassInputs<'_>,
    domains: &[Domain<'_>],
    cache: &[CachedNode],
    levels: &[Vec<usize>],
    num_threads: usize,
    mode: PassMode,
) -> Result<PassOutput, String> {
    // Building/waking a pool regressed the measured 256-node small case. Keep
    // paths below 512 nodes serial to avoid pool setup overhead.
    let used_threads = if num_threads > 1 && inputs.path.nrows() >= 512 {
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
    let mut fields = inputs.fields.to_owned();
    let mut strict_fallback_count = 0_usize;
    let mut collapsed_lag_count = 0_usize;
    for ready in levels {
        let calculate = |node: &usize| {
            let domain = &domains[inputs.node_domain[*node] as usize];
            simulate_node(*node, &cache[*node], fields.view(), inputs, domain, mode)
        };
        let results: Vec<_> = if let Some(pool) = &pool {
            pool.install(|| ready.par_iter().map(calculate).collect())
        } else {
            ready.iter().map(calculate).collect()
        };
        // All nodes in a level read the same snapshot. Commit in ready-node
        // order after the serial or indexed-parallel calculation finishes.
        for result in results {
            strict_fallback_count += result.strict_fallback_count;
            collapsed_lag_count += result.collapsed_lag_count;
            for (variable, value) in result.values {
                if !value.is_finite() {
                    return Err(format!(
                        "{pass} produced a non-finite value for variable {variable} at flat node {}",
                        result.flat
                    ));
                }
                fields[(variable, result.flat)] = value;
            }
        }
    }

    Ok(PassOutput {
        fields,
        strict_fallback_count,
        collapsed_lag_count,
        used_threads,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Array1, Array3};

    fn categorical_fixture(num_threads: usize) -> SimulationOutput {
        simulate_engine(
            array![[0.0, 1.0, 1.0, 0.0]].view(),
            array![4_i64].view(),
            array![[0.0, f64::NAN, f64::NAN]].view(),
            array![[1_u8, 0, 0]].view(),
            array![3_i64].view(),
            array![[1_i64], [2_i64]].view(),
            Array3::<f64>::zeros((0, 1, 1)).view(),
            array![0.0, 0.5].view(),
            array![[0.25], [0.75]].view(),
            array![[-1_i64], [1_i64]].view(),
            array![1_i64].view(),
            array![f64::NAN].view(),
            array![1.0].view(),
            array![0_i64].view(),
            array![0_u8].view(),
            array![1.0].view(),
            array![1.0].view(),
            Array1::<f64>::zeros(0).view(),
            array![0_i64].view(),
            array![0_i64].view(),
            0.0,
            1.0,
            false,
            array![0.0].view(),
            array![1.0].view(),
            false,
            num_threads,
            Array2::<f64>::zeros((1, 0)).view(),
            array![0_i64].view(),
            Array2::<i64>::zeros((0, 1)).view(),
            Array2::<f64>::zeros((0, 1)).view(),
            array![0_i64, 0_i64].view(),
            None,
        )
        .expect("valid fixture")
    }

    #[test]
    fn stationary_engine_preserves_conditioning_and_is_thread_independent() {
        let serial = categorical_fixture(1);
        let parallel = categorical_fixture(4);
        assert_eq!(serial.fields, parallel.fields);
        assert_eq!(serial.fields[(0, 0)], 0.0);
        assert!(serial.fields.iter().all(|value| value.is_finite()));
        assert_eq!(serial.level_count, parallel.level_count);
        assert_eq!(parallel.used_threads, 1);
    }

    fn cleanup_fixture(u_start: Array1<f64>, num_threads: usize) -> (Array2<f64>, usize, usize) {
        let (fields, strict, collapsed, _used) = cleanup_pass_engine(
            array![[0.0, 1.0, 1.0, 0.0]].view(),
            array![4_i64].view(),
            array![[0.0, 0.0, 1.0]].view(),
            array![[1_u8, 0, 0]].view(),
            array![3_i64].view(),
            array![[1_i64], [2_i64]].view(),
            Array3::<f64>::zeros((0, 1, 1)).view(),
            u_start.view(),
            array![[0.25], [0.75]].view(),
            array![[-1_i64], [1_i64]].view(),
            array![1_i64].view(),
            array![f64::NAN].view(),
            array![1.0].view(),
            array![0_i64].view(),
            array![0_u8].view(),
            array![1.0].view(),
            array![1.0].view(),
            Array1::<f64>::zeros(0).view(),
            array![0_i64].view(),
            array![0_i64].view(),
            0.0,
            1.0,
            false,
            array![0.0].view(),
            array![1.0].view(),
            false,
            num_threads,
            Array2::<f64>::zeros((1, 0)).view(),
            array![0_i64].view(),
            Array2::<i64>::zeros((0, 1)).view(),
            Array2::<f64>::zeros((0, 1)).view(),
            array![0_i64, 0_i64].view(),
            None,
        )
        .expect("valid cleanup fixture");
        (fields, strict, collapsed)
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

    #[test]
    fn cleanup_pass_is_deterministic() {
        let a = cleanup_fixture(array![0.25, 0.5], 1).0;
        let b = cleanup_fixture(array![0.25, 0.5], 1).0;
        assert_eq!(a, b);
    }
}
