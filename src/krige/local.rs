//! Local (moving-neighborhood) kriging of one or many fields.
//!
//! Every target point is kriged from the conditioning points within
//! `local_radius`, optionally only from the nearest `max_neighbors` of them
//! with a value in the field. Positions are assumed already isometrized (anisotropy and
//! rotation stay on the Python side), so every distance is a plain Euclidean
//! norm. Unlike global kriging (see [`crate::krige::global`]) every
//! neighborhood is a different small system that needs its own solve.
//!
//! The conditioning values are a matrix `(T, n)`: one row per field
//! (e.g. one time step of measurements at the
//! conditioning points), NaN marks a missing value in that field. A single
//! field is the case `T = 1`. The results have the same layout `(T, m)`.
//!
//! For one target point the kriging weights depend on positions, covariance
//! model, drift and *which neighbors have data* -- never on the values. So
//! they are computed once per neighbor mask and reused for all fields with
//! that mask:
//!
//! ```text
//! for each target j (in parallel):
//!     neighbors, full covariance matrix, drift      <- once per target
//!     cache = {}                                    <- per target only
//!     for each field t:
//!         key = which neighbors have data at t      <- bitset
//!         weights = cache[key] or solve(sub-system of the full matrix)
//!         field[t, j] = weights . values
//! ```
//!
//! Each target is handled by one task from start to end and writes only
//! its own output column, so there is no synchronization between threads,
//! and the cache only lives while that target is processed.
//!
//! # Layout of a local system
//!
//! A system with `k` neighbors and `p` constraints is
//!
//! ```text
//! [ C   F ] [ w  ]   [ r ]      C: (k, k) covariance between neighbors (+ cond_err)
//! [ F^T 0 ] [ mu ] = [ f ]      F: (k, p) constraint columns
//!                               r: (k,)   covariance between neighbors and target
//!                               f: (p,)   constraint values at the target
//! ```
//!
//! Constraints are always ordered **unbiasedness first** (a column of ones,
//! `f = 1`), **then the drift terms** (drift values at the neighbors, `f` =
//! drift values at the target). It is solved by [`solve_saddle_point`]
//! (Cholesky + Schur complement, dense fallback; see
//! [`crate::krige::solve`]).
//!
//! # Small neighborhoods
//!
//! ```text
//! n = neighbors with data in this field,  p = unbiased + drift terms
//!
//! n < min_neighbors  ->  NaN  (n = 0: always NaN, no error)
//! n <= p             ->  ALL DRIFT TERMS DROPPED: ordinary kriging
//!                        (simple kriging if not unbiased)
//! drift contradicts  ->  ALL DRIFT TERMS DROPPED (see below)
//! otherwise          ->  kriging as requested
//! ```
//!
//! Which case applies depends only on the neighbors with data (and the
//! target), so it is part of the cached solution of a neighbor mask. The
//! rules live in [`drift_terms_used`] and [`drift_contradicts`].
//!
//! # Too few neighbors for the drift: why the drift is dropped
//!
//! With `n <= p` the constraints alone fix the weights and the covariance
//! model has no influence. For example external drift kriging with two
//! neighbors (`p = 2`) solves `w1 + w2 = 1`, `w1 h1 + w2 h2 = h0`, so
//! `w1 = (h0 - h2) / (h1 - h2)`: a straight line through two points,
//! singular for `h1 = h2` and extrapolating (negative weights) whenever
//! `h0` lies outside `[h1, h2]`. With one neighbor there is no solution at
//! all. Ordinary kriging is well-defined for any `n >= 1`. The returned
//! kriging variance is the one of the system actually solved.
//!
//! # A drift that contradicts the neighbors: why the drift is dropped
//!
//! With enough neighbors the constraints can still contradict each other.
//! External drift kriging with the same elevation `h` at all neighbors
//! (flat terrain, or a covariate that is 0 everywhere around) asks for
//! `sum w = 1` and `h sum w = h0`, impossible for `h0 != h`: the data
//! carry no information on how the value changes with the drift. The
//! least-squares fallback of the solver would return a compromise (e.g. a
//! sum of weights of 2) without any warning. So all drift terms are dropped
//! in that case as well, see [`drift_contradicts`]. Dependent drift terms
//! that the target fits (target at the same elevation, or for a linear
//! drift neighbors on a straight line and the target on that line) only
//! repeat a constraint and are kept.
//!
//! Contradicting constraints are always (nearly) linearly dependent, and
//! then the fast path of the solver (Cholesky + Schur complement) fails. So
//! the check only runs in that rare case and costs nothing otherwise.

use std::collections::HashMap;
use std::num::NonZeroUsize;

use ndarray::{Array2, ArrayView1, ArrayView2, ArrayViewMut1, Axis, Zip};
use pyo3::IntoPyObject;
use rayon::prelude::*;

use crate::covmodel::CovModel;
use crate::krige::neighbors::Neighbors;
use crate::krige::solve::{solve_fallback, solve_fast, solve_saddle_point};
use crate::krige::KrigeError;

/// Number of drift terms to use for a neighborhood of `n_neighbors`
/// neighbors with data.
///
/// **All drift terms are dropped** (returns 0) if there are not more
/// neighbors than constraints, i.e. `n_neighbors <= unbiased + drift_no`.
/// The system is then ordinary kriging (or simple kriging if `unbiased` is
/// false). Otherwise all `drift_no` terms are used. Without drift terms
/// nothing changes.
///
/// The unbiasedness condition is never dropped. Constraints are always
/// ordered unbiasedness first, then drift, so the reduced system is the
/// full one without its last `drift_no` rows/columns.
pub(crate) fn drift_terms_used(n_neighbors: usize, unbiased: bool, drift_no: usize) -> usize {
    if n_neighbors <= unbiased as usize + drift_no {
        0
    } else {
        drift_no
    }
}

/// Relative tolerance of [`numerical_rank`]: a column counts as linearly
/// dependent on the earlier ones if not more than `DRIFT_EPS` of its length
/// is left after removing their part. The check only runs after the fast
/// solver rejected a system. Its pivot tolerance (`1e-12`, see
/// [`crate::krige::solve`]) applies to squared lengths (the Schur complement
/// `F^T C^-1 F`), so this is its square root.
const DRIFT_EPS: f64 = 1e-6;

/// Numerical rank of the columns of `mat` (column-major, `rows` rows):
/// modified Gram-Schmidt in place, counting the columns with more than
/// `DRIFT_EPS` of their length left. A zero column doesn't count.
fn numerical_rank(rows: usize, mat: &mut [f64]) -> usize {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    // columns `0..rank` hold an orthonormal basis of the columns so far
    let mut rank = 0;
    for q in 0..mat.len() / rows {
        let (basis, rest) = mat.split_at_mut(rank * rows);
        let col = &mut rest[(q - rank) * rows..(q - rank + 1) * rows];
        let length = dot(col, col).sqrt();
        for b in basis.chunks_exact(rows) {
            let part = dot(b, col);
            col.iter_mut().zip(b).for_each(|(v, x)| *v -= part * x);
        }
        let left = dot(col, col).sqrt();
        if left > DRIFT_EPS * length {
            col.iter_mut().for_each(|v| *v /= left);
            // move it next to the basis
            let start = (q - rank) * rows;
            rest.copy_within(start..start + rows, 0);
            rank += 1;
        }
    }
    rank
}

/// Whether the constraints `F^T w = f` of a neighborhood contradict each
/// other, so the drift has to be dropped (see the module docs).
///
/// `con(i, q)` is the constraint column `q` at neighbor `i` (`k`
/// neighbors, `p` constraints: ones for unbiasedness, then the drift
/// values), `f` the constraint values at the target.
///
/// That is the case if the columns of `F` are linearly dependent, but `f`
/// doesn't follow the same dependence: `[F; f^T]` then has a higher rank
/// than `F`. With linearly independent columns there is always a solution
/// (and the fast solver succeeds, so this is only called if it fails).
pub(crate) fn drift_contradicts(
    k: usize,
    p: usize,
    con: impl Fn(usize, usize) -> f64,
    f: &[f64],
) -> bool {
    let gather = |rows: usize| -> Vec<f64> {
        (0..p)
            .flat_map(|q| (0..rows).map(move |i| (q, i)))
            .map(|(q, i)| if i < k { con(i, q) } else { f[q] })
            .collect()
    };
    let rank = numerical_rank(k, &mut gather(k));
    rank < p && numerical_rank(k + 1, &mut gather(k + 1)) > rank
}

/// Euclidean distance between two points (columns of a position array).
pub(crate) fn euclidean_dist(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
    Zip::from(a)
        .and(b)
        .fold(0.0, |acc, &x, &y| acc + (x - y) * (x - y))
        .sqrt()
}

/// Counters describing the work done (how much the cache saved, how many
/// values were left NaN or kriged without drift). Converted to a Python
/// `dict` with the field names as keys.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, IntoPyObject)]
pub(crate) struct LocalKrigeStats {
    /// Number of kriging systems actually solved.
    pub(crate) n_solves: usize,
    /// Fields that reused the previous field's weights (same neighbor mask).
    pub(crate) n_hits_last: usize,
    /// Fields that reused weights of an earlier mask from the per-target
    /// hash map.
    pub(crate) n_hits_hash: usize,
    /// (target, field) pairs left as NaN: fewer than `min_neighbors`
    /// (including targets without neighbors) or an unknown (non-finite)
    /// drift at the target.
    pub(crate) n_skipped: usize,
    /// (target, field) pairs kriged **without drift** because there were
    /// not more neighbors with data than constraints (see
    /// [`drift_terms_used`]) or the drift at the target contradicts the
    /// drift at the neighbors (see [`drift_contradicts`]). Always 0 without
    /// drift terms.
    pub(crate) n_without_drift: usize,
    /// Largest number of distinct masks cached for one target.
    pub(crate) max_masks_per_target: usize,
}

impl LocalKrigeStats {
    fn merge(self, other: Self) -> Self {
        Self {
            n_solves: self.n_solves + other.n_solves,
            n_hits_last: self.n_hits_last + other.n_hits_last,
            n_hits_hash: self.n_hits_hash + other.n_hits_hash,
            n_skipped: self.n_skipped + other.n_skipped,
            n_without_drift: self.n_without_drift + other.n_without_drift,
            max_masks_per_target: self.max_masks_per_target.max(other.max_masks_per_target),
        }
    }
}

/// Output of [`calc_field_krige_local`]. All arrays have the shape
/// `(T, m)`: one row per field, one column per target point
#[derive(Debug, Clone)]
pub(crate) struct LocalKrigeResult {
    /// Raw kriging estimate, NaN where fewer than `min_neighbors` were
    /// available (always NaN without neighbors). Kriged without drift where
    /// `n <= unbiased + drift terms` neighbors were available (see
    /// [`drift_terms_used`]) or the drift contradicts the neighbors (see
    /// [`drift_contradicts`]).
    pub(crate) field: Array2<f64>,
    /// Raw `rhs . weights` (not yet `sill - error`), NaN like `field`.
    /// `None` if the variance was not requested (`return_var = false`).
    pub(crate) error: Option<Array2<f64>>,
    /// Statistics.
    pub(crate) stats: LocalKrigeStats,
}

/// Evaluate local kriging at every target point for one or many fields
/// sharing the same conditioning positions, reusing the kriging weights per
/// target point and neighbor mask.
///
/// # Arguments
/// * `cond_pos` - isometrized conditioning positions, shape `(dim, n)`
/// * `cond_val` - centered conditioning values, shape `(T, n)` (one row
///   per field, `T = 1` for a single field); non-finite values (NaN) mark a
///   missing value for that field only
/// * `target_pos` - isometrized target positions, shape `(dim, m)`
/// * `model` - covariance model
/// * `cond_err` - measurement error per conditioning point, shape `(n,)`,
///   must be finite
/// * `drift_cond` - drift terms at the conditioning points, shape `(p, n)`
///   (`p` may be 0), must be finite
/// * `drift_target` - drift terms at the target points, shape `(p, m)`.
///   A non-finite value only affects its own target point, which becomes
///   NaN in all fields kriged with drift (as in global kriging of gstools),
///   e.g. for a drift grid with gaps
/// * `unbiased` - whether to add the unbiasedness constraint
/// * `exact` - whether to use `model.cov_nugget` on the RHS, so a target
///   point that coincides with a neighbor reproduces its value exactly
/// * `local_radius` - search radius (isometrized distance, may be
///   infinite); every conditioning point within this distance enters the
///   local system
/// * `min_neighbors` - fields with fewer available neighbors are left NaN
///   (values below 1 are treated as 1)
/// * `max_neighbors` - if given, only the nearest `max_neighbors`
///   neighbors with a value in the field enter the system (per field, so a
///   field with missing values uses points further away). Must be at least
///   1 and at least `min_neighbors`. `None`: no limit
/// * `return_var` - whether to return the error (kriging variance); without
///   it, the error array is not allocated
/// * `num_threads` - number of threads, `None` for rayon's global pool
///
/// # Small neighborhoods
/// Per target and field, with `n` neighbors with data and
/// `p = unbiased + drift terms` constraints:
/// * `n < min_neighbors`: NaN. A target without any neighbor is NaN, not
///   an error.
/// * `n <= p`: **all drift terms are dropped**, the value is ordinary
///   kriging (simple kriging if `unbiased` is false). Counted in
///   [`LocalKrigeStats::n_without_drift`]. See [`drift_terms_used`].
/// * drift at the target contradicts the drift at the neighbors (e.g. the
///   same elevation at all neighbors, another one at the target): **all
///   drift terms are dropped** as well, also counted in
///   [`LocalKrigeStats::n_without_drift`]. See [`drift_contradicts`].
/// * otherwise: kriging as requested.
///
/// # Returns
/// A [`LocalKrigeResult`]; errors only for invalid input or a system that
/// even the least-squares fallback cannot solve.
#[allow(clippy::too_many_arguments)]
pub(crate) fn calc_field_krige_local(
    cond_pos: ArrayView2<'_, f64>,
    cond_val: ArrayView2<'_, f64>,
    target_pos: ArrayView2<'_, f64>,
    model: &CovModel,
    cond_err: ArrayView1<'_, f64>,
    drift_cond: ArrayView2<'_, f64>,
    drift_target: ArrayView2<'_, f64>,
    unbiased: bool,
    exact: bool,
    local_radius: f64,
    min_neighbors: usize,
    max_neighbors: Option<usize>,
    return_var: bool,
    num_threads: Option<usize>,
) -> Result<LocalKrigeResult, KrigeError> {
    check_input(
        cond_pos,
        cond_val,
        target_pos,
        cond_err,
        drift_cond,
        drift_target,
        local_radius,
        min_neighbors,
        max_neighbors,
    )?;
    let pnt_cnt = target_pos.ncols();
    let field_cnt = cond_val.nrows();

    // neighborhoods are searched among *all* conditioning points
    let neighbors = Neighbors::new(cond_pos, local_radius)?;
    let field_need = max_neighbors.map(|max| field_need(cond_val, max));
    // bundle all read-only data for the target tasks
    let ctx = Context {
        cond_pos,
        cond_val,
        target_pos,
        model,
        cond_err,
        drift_cond,
        drift_target,
        unbiased,
        exact,
        min_neighbors: min_neighbors.max(1),
        field_need: field_need.as_deref(),
        return_var,
        neighbors: &neighbors,
    };

    let mut field = Array2::from_elem((field_cnt, pnt_cnt), f64::NAN);
    // without variance an empty (0, m) array: every target still gets its
    // (empty) column in the parallel loop below, but nothing is allocated
    let error_cnt = if return_var { field_cnt } else { 0 };
    let mut error = Array2::from_elem((error_cnt, pnt_cnt), f64::NAN);

    let stats = with_threads(num_threads, || {
        field
            // yields `ArrayViewMut1` for each column
            // column = one target over all fields (rayon hands each thread a
            // contiguous range of targets, so threads rarely share cache lines)
            .axis_iter_mut(Axis(1))
            .into_par_iter()
            // zip the two output arrays so that each task gets one column of each
            .zip(error.axis_iter_mut(Axis(1)))
            .enumerate()
            // adds the target index `j` to each task
            .map(|(j, (field_col, error_col))| {
                // process the target point for all fields
                // returns stats but writes the output columns directly
                krige_target(&ctx, j, field_col, error_col)
            })
            .try_reduce(LocalKrigeStats::default, |a, b| Ok(a.merge(b)))
    })?;

    Ok(LocalKrigeResult {
        field,
        error: return_var.then_some(error),
        stats,
    })
}

/// Read-only data shared by all target tasks.
struct Context<'a> {
    cond_pos: ArrayView2<'a, f64>,
    cond_val: ArrayView2<'a, f64>,
    target_pos: ArrayView2<'a, f64>,
    model: &'a CovModel,
    cond_err: ArrayView1<'a, f64>,
    drift_cond: ArrayView2<'a, f64>,
    drift_target: ArrayView2<'a, f64>,
    unbiased: bool,
    exact: bool,
    min_neighbors: usize,
    /// see [`field_need`], `None` without `max_neighbors`
    field_need: Option<&'a [usize]>,
    return_var: bool,
    neighbors: &'a Neighbors,
}

/// Cached solution for one availability mask of one target.
struct CacheEntry {
    /// conditioning point indices of the neighbors with data, same order
    /// as `weights`
    neighbors: Vec<usize>,
    /// kriging weights of these neighbors (Lagrange multipliers dropped)
    weights: Vec<f64>,
    /// `rhs . weights` of the full system (incl. Lagrange multipliers)
    error: f64,
    /// whether the drift terms were dropped (counted per field)
    without_drift: bool,
}

impl CacheEntry {
    /// `weights . values` for one field.
    fn apply(&self, values: ArrayView1<'_, f64>) -> f64 {
        self.neighbors
            .iter()
            .zip(&self.weights)
            .map(|(&g, &w)| w * values[g])
            .sum()
    }
}

/// Process one target point for all fields, writing its output columns.
fn krige_target(
    ctx: &Context<'_>,
    j: usize,
    mut field_col: ArrayViewMut1<'_, f64>,
    mut error_col: ArrayViewMut1<'_, f64>,
) -> Result<LocalKrigeStats, KrigeError> {
    let mut stats = LocalKrigeStats::default();
    let field_cnt = field_col.len();

    // --- once per target: neighbors (sorted by distance) -----------------
    let (nbrs, dists) = find_neighbors(
        ctx.neighbors,
        ctx.cond_val,
        ctx.field_need,
        ctx.target_pos.column(j),
    );
    if nbrs.is_empty() {
        // no neighbors: the whole column stays NaN
        stats.n_skipped = field_cnt;
        return Ok(stats);
    }
    let k = nbrs.len();

    // full neighborhood system, built once per target when the first system
    // is solved
    let mut full: Option<FullSystem> = None;

    // unknown drift at the target: fields kriged with drift stay NaN
    let drift_no = ctx.drift_cond.nrows();
    let drift_known = ctx.drift_target.column(j).iter().all(|v| v.is_finite());

    // --- per field: key, cache lookup, apply -----------------------------
    let words = k.div_ceil(64);
    let mut key = vec![0u64; words];
    let mut last_key = vec![0u64; words];
    let mut last_idx: Option<usize> = None;
    // entries live in a Vec, the map and `last_idx` only hold indices
    let mut entries: Vec<CacheEntry> = Vec::new();
    // map from neighbor mask to index in `entries` (per target)
    let mut index: HashMap<Vec<u64>, usize> = HashMap::new();

    // Loop over all fields, compute the availability key and either reuse weights or solve a new system.
    for t in 0..field_cnt {
        let values = ctx.cond_val.row(t);
        let need = ctx.field_need.map_or(usize::MAX, |need| need[t]);
        let count = availability_key(values, &nbrs, need, &mut key);
        if count < ctx.min_neighbors {
            stats.n_skipped += 1;
            continue;
        }
        let drift_used = drift_terms_used(count, ctx.unbiased, drift_no);
        if drift_used > 0 && !drift_known {
            stats.n_skipped += 1;
            continue;
        }
        // cache lookup: first the previous field's mask (cheap, the common
        // case of consecutive fields without changes), then the hash map of
        // all masks seen for this target, else solve and store
        let idx = match last_idx {
            Some(idx) if key == last_key => {
                stats.n_hits_last += 1;
                idx
            }
            _ => match index.get(&key) {
                Some(&idx) => {
                    stats.n_hits_hash += 1;
                    idx
                }
                None => {
                    let entry = full
                        .get_or_insert_with(|| FullSystem::new(ctx, &nbrs, &dists))
                        .solve_subsystem(ctx, j, &nbrs, &key)
                        .ok_or(KrigeError::SingularSystem {
                            target_index: j,
                            field_index: t,
                        })?;
                    stats.n_solves += 1;
                    entries.push(entry);
                    let idx = entries.len() - 1;
                    index.insert(key.clone(), idx);
                    idx
                }
            },
        };
        last_key.copy_from_slice(&key);
        last_idx = Some(idx);

        let entry = &entries[idx];
        // too few neighbors or a contradicting drift: solved without drift
        // (see `solve_subsystem`, counted here)
        if entry.without_drift {
            stats.n_without_drift += 1;
        }
        field_col[t] = entry.apply(values);
        if ctx.return_var {
            error_col[t] = entry.error;
        }
    }
    stats.max_masks_per_target = index.len();
    Ok(stats)
}

/// Number of neighbors each field needs with `max_neighbors = max`: `max`, or
/// all its values if it has fewer.
fn field_need(cond_val: ArrayView2<'_, f64>, max: usize) -> Vec<usize> {
    cond_val
        .rows()
        .into_iter()
        // stops counting at `max`
        .map(|values| values.iter().filter(|v| v.is_finite()).take(max).count())
        .collect()
}

/// Neighbors of `target` within the radius, sorted by distance:
/// `(indices, distances)`.
///
/// With `field_need` (see [`field_need`]), only the neighbors that at least
/// one field uses: each field uses the nearest `field_need[t]` neighbors with
/// a value. So there are never more than the sum of `field_need`, no matter
/// how far away the values of a field with many missing values are. This
/// matters because the covariance matrix is built for all returned neighbors.
///
/// The search starts with the largest need, which is enough without missing
/// values. Otherwise it is repeated with twice as many points until every
/// field has what it needs or there are no more points within the radius.
fn find_neighbors(
    neighbors: &Neighbors,
    cond_val: ArrayView2<'_, f64>,
    field_need: Option<&[usize]>,
    target: ArrayView1<'_, f64>,
) -> (Vec<usize>, Vec<f64>) {
    let Some(field_need) = field_need else {
        return neighbors.within(target);
    };
    let cond_cnt = cond_val.ncols();
    // never more than `cond_cnt`: no field has more values than that
    let mut n = field_need.iter().copied().max().unwrap_or(0);
    // field to check first: the one that needed more points before
    let mut first = 0;
    while let Some(query) = NonZeroUsize::new(n) {
        let (mut nbrs, mut dists) = neighbors.nearest(target, query);
        // the radius or the conditioning points hold no more
        let all_found = nbrs.len() < n || n == cond_cnt;
        match used_neighbors(cond_val, field_need, &nbrs, all_found, first) {
            Ok(used) => {
                let mut keep = used.iter();
                nbrs.retain(|_| *keep.next().unwrap());
                let mut keep = used.iter();
                dists.retain(|_| *keep.next().unwrap());
                return (nbrs, dists);
            }
            Err(t) => {
                first = t;
                n = cond_cnt.min(2 * n);
            }
        }
    }
    // no field has any value
    (Vec::new(), Vec::new())
}

/// For each of `nbrs` (sorted by distance), whether at least one field uses
/// it, i.e. it is among the first `field_need[t]` neighbors with a value in a
/// field `t`.
///
/// `Err(t)` if field `t` has fewer than it needs among `nbrs`, unless there
/// are no more to find (`all_found`). The check starts with field `first`, so
/// a repeated search doesn't go through all other fields before it fails for
/// the same field again.
fn used_neighbors(
    cond_val: ArrayView2<'_, f64>,
    field_need: &[usize],
    nbrs: &[usize],
    all_found: bool,
    first: usize,
) -> Result<Vec<bool>, usize> {
    let mut used = vec![false; nbrs.len()];
    for t in (first..field_need.len()).chain(0..first) {
        let values = cond_val.row(t);
        let need = field_need[t];
        let found = nbrs
            .iter()
            .zip(&mut used)
            .filter(|(&g, _)| values[g].is_finite())
            .take(need)
            .fold(0, |found, (_, used)| {
                *used = true;
                found + 1
            });
        if found < need && !all_found {
            return Err(t);
        }
    }
    Ok(used)
}

/// Set bit `i` of `key` if neighbor `i` has a finite value in this field,
/// for the first `max` such neighbors (the nearest, `nbrs` is sorted by
/// distance).
///
/// `key` has `ceil(k / 64)` words; bit `i % 64` of word `i / 64` belongs to
/// local neighbor `i` (the bit order only has to be consistent, keys are
/// never compared across targets). Returns the number of set bits.
fn availability_key(
    values: ArrayView1<'_, f64>,
    nbrs: &[usize],
    max: usize,
    key: &mut [u64],
) -> usize {
    key.fill(0);
    let mut count = 0;
    for (i, &g) in nbrs.iter().enumerate() {
        if count == max {
            break;
        }
        if values[g].is_finite() {
            key[i / 64] |= 1u64 << (i % 64);
            count += 1;
        }
    }
    count
}

/// Local indices (into the neighbor list) of the set bits of `key`.
fn selected(key: &[u64], k: usize) -> Vec<usize> {
    (0..k)
        .filter(|&i| (key[i / 64] >> (i % 64)) & 1 == 1)
        .collect()
}

/// Covariances of the full neighborhood of one target, evaluated once.
struct FullSystem {
    /// `(k, k)` covariance between all neighbors, `cond_err` on the diagonal
    cov: Array2<f64>,
    /// `(k,)` covariance between each neighbor and the target
    rhs: Vec<f64>,
}

impl FullSystem {
    fn new(ctx: &Context<'_>, nbrs: &[usize], dists: &[f64]) -> Self {
        let k = nbrs.len();
        let mut cov = Array2::<f64>::zeros((k, k));
        for a in 0..k {
            let pa = ctx.cond_pos.column(nbrs[a]);
            for b in a..k {
                let c = ctx
                    .model
                    .covariance(euclidean_dist(pa, ctx.cond_pos.column(nbrs[b])));
                cov[[a, b]] = c;
                cov[[b, a]] = c;
            }
            cov[[a, a]] += ctx.cond_err[nbrs[a]];
        }
        let rhs = dists
            .iter()
            .map(|&d| {
                if ctx.exact {
                    ctx.model.cov_nugget(d)
                } else {
                    ctx.model.covariance(d)
                }
            })
            .collect();
        Self { cov, rhs }
    }

    /// Solve the system of the neighbors marked in `key` by selecting
    /// rows/columns of the full matrices (no covariance evaluations).
    /// Layout as in the module docs: neighbors, then the unbiasedness
    /// row/column, then the drift rows/columns.
    ///
    /// **Too few neighbors for the drift** (`kt <= unbiased + drift terms`)
    /// or **a drift that contradicts the neighbors**: all drift
    /// rows/columns are left out, see [`drift_terms_used`] and
    /// [`drift_contradicts`].
    fn solve_subsystem(
        &self,
        ctx: &Context<'_>,
        j: usize,
        nbrs: &[usize],
        key: &[u64],
    ) -> Option<CacheEntry> {
        let sel = selected(key, nbrs.len());
        let kt = sel.len();
        let unb = ctx.unbiased as usize;
        let all_drift = ctx.drift_cond.nrows();
        // constraint column q of neighbor a: 1 (unbiasedness) or drift value
        let con = |a: usize, q: usize| {
            if q < unb {
                1.0
            } else {
                ctx.drift_cond[[q - unb, nbrs[sel[a]]]]
            }
        };
        // !!! too few neighbors for the drift -> drop ALL drift terms !!!
        let mut drift_no = drift_terms_used(kt, ctx.unbiased, all_drift);
        // right-hand side [r; f] for `drift_no` drift terms
        let build_rhs = |drift_no: usize| {
            let mut rhs = vec![0.0; kt + unb + drift_no];
            for (a, &ia) in sel.iter().enumerate() {
                rhs[a] = self.rhs[ia];
            }
            if ctx.unbiased {
                rhs[kt] = 1.0;
            }
            for d in 0..drift_no {
                rhs[kt + unb + d] = ctx.drift_target[[d, j]];
            }
            rhs
        };
        let mut rhs = build_rhs(drift_no);
        let cov = |a: usize, b: usize| self.cov[[sel[a], sel[b]]];

        // solve on the selected rows/columns (see `crate::krige::solve`).
        // The fast path (Cholesky + Schur complement) only fails for
        // neighbors at the same position or (nearly) dependent constraints,
        // so only then the drift can contradict the neighbors:
        // !!! drift that contradicts the neighbors -> drop ALL drift terms !!!
        let mut x = Vec::with_capacity(rhs.len());
        if !solve_fast(kt, unb + drift_no, cov, con, &rhs, &mut x) {
            if drift_no > 0 && drift_contradicts(kt, unb + drift_no, con, &rhs[kt..]) {
                drift_no = 0;
                rhs = build_rhs(0);
                solve_saddle_point(kt, unb, cov, con, &rhs, &mut x).ok()?;
            } else {
                solve_fallback(kt, unb + drift_no, cov, con, &rhs, &mut x).ok()?;
            }
        }
        Some(CacheEntry {
            neighbors: sel.iter().map(|&i| nbrs[i]).collect(),
            weights: x[..kt].to_vec(),
            error: rhs.iter().zip(&x).map(|(r, w)| r * w).sum(),
            without_drift: drift_no < all_drift,
        })
    }
}

/// Run `op` in a pool with `num_threads` threads, or in rayon's global
/// pool if `None` (avoids building a new pool per call).
///
/// `op` and its result `R` are moved to/from a pool thread, so both must be
/// `Send` (checked at compile time).
fn with_threads<R, F>(num_threads: Option<usize>, op: F) -> R
where
    R: Send,
    F: FnOnce() -> R + Send,
{
    match num_threads {
        Some(n) => rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .expect("failed to build rayon thread pool")
            .install(op),
        None => op(),
    }
}

#[allow(clippy::too_many_arguments)]
fn check_input(
    cond_pos: ArrayView2<'_, f64>,
    cond_val: ArrayView2<'_, f64>,
    target_pos: ArrayView2<'_, f64>,
    cond_err: ArrayView1<'_, f64>,
    drift_cond: ArrayView2<'_, f64>,
    drift_target: ArrayView2<'_, f64>,
    local_radius: f64,
    min_neighbors: usize,
    max_neighbors: Option<usize>,
) -> Result<(), KrigeError> {
    let err = |msg: String| Err(KrigeError::InvalidInput(msg));
    let (dim, n, m) = (cond_pos.nrows(), cond_pos.ncols(), target_pos.ncols());
    if target_pos.nrows() != dim {
        return err(format!(
            "target_pos has {} dimensions, cond_pos has {dim}",
            target_pos.nrows()
        ));
    }
    if cond_val.ncols() != n {
        return err(format!(
            "cond_val has {} columns, expected one per conditioning point ({n})",
            cond_val.ncols()
        ));
    }
    if cond_err.len() != n {
        return err(format!(
            "cond_err has length {}, expected {n}",
            cond_err.len()
        ));
    }
    if drift_cond.ncols() != n {
        return err(format!(
            "drift_cond has {} columns, expected {n}",
            drift_cond.ncols()
        ));
    }
    if drift_target.ncols() != m || drift_target.nrows() != drift_cond.nrows() {
        return err(format!(
            "drift_target has shape {:?}, expected ({}, {m})",
            drift_target.dim(),
            drift_cond.nrows()
        ));
    }
    // infinite: all conditioning points (e.g. with max_neighbors)
    if local_radius.is_nan() || local_radius < 0.0 {
        return err(format!("local_radius must be >= 0, got {local_radius}"));
    }
    // min_neighbors below 1 counts as 1, so max_neighbors has to be >= 1
    let min_neighbors = min_neighbors.max(1);
    if let Some(max) = max_neighbors.filter(|&max| max < min_neighbors) {
        return err(format!(
            "max_neighbors must be at least 1 and at least min_neighbors \
             ({min_neighbors}), got {max}"
        ));
    }
    if !cond_pos
        .iter()
        .chain(target_pos.iter())
        .all(|v| v.is_finite())
    {
        return err("cond_pos and target_pos must be finite".into());
    }
    // a non-finite value here would enter the LHS of every target point
    // that has this conditioning point as a neighbor
    if !cond_err.iter().all(|v| v.is_finite()) {
        return err("cond_err must be finite".into());
    }
    if !drift_cond.iter().all(|v| v.is_finite()) {
        return err("drift_cond must be finite".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::krige::solve::{solve_dense, solve_kriging};
    use crate::krige::test_util::{self, build_lhs, build_rhs, gaussian, Lcg};
    use ndarray::{array, concatenate, s, Array1};

    const FULL_RADIUS: f64 = 1e6;
    const RADIUS: f64 = 4.0;

    fn exponential() -> CovModel {
        test_util::exponential(1.5, 3.0, 0.1)
    }

    fn assert_close(a: f64, b: f64) {
        assert!((a - b).abs() <= 1e-10 * (1.0 + b.abs()), "{a} != {b}");
    }

    /// The error of a result computed with `return_var = true`.
    fn error_of(res: &LocalKrigeResult) -> &Array2<f64> {
        res.error.as_ref().expect("variance was requested")
    }

    fn same(a: &Array2<f64>, b: &Array2<f64>) -> bool {
        a.iter()
            .zip(b.iter())
            .all(|(x, y)| x == y || (x.is_nan() && y.is_nan()))
    }

    struct Data {
        cond_pos: Array2<f64>,
        cond_val: Array2<f64>,
        target_pos: Array2<f64>,
        cond_err: Array1<f64>,
        drift_cond: Array2<f64>,
        drift_target: Array2<f64>,
    }

    /// `n` conditioning points and `m` target points in [0, 10]^2, `t`
    /// fields with a share
    /// `missing` of NaN, a linear external drift.
    fn make_data(n: usize, m: usize, t: usize, missing: f64, seed: u64) -> Data {
        let mut rng = Lcg(seed);
        let cond_pos = Array2::from_shape_fn((2, n), |_| rng.uniform(0.0, 10.0));
        let target_pos = Array2::from_shape_fn((2, m), |_| rng.uniform(0.0, 10.0));
        let cond_val = Array2::from_shape_fn((t, n), |_| {
            let v = rng.uniform(-1.0, 1.0);
            if rng.uniform(0.0, 1.0) < missing {
                f64::NAN
            } else {
                v
            }
        });
        let drift = |p: &Array2<f64>| {
            Array2::from_shape_fn((1, p.ncols()), |(_, i)| p[[0, i]] + 0.5 * p[[1, i]])
        };
        Data {
            drift_cond: drift(&cond_pos),
            drift_target: drift(&target_pos),
            cond_err: Array1::from_elem(n, 0.1),
            cond_pos,
            cond_val,
            target_pos,
        }
    }

    impl Data {
        fn without_drift(mut self) -> Self {
            self.drift_cond = Array2::zeros((0, self.cond_pos.ncols()));
            self.drift_target = Array2::zeros((0, self.target_pos.ncols()));
            self
        }

        fn run(
            &self,
            unbiased: bool,
            radius: f64,
            min_neighbors: usize,
            num_threads: Option<usize>,
        ) -> LocalKrigeResult {
            self.try_run(unbiased, radius, min_neighbors, num_threads)
                .unwrap()
        }

        fn try_run(
            &self,
            unbiased: bool,
            radius: f64,
            min_neighbors: usize,
            num_threads: Option<usize>,
        ) -> Result<LocalKrigeResult, KrigeError> {
            self.try_run_max(unbiased, radius, min_neighbors, None, num_threads)
        }

        fn try_run_max(
            &self,
            unbiased: bool,
            radius: f64,
            min_neighbors: usize,
            max_neighbors: Option<usize>,
            num_threads: Option<usize>,
        ) -> Result<LocalKrigeResult, KrigeError> {
            calc_field_krige_local(
                self.cond_pos.view(),
                self.cond_val.view(),
                self.target_pos.view(),
                &exponential(),
                self.cond_err.view(),
                self.drift_cond.view(),
                self.drift_target.view(),
                unbiased,
                false,
                radius,
                min_neighbors,
                max_neighbors,
                true,
                num_threads,
            )
        }

        /// Conditioning points with a value in field `t` within `radius` of
        /// target point `j`
        /// (brute force).
        fn available(&self, j: usize, t: usize, radius: f64) -> Vec<usize> {
            self.nearest_available(j, t, radius, usize::MAX)
        }

        /// The nearest `max` of [`Self::available`], sorted by distance
        /// (brute force).
        fn nearest_available(&self, j: usize, t: usize, radius: f64, max: usize) -> Vec<usize> {
            let mut found: Vec<(f64, usize)> = (0..self.cond_pos.ncols())
                .filter(|&i| self.cond_val[[t, i]].is_finite())
                .map(|i| {
                    let d = euclidean_dist(self.cond_pos.column(i), self.target_pos.column(j));
                    (d, i)
                })
                .filter(|&(d, _)| d <= radius)
                .collect();
            found.sort_by(|a, b| a.partial_cmp(b).unwrap());
            found.truncate(max);
            found.into_iter().map(|(_, i)| i).collect()
        }

        /// Independent reference for target `j` and field `t`: the system
        /// assembled the straightforward way with `build_lhs` /
        /// `build_rhs` and solved with `solve_kriging` (no cache, no
        /// sub-matrix selection). `None` without neighbors.
        fn reference(&self, j: usize, t: usize, unbiased: bool, radius: f64) -> Option<(f64, f64)> {
            self.reference_max(j, t, unbiased, radius, usize::MAX)
        }

        /// [`Self::reference`] with only the nearest `max` neighbors.
        fn reference_max(
            &self,
            j: usize,
            t: usize,
            unbiased: bool,
            radius: f64,
            max: usize,
        ) -> Option<(f64, f64)> {
            let avail = self.nearest_available(j, t, radius, max);
            if avail.is_empty() {
                return None;
            }
            let k = avail.len();
            let model = exponential();
            let drift_no = drift_terms_used(k, unbiased, self.drift_cond.nrows());
            let lhs = build_lhs(
                self.cond_pos.select(Axis(1), &avail).view(),
                &model,
                self.cond_err.select(Axis(0), &avail).view(),
                unbiased,
                self.drift_cond
                    .slice(s![..drift_no, ..])
                    .select(Axis(1), &avail)
                    .view(),
            );
            let dists: Vec<f64> = avail
                .iter()
                .map(|&i| euclidean_dist(self.cond_pos.column(i), self.target_pos.column(j)))
                .collect();
            let rhs = build_rhs(
                &dists,
                &model,
                false,
                unbiased,
                self.drift_target.slice(s![..drift_no, j]),
            );
            let w = solve_kriging(lhs.view(), rhs.view(), k).unwrap();
            let field = (0..k).map(|a| w[a] * self.cond_val[[t, avail[a]]]).sum();
            Some((field, rhs.dot(&w)))
        }
    }

    #[test]
    fn drift_is_dropped_only_with_too_few_neighbors() {
        // external drift kriging: unbiased + 1 drift term, p = 2
        assert_eq!(drift_terms_used(1, true, 1), 0);
        assert_eq!(drift_terms_used(2, true, 1), 0);
        assert_eq!(drift_terms_used(3, true, 1), 1);
        // universal kriging, linear drift in 2D: p = 3
        assert_eq!(drift_terms_used(3, true, 2), 0);
        assert_eq!(drift_terms_used(4, true, 2), 2);
        // drift without unbiasedness: p = 1
        assert_eq!(drift_terms_used(1, false, 1), 0);
        assert_eq!(drift_terms_used(2, false, 1), 1);
        // no drift: nothing to drop
        assert_eq!(drift_terms_used(1, true, 0), 0);
        assert_eq!(drift_terms_used(1, false, 0), 0);
    }

    #[test]
    fn matches_reference_per_field() {
        // simple, ordinary and external drift kriging, 20 % missing values
        for (unbiased, drift) in [(false, false), (true, false), (true, true)] {
            let data = make_data(40, 25, 30, 0.2, 1);
            let data = if drift { data } else { data.without_drift() };
            let res = data.run(unbiased, RADIUS, 1, None);
            for t in 0..data.cond_val.nrows() {
                for j in 0..data.target_pos.ncols() {
                    match data.reference(j, t, unbiased, RADIUS) {
                        Some((field, error)) => {
                            assert_close(res.field[[t, j]], field);
                            assert_close(error_of(&res)[[t, j]], error);
                        }
                        None => assert!(res.field[[t, j]].is_nan()),
                    }
                }
            }
        }
    }

    #[test]
    fn single_field_equals_its_row_of_a_multi_field_call() {
        // a single field is just T = 1: identical to the bit
        let data = make_data(40, 25, 6, 0.2, 10);
        let all = data.run(true, RADIUS, 1, None);
        for t in 0..6 {
            let one = calc_field_krige_local(
                data.cond_pos.view(),
                data.cond_val.slice(s![t..t + 1, ..]),
                data.target_pos.view(),
                &exponential(),
                data.cond_err.view(),
                data.drift_cond.view(),
                data.drift_target.view(),
                true,
                false,
                RADIUS,
                1,
                None,
                true,
                None,
            )
            .unwrap();
            let row = |a: &Array2<f64>| a.slice(s![t..t + 1, ..]).to_owned();
            assert!(same(&one.field, &row(&all.field)));
            assert!(same(error_of(&one), &row(error_of(&all))));
        }
    }

    #[test]
    fn too_few_neighbors_for_the_drift_drops_all_drift_terms() {
        // small radius: many target points with only 1 or 2 neighbors
        const SMALL: f64 = 1.5;
        let data = make_data(40, 60, 30, 0.2, 5);
        let no_drift = make_data(40, 60, 30, 0.2, 5).without_drift();
        // p = unbiased + 1 drift term
        for unbiased in [true, false] {
            let p = unbiased as usize + 1;
            let res = data.run(unbiased, SMALL, 1, None);
            let reference = no_drift.run(unbiased, SMALL, 1, None);
            let mut dropped = 0;
            for ((t, j), &f) in res.field.indexed_iter() {
                let n = data.available(j, t, SMALL).len();
                if n >= 1 && n <= p {
                    // without drift: identical to ordinary / simple kriging
                    assert_close(f, reference.field[[t, j]]);
                    assert_close(error_of(&res)[[t, j]], error_of(&reference)[[t, j]]);
                    dropped += 1;
                }
            }
            assert!(dropped > 0, "test data has no small neighborhoods");
            assert_eq!(res.stats.n_without_drift, dropped);
            assert_eq!(reference.stats.n_without_drift, 0);
        }
    }

    #[test]
    fn one_neighbor_with_drift_gives_its_value() {
        // external drift kriging with a single neighbor: the result is its
        // value (ordinary kriging, weight 1), not an error
        let data = Data {
            cond_pos: Array2::from_shape_vec((2, 1), vec![1.0, 1.0]).unwrap(),
            cond_val: Array2::from_shape_vec((2, 1), vec![3.5, -2.0]).unwrap(),
            target_pos: Array2::from_shape_vec((2, 1), vec![1.5, 1.0]).unwrap(),
            cond_err: Array1::from_elem(1, 0.0),
            drift_cond: Array2::from_shape_vec((1, 1), vec![200.0]).unwrap(),
            drift_target: Array2::from_shape_vec((1, 1), vec![450.0]).unwrap(),
        };
        let res = data.run(true, FULL_RADIUS, 1, None);
        assert_close(res.field[[0, 0]], 3.5);
        assert_close(res.field[[1, 0]], -2.0);
        assert_eq!(res.stats.n_without_drift, 2);
    }

    #[test]
    fn one_solve_per_target_without_missing_data() {
        let data = make_data(40, 25, 30, 0.0, 3);
        let stats = data.run(true, FULL_RADIUS, 1, None).stats;
        assert_eq!(stats.n_solves, 25);
        assert_eq!(stats.n_hits_last, 29 * 25);
    }

    #[test]
    fn cache_reuses_recurring_masks() {
        // outages alternate A, B, A, B, ...: the previous field's mask never
        // matches, but the hash map finds the mask of two fields before
        let mut data = make_data(40, 25, 30, 0.0, 4);
        for t in 0..30 {
            data.cond_val[[t, t % 2]] = f64::NAN;
        }
        let stats = data.run(true, FULL_RADIUS, 1, None).stats;
        assert_eq!(stats.n_solves, 2 * 25);
        assert_eq!(stats.n_hits_hash, 28 * 25);
        assert_eq!(stats.n_hits_last, 0);
        assert_eq!(stats.max_masks_per_target, 2);
    }

    #[test]
    fn keys_distinguish_neighbors_beyond_the_first_64_bits() {
        // 100 conditioning points on a line, target point at the start:
        // local neighbor index == conditioning point index, so point 70
        // lives in the second key word
        let n = 100;
        let mut data = make_data(n, 1, 3, 0.0, 5);
        for i in 0..n {
            data.cond_pos[[0, i]] = 1.0 + i as f64;
            data.cond_pos[[1, i]] = 0.0;
        }
        data.target_pos = array![[0.0], [0.0]];
        data.cond_val[[1, 70]] = f64::NAN; // fields 0 and 2 equal, 1 differs
        let data = data.without_drift();
        let res = data.run(true, FULL_RADIUS, 1, None);
        assert_eq!(res.stats.n_solves, 2);
        assert_eq!(res.stats.n_hits_hash, 1);
        let (field, _) = data.reference(0, 1, true, FULL_RADIUS).unwrap();
        assert_close(res.field[[1, 0]], field);
    }

    #[test]
    fn too_few_neighbors_give_nan() {
        let mut data = make_data(40, 25, 5, 0.0, 6);
        data.cond_val.slice_mut(s![0, 2..]).fill(f64::NAN); // only 2 points with a value in field 0
        let res = data.run(true, FULL_RADIUS, 3, None);
        assert!(res.field.row(0).iter().all(|v| v.is_nan()));
        assert!(error_of(&res).row(0).iter().all(|v| v.is_nan()));
        assert!(res.field.slice(s![1.., ..]).iter().all(|v| v.is_finite()));
        assert_eq!(res.stats.n_skipped, 25);
    }

    #[test]
    fn target_without_neighbors_is_nan_not_an_error() {
        let mut data = make_data(10, 1, 4, 0.0, 7);
        data.target_pos = array![[1000.0], [1000.0]];
        let res = data.run(true, 1.0, 1, None);
        assert!(res.field.iter().all(|v| v.is_nan()));
        assert!(error_of(&res).iter().all(|v| v.is_nan()));
        assert_eq!(res.stats.n_skipped, 4);
    }

    #[test]
    fn variance_is_optional() {
        // without the variance: no error array, everything else identical
        let data = make_data(40, 25, 30, 0.2, 11);
        let with_var = data.run(true, RADIUS, 2, None);
        let without_var = calc_field_krige_local(
            data.cond_pos.view(),
            data.cond_val.view(),
            data.target_pos.view(),
            &exponential(),
            data.cond_err.view(),
            data.drift_cond.view(),
            data.drift_target.view(),
            true,
            false,
            RADIUS,
            2,
            None,
            false,
            None,
        )
        .unwrap();
        assert!(without_var.error.is_none());
        assert_eq!(error_of(&with_var).shape(), with_var.field.shape());
        assert!(same(&without_var.field, &with_var.field));
        assert_eq!(without_var.stats, with_var.stats);
    }

    #[test]
    fn max_neighbors_matches_reference_per_field() {
        // 30 % missing values: fields with missing values among the nearest
        // points use points further away
        for (unbiased, drift) in [(false, false), (true, false), (true, true)] {
            let data = make_data(60, 25, 20, 0.3, 11);
            let data = if drift { data } else { data.without_drift() };
            for radius in [RADIUS, f64::INFINITY] {
                for max in [1, 3, 8, 25] {
                    let res = data
                        .try_run_max(unbiased, radius, 1, Some(max), None)
                        .unwrap();
                    for t in 0..data.cond_val.nrows() {
                        for j in 0..data.target_pos.ncols() {
                            match data.reference_max(j, t, unbiased, radius, max) {
                                Some((field, error)) => {
                                    assert_close(res.field[[t, j]], field);
                                    assert_close(error_of(&res)[[t, j]], error);
                                }
                                None => assert!(res.field[[t, j]].is_nan()),
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn max_neighbors_above_the_count_changes_nothing() {
        let data = make_data(60, 25, 20, 0.3, 12);
        let reference = data.run(true, RADIUS, 1, None);
        for max in [60, 1000] {
            let res = data.try_run_max(true, RADIUS, 1, Some(max), None).unwrap();
            assert!(same(&res.field, &reference.field), "max {max}");
            assert!(same(error_of(&res), error_of(&reference)), "max {max}");
            assert_eq!(res.stats, reference.stats);
        }
    }

    #[test]
    fn max_neighbors_reduces_the_neighborhood() {
        // all points within the radius, but only the nearest 5 are used;
        // max_neighbors below 1 or below min_neighbors is an error
        let data = make_data(60, 25, 1, 0.0, 13);
        let all = data.run(true, f64::INFINITY, 1, None);
        let five = data
            .try_run_max(true, f64::INFINITY, 1, Some(5), None)
            .unwrap();
        assert!(!same(&all.field, &five.field));
        let too_few = data.try_run_max(true, f64::INFINITY, 6, Some(5), None);
        assert!(matches!(too_few, Err(KrigeError::InvalidInput(_))));
        let zero = data.try_run_max(true, f64::INFINITY, 1, Some(0), None);
        assert!(matches!(zero, Err(KrigeError::InvalidInput(_))));
    }

    #[test]
    fn max_neighbors_with_sparse_fields() {
        // fields with fewer values than `max_neighbors`: all NaN, few
        // scattered values and a single one, next to a complete field
        let mut data = make_data(200, 20, 5, 0.0, 14);
        for (t, step) in [(1, usize::MAX), (2, 30), (3, 200), (4, 2)] {
            for i in 0..200 {
                if step == usize::MAX || i % step != 0 {
                    data.cond_val[[t, i]] = f64::NAN;
                }
            }
        }
        const MAX: usize = 12;
        for radius in [RADIUS, f64::INFINITY] {
            let res = data.try_run_max(true, radius, 1, Some(MAX), None).unwrap();
            for ((t, j), &f) in res.field.indexed_iter() {
                match data.reference_max(j, t, true, radius, MAX) {
                    Some((field, error)) => {
                        assert_close(f, field);
                        assert_close(error_of(&res)[[t, j]], error);
                    }
                    None => assert!(f.is_nan()),
                }
            }
            assert!(res.field.row(1).iter().all(|f| f.is_nan()));
        }
    }

    #[test]
    fn find_neighbors_returns_only_used_neighbors() {
        // one complete field, one with 4 of 300 values: without limiting
        // the list to the used neighbors, it would reach up to the farthest
        // of the 4 values
        let mut data = make_data(300, 20, 3, 0.0, 15);
        for i in 0..300 {
            data.cond_val[[1, i]] = f64::NAN;
            if i % 75 != 0 {
                data.cond_val[[2, i]] = f64::NAN;
            }
        }
        for radius in [RADIUS, f64::INFINITY] {
            let neighbors = Neighbors::new(data.cond_pos.view(), radius).unwrap();
            // more than there are points: the same as all points
            for max in [1, 10, 300, usize::MAX] {
                let need = field_need(data.cond_val.view(), max);
                assert_eq!(need, [max.min(300), 0, max.min(4)]);
                for j in 0..data.target_pos.ncols() {
                    let (nbrs, dists) = find_neighbors(
                        &neighbors,
                        data.cond_val.view(),
                        Some(&need),
                        data.target_pos.column(j),
                    );
                    // the union of what the fields use, sorted by distance
                    let mut expected: Vec<usize> = (0..3)
                        .flat_map(|t| data.nearest_available(j, t, radius, max))
                        .collect();
                    expected.sort_unstable();
                    expected.dedup();
                    let mut found = nbrs.clone();
                    found.sort_unstable();
                    assert_eq!(found, expected, "radius {radius}, max {max}");
                    assert!(dists.windows(2).all(|w| w[0] <= w[1]));
                    for (&g, &d) in nbrs.iter().zip(&dists) {
                        let target = data.target_pos.column(j);
                        assert_close(d, euclidean_dist(data.cond_pos.column(g), target));
                    }
                }
            }
        }
    }

    #[test]
    fn max_neighbors_without_any_value_is_nan() {
        let mut data = make_data(30, 5, 2, 0.0, 16);
        data.cond_val.fill(f64::NAN);
        let res = data
            .try_run_max(true, f64::INFINITY, 1, Some(5), None)
            .unwrap();
        assert!(res.field.iter().all(|f| f.is_nan()));
        assert_eq!(res.stats.n_skipped, 10);
        assert_eq!(res.stats.n_solves, 0);
    }

    #[test]
    fn infinite_radius_uses_all_points() {
        let data = make_data(40, 25, 10, 0.2, 14);
        let full = data.run(true, FULL_RADIUS, 1, None);
        let infinite = data.run(true, f64::INFINITY, 1, None);
        assert!(same(&full.field, &infinite.field));
        assert_eq!(full.stats, infinite.stats);
        let nan = data.try_run(true, f64::NAN, 1, None);
        assert!(matches!(nan, Err(KrigeError::InvalidInput(_))));
    }

    #[test]
    fn thread_count_does_not_change_result() {
        let data = make_data(40, 25, 30, 0.2, 8);
        let one = data.run(true, RADIUS, 1, Some(1));
        let three = data.run(true, RADIUS, 1, Some(3));
        assert!(same(&one.field, &three.field));
        assert_eq!(one.stats, three.stats);
    }

    #[test]
    fn invalid_input_is_an_error_not_a_panic() {
        let data = make_data(10, 3, 4, 0.0, 9);
        let wrong_cols = data.cond_val.slice(s![.., ..5]);
        let res = calc_field_krige_local(
            data.cond_pos.view(),
            wrong_cols,
            data.target_pos.view(),
            &exponential(),
            data.cond_err.view(),
            data.drift_cond.view(),
            data.drift_target.view(),
            true,
            false,
            RADIUS,
            1,
            None,
            true,
            None,
        );
        assert!(matches!(res, Err(KrigeError::InvalidInput(_))));
    }

    #[test]
    fn non_finite_cond_err_or_drift_cond_is_an_error() {
        for bad in [f64::NAN, f64::INFINITY] {
            let mut data = make_data(10, 3, 2, 0.0, 9);
            data.cond_err[4] = bad;
            let res = data.try_run(true, RADIUS, 1, None);
            assert!(
                matches!(&res, Err(KrigeError::InvalidInput(msg)) if msg.contains("cond_err")),
                "{bad}: {res:?}"
            );
            let mut data = make_data(10, 3, 2, 0.0, 9);
            data.drift_cond[[0, 4]] = bad;
            let res = data.try_run(true, RADIUS, 1, None);
            assert!(
                matches!(&res, Err(KrigeError::InvalidInput(msg)) if msg.contains("drift_cond")),
                "{bad}: {res:?}"
            );
        }
    }

    #[test]
    fn non_finite_drift_target_gives_nan_at_that_target_only() {
        let data = make_data(20, 5, 2, 0.0, 9);
        let reference = data.run(true, FULL_RADIUS, 1, None);
        for bad in [f64::NAN, f64::INFINITY] {
            let mut data = make_data(20, 5, 2, 0.0, 9);
            data.drift_target[[0, 2]] = bad;
            let res = data.run(true, FULL_RADIUS, 1, None);
            for j in 0..5 {
                let (got, want) = (res.field.column(j), reference.field.column(j));
                if j == 2 {
                    assert!(got.iter().all(|v| v.is_nan()), "{bad}: {got}");
                    assert!(error_of(&res).column(j).iter().all(|v| v.is_nan()));
                } else {
                    assert_eq!(got, want, "{bad}: target {j}");
                }
            }
            // no system is solved for that target, its 2 fields are skipped
            assert_eq!(res.stats.n_solves, 4);
            assert_eq!(res.stats.n_skipped, 2);
        }
    }

    #[test]
    fn unknown_drift_target_does_not_matter_if_the_drift_is_dropped() {
        // field 0 has 2 neighbors with data (too few for the drift, so
        // ordinary kriging), field 1 has all 20 (needs the drift)
        let mut data = make_data(20, 1, 2, 0.0, 9);
        data.cond_val.slice_mut(s![0, 2..]).fill(f64::NAN);
        data.drift_target[[0, 0]] = f64::NAN;
        let res = data.run(true, FULL_RADIUS, 1, None);
        let (field, error) = data.reference(0, 0, true, FULL_RADIUS).unwrap();
        assert_close(res.field[[0, 0]], field);
        assert_close(error_of(&res)[[0, 0]], error);
        assert!(res.field[[1, 0]].is_nan());
        assert_eq!(res.stats.n_without_drift, 1);
        assert_eq!(res.stats.n_skipped, 1);
    }

    // --- one field, small hand-made data -----------------------------------

    fn scattered_cond() -> (Array2<f64>, Array2<f64>) {
        let cond_pos = array![[0.0, 4.0, 8.0, 2.0, 6.0], [0.0, 3.0, 1.0, 7.0, 5.0]];
        let cond_val = array![[0.3, -0.5, 1.2, 0.1, -0.8]]; // (1, n)
        (cond_pos, cond_val)
    }

    /// One field without drift, ordinary kriging.
    fn krige_one(
        model: &CovModel,
        cond_pos: &Array2<f64>,
        cond_val: &Array2<f64>,
        target_pos: &Array2<f64>,
        cond_err: f64,
        exact: bool,
        radius: f64,
    ) -> LocalKrigeResult {
        let n = cond_pos.ncols();
        calc_field_krige_local(
            cond_pos.view(),
            cond_val.view(),
            target_pos.view(),
            model,
            Array1::from_elem(n, cond_err).view(),
            Array2::zeros((0, n)).view(),
            Array2::zeros((0, target_pos.ncols())).view(),
            true,
            exact,
            radius,
            1,
            None,
            true,
            None,
        )
        .unwrap()
    }

    #[test]
    fn exact_mode_reproduces_conditioning_value_at_conditioning_point() {
        let model = gaussian(2.0, 3.0, 0.0);
        let (cond_pos, cond_val) = scattered_cond();
        // target == the first conditioning point exactly
        let target_pos = cond_pos.column(0).to_owned().insert_axis(Axis(1));
        let res = krige_one(&model, &cond_pos, &cond_val, &target_pos, 0.0, true, 100.0);
        assert!((res.field[[0, 0]] - cond_val[[0, 0]]).abs() < 1e-6);
    }

    #[test]
    fn exact_mode_with_nugget_uses_the_gstools_zero_distance() {
        // exact kriging with a nugget (cond_err = nugget, as gstools'
        // "exact=True"): only the nugget on the RHS at distance "0"
        // reproduces the value; like gstools, distances up to
        // ZERO_DIST_TOL count as 0
        let model = gaussian(2.0, 3.0, 0.5);
        let (cond_pos, cond_val) = scattered_cond();
        for (offset, exact) in [(0.0, true), (1e-12, true), (1e-3, false)] {
            let target_pos = cond_pos.column(0).mapv(|v| v + offset).insert_axis(Axis(1));
            let res = krige_one(&model, &cond_pos, &cond_val, &target_pos, 0.5, true, 100.0);
            let diff = (res.field[[0, 0]] - cond_val[[0, 0]]).abs();
            assert_eq!(diff < 1e-6, exact, "offset {offset}: diff {diff}");
        }
    }

    #[test]
    fn duplicate_points_without_nugget_share_their_weight() {
        // Two conditioning points at the same position without nugget make
        // the covariance matrix singular. As global kriging with the pseudo
        // inverse, the duplicates share the weight: the result equals
        // kriging without the duplicates, with the mean of their values.
        // (Rounding makes the zero pivot tiny but nonzero, see PIVOT_EPS.)
        // For the smooth Gaussian model, points 1e-9 apart are duplicates
        // as well (the former LU step gave weights in the millions there).
        for (model, offset) in [
            (gaussian(1.0, 3.0, 0.0), 0.0),
            (gaussian(1.0, 3.0, 0.0), 1e-9),
            (test_util::exponential(1.0, 3.0, 0.0), 0.0),
        ] {
            let mut rng = Lcg(7);
            let pos = Array2::from_shape_fn((2, 30), |_| rng.uniform(0.0, 10.0));
            let val = Array2::from_shape_fn((1, 30), |_| rng.uniform(-1.0, 1.0));
            let targets = Array2::from_shape_fn((2, 25), |_| rng.uniform(0.0, 10.0));
            // the first 3 points twice, the copies with values + 1
            let copies = pos.slice(s![.., ..3]).mapv(|v| v + offset);
            let dup_pos = concatenate![Axis(1), pos, copies];
            let dup_val = concatenate![Axis(1), val, val.slice(s![.., ..3]).mapv(|v| v + 1.0)];
            let mut mean_val = val.clone();
            mean_val.slice_mut(s![.., ..3]).mapv_inplace(|v| v + 0.5);

            let res = krige_one(
                &model,
                &dup_pos,
                &dup_val,
                &targets,
                0.0,
                false,
                FULL_RADIUS,
            );
            let reference = krige_one(&model, &pos, &mean_val, &targets, 0.0, false, FULL_RADIUS);
            for j in 0..25 {
                let (f, f_ref) = (res.field[[0, j]], reference.field[[0, j]]);
                // (the Gaussian model without nugget extrapolates far, up to
                // about 100 here, global kriging as well)
                let tol = 1e-6 * (1.0 + f_ref.abs());
                assert!((f - f_ref).abs() < tol, "target {j}: {f} != {f_ref}");
                let (e, e_ref) = (error_of(&res)[[0, j]], error_of(&reference)[[0, j]]);
                assert!((e - e_ref).abs() < 1e-6, "target {j}: {e} != {e_ref}");
            }
        }
    }

    #[test]
    fn matches_manual_lhs_rhs_solve_when_radius_covers_everyone() {
        let model = gaussian(1.5, 3.0, 0.1);
        let (cond_pos, cond_val) = scattered_cond();
        let cond_no = cond_pos.ncols();
        let target_pos = array![[3.0], [3.0]];
        let res = krige_one(&model, &cond_pos, &cond_val, &target_pos, 0.1, false, 1e6);

        // Manually assemble the very same (full-neighborhood) system with
        // build_lhs/build_rhs/solve_dense directly, bypassing
        // the k-d tree entirely, and check the two paths agree.
        let target = target_pos.column(0);
        let dists: Vec<f64> = (0..cond_no)
            .map(|i| euclidean_dist(cond_pos.column(i), target))
            .collect();
        let lhs = build_lhs(
            cond_pos.view(),
            &model,
            Array1::from_elem(cond_no, 0.1).view(),
            true,
            Array2::zeros((0, cond_no)).view(),
        );
        let rhs = build_rhs(&dists, &model, false, true, Array1::zeros(0).view());
        let weights = solve_dense(lhs.view(), rhs.view()).unwrap();
        let expected_field: f64 = (0..cond_no).map(|i| weights[i] * cond_val[[0, i]]).sum();
        let expected_error = rhs.dot(&weights);

        assert!((res.field[[0, 0]] - expected_field).abs() < 1e-8);
        assert!((error_of(&res)[[0, 0]] - expected_error).abs() < 1e-8);
    }

    // `cond_pos`/`target_pos` being `ArrayView2` only fixes the array's
    // *rank* (a matrix: axis 0 = spatial dimension, axis 1 = point index).
    // The actual spatial dimensionality is `cond_pos.nrows()`, read at
    // runtime -- so the exact same function works unchanged for 1D and 3D
    // positions, not just the 2D data used in every other test here.

    #[test]
    fn works_with_1d_positions() {
        let model = gaussian(1.0, 3.0, 0.1);
        let cond_pos = array![[0.0, 2.0, 5.0, 8.0]]; // shape (1, 4)
        let cond_val = array![[0.1, 0.4, -0.2, 0.9]]; // (1, n)
        let target_pos = array![[1.0, 6.0]]; // shape (1, 2)
        let res = krige_one(&model, &cond_pos, &cond_val, &target_pos, 0.1, false, 100.0);
        assert_eq!(res.field.dim(), (1, 2)); // (fields, targets)
        assert!(res.field.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn works_with_3d_positions() {
        let model = gaussian(1.0, 3.0, 0.1);
        let cond_pos = array![
            [0.0, 2.0, 5.0, 8.0],
            [1.0, 0.0, 3.0, 2.0],
            [4.0, 1.0, 0.0, 5.0],
        ]; // shape (3, 4)
        let cond_val = array![[0.1, 0.4, -0.2, 0.9]]; // (1, n)
        let target_pos = array![[1.0, 6.0], [0.5, 1.0], [2.0, 3.0]]; // shape (3, 2)
        let res = krige_one(&model, &cond_pos, &cond_val, &target_pos, 0.1, false, 100.0);
        assert_eq!(res.field.dim(), (1, 2)); // (fields, targets)
        assert!(res.field.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn numerical_rank_finds_dependent_columns() {
        let k = 10;
        let mut rng = Lcg(31);
        let noise: Vec<f64> = (0..k).map(|_| rng.uniform(-1.0, 1.0)).collect();
        // the ones and a second column
        let rank = |col: &dyn Fn(usize) -> f64| {
            let mut mat: Vec<f64> = (0..k).map(|_| 1.0).chain((0..k).map(col)).collect();
            numerical_rank(k, &mut mat)
        };
        // a multiple of the ones, also with noise below the tolerance
        assert_eq!(rank(&|_| 100.0), 1);
        assert_eq!(rank(&|i| 100.0 + 1e-6 * noise[i]), 1);
        // independent, also if only slightly
        assert_eq!(rank(&|i| i as f64), 2);
        assert_eq!(rank(&|i| 100.0 + 1e-3 * noise[i]), 2);
        // large values (e.g. UTM coordinates) with a small spread
        assert_eq!(rank(&|i| 5.7e6 + 100.0 * noise[i]), 2);
        // zero columns don't count, a dependent column in the middle
        assert_eq!(numerical_rank(k, &mut vec![0.0; 2 * k]), 0);
        let mut mat: Vec<f64> = (0..3 * k)
            .map(|n| match n / k {
                0 => 1.0,
                1 => 3.0,
                _ => noise[n % k],
            })
            .collect();
        assert_eq!(numerical_rank(k, &mut mat), 2);
    }

    #[test]
    fn drift_contradicts_only_if_the_target_does_not_fit() {
        let k = 8;
        let flat = |_: usize, q: usize| if q == 0 { 1.0 } else { 100.0 };
        assert!(!drift_contradicts(k, 2, flat, &[1.0, 100.0]));
        assert!(drift_contradicts(k, 2, flat, &[1.0, 200.0]));
        // a covariate that is 0 at all neighbors
        let zero = |_: usize, q: usize| if q == 0 { 1.0 } else { 0.0 };
        assert!(!drift_contradicts(k, 2, zero, &[1.0, 0.0]));
        assert!(drift_contradicts(k, 2, zero, &[1.0, 5.0]));
        // without unbiasedness: a zero drift column alone
        assert!(drift_contradicts(k, 1, |_, _| 0.0, &[5.0]));
        // independent columns never contradict
        let varying = |i: usize, q: usize| if q == 0 { 1.0 } else { i as f64 };
        assert!(!drift_contradicts(k, 2, varying, &[1.0, 1e6]));
    }

    /// `n` conditioning points in [0, 10]^2 with `t` complete fields and the
    /// given drift rows, and the given target points and their drift
    fn drift_data(
        cond_pos: Array2<f64>,
        drift_cond: Array2<f64>,
        target_pos: Array2<f64>,
        drift_target: Array2<f64>,
        t: usize,
    ) -> Data {
        let n = cond_pos.ncols();
        let mut rng = Lcg(77);
        Data {
            cond_val: Array2::from_shape_fn((t, n), |_| rng.uniform(-1.0, 1.0)),
            cond_err: Array1::from_elem(n, 0.1),
            cond_pos,
            target_pos,
            drift_cond,
            drift_target,
        }
    }

    #[test]
    fn contradicting_drift_is_dropped() {
        // external drift with the same value at all neighbors (flat terrain:
        // 100, a covariate that is 0 around), the second target doesn't fit
        let (n, t) = (12, 3);
        let mut rng = Lcg(5);
        let cond_pos = Array2::from_shape_fn((2, n), |_| rng.uniform(0.0, 10.0));
        let target_pos = array![[5.0, 5.0], [5.0, 5.0]];
        for level in [100.0, 0.0] {
            let data = drift_data(
                cond_pos.clone(),
                Array2::from_elem((1, n), level),
                target_pos.clone(),
                array![[level, level + 100.0]],
                t,
            );
            let res = data.run(true, FULL_RADIUS, 1, None);
            let ordinary = drift_data(
                cond_pos.clone(),
                Array2::zeros((0, n)),
                target_pos.clone(),
                Array2::zeros((0, 2)),
                t,
            )
            .run(true, FULL_RADIUS, 1, None);
            // dropped: exactly ordinary kriging, counted for every field
            // (one solve, then reused)
            for f in 0..t {
                assert_eq!(res.field[[f, 1]], ordinary.field[[f, 1]]);
                assert_eq!(error_of(&res)[[f, 1]], error_of(&ordinary)[[f, 1]]);
            }
            assert_eq!(res.stats.n_without_drift, t);
            assert_eq!(res.stats.n_solves, 2);
            // the target that fits only repeats the unbiasedness constraint,
            // which gives the same weights
            for f in 0..t {
                assert!((res.field[[f, 0]] - ordinary.field[[f, 0]]).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn dependent_drift_is_kept_where_the_target_fits() {
        // universal kriging with a linear drift (x, y), neighbors on the
        // line y = 5: y only repeats the unbiasedness constraint
        let (n, t) = (12, 2);
        let mut rng = Lcg(9);
        let cond_pos =
            Array2::from_shape_fn(
                (2, n),
                |(d, _)| {
                    if d == 0 {
                        rng.uniform(0.0, 10.0)
                    } else {
                        5.0
                    }
                },
            );
        // on the line (inside and beyond its end) and off the line
        let target_pos = array![[4.0, 12.0, 4.0], [5.0, 5.0, 6.0]];
        let data = |drift_no: usize| {
            drift_data(
                cond_pos.clone(),
                cond_pos.slice(s![..drift_no, ..]).to_owned(),
                target_pos.clone(),
                target_pos.slice(s![..drift_no, ..]).to_owned(),
                t,
            )
            .run(true, FULL_RADIUS, 1, None)
        };
        let (res, only_x, ordinary) = (data(2), data(1), data(0));
        for f in 0..t {
            // on the line: the trend along the line is kept
            for j in 0..2 {
                assert!((res.field[[f, j]] - only_x.field[[f, j]]).abs() < 1e-8);
            }
            // off the line: dropped, exactly ordinary kriging
            assert_eq!(res.field[[f, 2]], ordinary.field[[f, 2]]);
        }
        assert_eq!(res.stats.n_without_drift, t);
    }

    #[test]
    fn singular_systems_do_not_depend_on_the_unit() {
        // Gaussian model without nugget, dense points and near duplicates:
        // the fast path fails and the SVD fallback solves the systems. Its
        // cutoff is relative, so the variance of the model (the unit of the
        // data) doesn't matter: the same weights for every variance.
        let mut rng = Lcg(23);
        let pos = Array2::from_shape_fn((2, 80), |_| rng.uniform(0.0, 10.0));
        let pos = concatenate![Axis(1), pos, pos.slice(s![.., ..5]).mapv(|v| v + 1e-9)];
        let val = Array2::from_shape_fn((1, 85), |_| rng.uniform(-1.0, 1.0));
        let targets = Array2::from_shape_fn((2, 20), |_| rng.uniform(0.0, 10.0));
        let run = |var: f64| {
            let model = gaussian(var, 3.0, 0.0);
            let values = val.mapv(|v| v * var.sqrt());
            krige_one(&model, &pos, &values, &targets, 0.0, false, RADIUS)
        };
        let reference = run(1.0);
        for var in [1e-8, 1e-4, 1e4, 1e8] {
            let res = run(var);
            for j in 0..20 {
                let (f, f_ref) = (res.field[[0, j]] / var.sqrt(), reference.field[[0, j]]);
                // (rounding differs, which the nearly singular systems amplify)
                let tol = 1e-6 * (1.0 + f_ref.abs());
                assert!(
                    (f - f_ref).abs() < tol,
                    "var {var}, target {j}: {f} != {f_ref}"
                );
                let (e, e_ref) = (error_of(&res)[[0, j]] / var, error_of(&reference)[[0, j]]);
                assert!(
                    (e - e_ref).abs() < 1e-6,
                    "var {var}, target {j}: {e} != {e_ref}"
                );
            }
        }
    }
}
