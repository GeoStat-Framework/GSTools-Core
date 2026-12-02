use super::distance::{
    categorical_candidate_distance, categorical_masked_candidate_distance,
    categorical_penalty_candidate_distance, continuous_candidate_distance,
    variation_candidate_distance,
};
use ndarray::{s, Array1, ArrayView1, ArrayView2};
use std::collections::HashMap;

/// Scan candidate anchors for one categorical data event.
///
/// The search walks the window from the given start, wrapping at its end.
///
/// # Arguments
///
/// * `lo` – Lower-left anchor of the TI search window (TI coordinates), shape `(dim,)`.
/// * `win_shape` – Search window shape, shape `(dim,)`.
/// * `start` – Flat index into the window to start scanning from.
///   The engine derives this offset from the preassigned per-node draw.
/// * `max_scan` – Maximum candidates to evaluate, capped to the window size.
/// * `threshold` – DSBC: `0` (accept a zero-distance match early);
///   DS: `> 0` (accept first `d < threshold`).
/// * `de_sim` – Data-event categorical values at the sim node, shape `(n,)`.
/// * `ti_flat` – Flattened TI (categories as `f64`), shape `(ti_size,)`.
/// * `ti_strides` – C-order strides into the TI, shape `(dim,)`.
/// * `lag_flat` – Flat lag offsets, shape `(n,)`.
/// * `node_weights` – Precomputed weights, shape `(n,)`.
///
/// # Returns
///
/// `Some(coords)` where `coords` has shape `(dim,)` with the TI coordinates of the
/// best-match anchor, or `None` for an empty/zero-sized window, a zero scan
/// budget, or when every visited candidate has `f64::INFINITY` distance.
#[allow(clippy::too_many_arguments)]
pub fn scan_node_categorical(
    lo: ArrayView1<'_, i64>,
    win_shape: ArrayView1<'_, i64>,
    start: usize,
    max_scan: usize,
    threshold: f64,
    de_sim: ArrayView1<'_, f64>,
    ti_flat: ArrayView1<'_, f64>,
    ti_strides: ArrayView1<'_, i64>,
    lag_flat: ArrayView1<'_, i64>,
    node_weights: ArrayView1<'_, f64>,
) -> Option<Array1<i64>> {
    let dim = lo.len();
    // A degenerate or empty window would abort on `% win_size` or
    // `dim - 1`; return "no match" instead.
    if dim == 0 {
        return None;
    }
    let win_shape_u: Vec<usize> = win_shape.iter().map(|&s| s as usize).collect();
    let win_size: usize = win_shape_u.iter().product();
    if win_size == 0 {
        return None;
    }

    // C-order strides into the window (not the TI)
    let mut win_strides = vec![1usize; dim];
    for d in (0..dim - 1).rev() {
        win_strides[d] = win_strides[d + 1] * win_shape_u[d + 1];
    }

    let dsbc = threshold <= 0.0;
    let mut best_d = f64::INFINITY;
    let mut best_coords: Option<Array1<i64>> = None;

    for k in 0..max_scan.min(win_size) {
        let pos = ((start % win_size) + k) % win_size;
        // Decode flat window position into dim-D TI coordinates
        let mut coords = Array1::<i64>::zeros(dim);
        let mut rem = pos;
        for d in 0..dim {
            let c = (rem / win_strides[d]) as i64;
            coords[d] = lo[d] + c;
            rem %= win_strides[d];
        }
        // Flat base index in TI for this candidate anchor
        let base: i64 = coords
            .iter()
            .zip(ti_strides.iter())
            .map(|(&c, &s)| c * s)
            .sum();

        // Weighted categorical distance for this candidate
        let d = categorical_candidate_distance(base, de_sim, ti_flat, lag_flat, node_weights);

        // DSBC: accept exact match immediately; DS: accept first under threshold
        if (dsbc && d == 0.0) || (!dsbc && d < threshold) {
            return Some(coords);
        }
        if d < best_d {
            best_d = d;
            best_coords = Some(coords);
        }
    }
    best_coords
}

const METRIC_CATEGORICAL: i64 = 0;
const METRIC_LP: i64 = 1;
const METRIC_VARIATION: i64 = 2;
const METRIC_CATEGORICAL_PENALTY: i64 = 3;

/// One step of a SplitMix64 PRNG; good avalanche, no low-bit structure.
#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Uniform integer in `[0, bound)` via Lemire's method with rejection; unbiased
/// (no modulo bias), `bound > 0`.
#[inline]
fn bounded_u64(state: &mut u64, bound: u64) -> u64 {
    let mut product = (splitmix64(state) as u128) * (bound as u128);
    let mut low = product as u64;
    if low < bound {
        let threshold = bound.wrapping_neg() % bound;
        while low < threshold {
            product = (splitmix64(state) as u128) * (bound as u128);
            low = product as u64;
        }
    }
    (product >> 64) as u64
}

/// `count` DISTINCT window positions in `[0, win_size)`, uniformly sampled
/// WITHOUT replacement in a node-local order keyed on `scan_seed`.
///
/// Partial Fisher–Yates over the virtual window `[0, win_size)`, with a sparse
/// map holding only the entries that were swapped, so memory and time are
/// `O(count)` (the scan budget) — never a full-window permutation. Because the
/// first draw is uniform over the whole window and each subsequent draw is
/// uniform over the remaining positions, the generated *prefix* of any length
/// is an unbiased sample without replacement; every position can appear first.
/// Determinism is independent of thread scheduling.
fn random_scan_positions(win_size: usize, scan_seed: u64, count: usize) -> Vec<usize> {
    let count = count.min(win_size);
    // Mix the node seed once so a zero seed is not a degenerate SplitMix start.
    let mut state = scan_seed ^ 0xD1B5_4A32_D192_ED03;
    // Sparse view of the virtual array a[k] = value currently at slot k; a slot
    // absent from the map still holds its identity value k.
    let mut swapped: std::collections::HashMap<usize, usize> = HashMap::with_capacity(count);
    let value_at = |swapped: &HashMap<usize, usize>, slot: usize| -> usize {
        swapped.get(&slot).copied().unwrap_or(slot)
    };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        // Draw slot j uniformly in [i, win_size); emit a[j], move a[i] into j.
        let j = i + bounded_u64(&mut state, (win_size - i) as u64) as usize;
        let drawn = value_at(&swapped, j);
        let displaced = value_at(&swapped, i);
        out.push(drawn);
        // Only slot j is read again (future i' > i never revisit slots < i').
        swapped.insert(j, displaced);
    }
    out
}

/// Full serial DSBC/DS scan for one node with any supported variable mixture.
///
/// Candidate order, threshold acceptance, first-in-scan-order tie handling,
/// masked support, multivariate weighting, and target-centre exclusion are
/// evaluated inside Rust. This raw helper accepts prepared events. The production
/// engine also owns event gathering, fallback selection, value retrieval,
/// variation mean shifting, and simulation-grid writes; Python supplies run
/// controls, geometry and pre-generated random draws.
///
/// Per-variable events are stored in concatenated one-dimensional arrays.
/// `event_offsets[v]..event_offsets[v + 1]` selects variable `v` in
/// `de_sim`, `lag_flat`, and `node_weights`. `metric_kinds` uses `0` for
/// categorical, `1` for continuous Lp, `2` for variation distance, and `3` for
/// categorical with a per-variable penalty matrix.
///
/// # Arguments
///
/// * `lo` – Lower-left TI coordinate of the common search window, shape `(dim,)`.
/// * `win_shape` – Common search-window shape, shape `(dim,)`.
/// * `start` – First flat C-order position in the search window.
/// * `max_scan` – Maximum candidates to visit, capped to the window size.
/// * `threshold` – DSBC when zero; otherwise strict DS acceptance `d < threshold`.
/// * `ti_flat` – All TI variables as contiguous rows, shape `(n_variables, ti_size)`.
/// * `ti_strides` – C-order strides of the shared TI shape, shape `(dim,)`.
/// * `active_ti_rows` – TI row index for every active event variable, shape `(v,)`.
/// * `event_offsets` – Offsets into concatenated event arrays, shape `(v + 1,)`.
/// * `de_sim` – Concatenated simulation-grid event values.
/// * `lag_flat` – Concatenated flat TI lag offsets.
/// * `node_weights` – Concatenated normalized event-node weights.
/// * `variable_weights` – Global variable weights for the active variables.
/// * `metric_kinds` – Metric code per active variable (`0`, `1`, `2`, or `3`).
/// * `has_nan` – Nonzero when the active TI variable uses masked semantics.
/// * `d_max` – Continuous normalization range per active variable.
/// * `p_norm` – Lp or variation exponent per active variable.
/// * `random_scan` – When true, visit a bounded, distinct, node-local random
///   candidate prefix instead of the sequential wrap-around order.
/// * `scan_seed` – Node-local seed for the random-scan prefix.
/// * `penalty_flat` – Concatenated row-major `C x C` penalty matrices for the
///   penalty (`metric_kind == 3`) variables.
/// * `penalty_offsets` – Start offset into `penalty_flat` per active variable.
/// * `penalty_ncat` – Category count `C` per active variable (`0` when unused).
/// * `target_ti_rows` – TI rows whose candidate-centre values will be copied.
/// * `check_centers` – Whether target centres must all be finite.
///
/// # Returns
///
/// The first accepted or best TI anchor in scan order. Returns `None` when no
/// candidate has a selectable distance, including an all-invalid masked
/// window.
#[allow(clippy::too_many_arguments)]
pub fn scan_node(
    lo: ArrayView1<'_, i64>,
    win_shape: ArrayView1<'_, i64>,
    start: usize,
    max_scan: usize,
    threshold: f64,
    ti_flat: ArrayView2<'_, f64>,
    ti_strides: ArrayView1<'_, i64>,
    active_ti_rows: ArrayView1<'_, i64>,
    event_offsets: ArrayView1<'_, i64>,
    de_sim: ArrayView1<'_, f64>,
    lag_flat: ArrayView1<'_, i64>,
    node_weights: ArrayView1<'_, f64>,
    variable_weights: ArrayView1<'_, f64>,
    metric_kinds: ArrayView1<'_, i64>,
    has_nan: ArrayView1<'_, u8>,
    d_max: ArrayView1<'_, f64>,
    p_norm: ArrayView1<'_, f64>,
    random_scan: bool,
    scan_seed: u64,
    penalty_flat: ArrayView1<'_, f64>,
    penalty_offsets: ArrayView1<'_, i64>,
    penalty_ncat: ArrayView1<'_, i64>,
    target_ti_rows: ArrayView1<'_, i64>,
    check_centers: bool,
) -> Option<Array1<i64>> {
    let dim = lo.len();
    // Reject a degenerate or empty window before any `% win_size`
    // (division by zero) or `dim - 1` (underflow) can abort the process.
    if dim == 0 {
        return None;
    }
    let win_shape_u: Vec<usize> = win_shape.iter().map(|&size| size as usize).collect();
    let win_size: usize = win_shape_u.iter().product();
    if win_size == 0 {
        return None;
    }
    let mut win_strides = vec![1_usize; dim];
    for axis in (0..dim - 1).rev() {
        win_strides[axis] = win_strides[axis + 1] * win_shape_u[axis + 1];
    }

    let dsbc = threshold <= 0.0;
    let active_weight_total: f64 = variable_weights.sum();
    // Copy to an owned buffer so a non-contiguous (strided) penalty array does
    // not abort via `.as_slice().expect(...)`; the matrix is tiny.
    let penalty_owned = penalty_flat.to_vec();
    let penalty_all = penalty_owned.as_slice();
    // Every active penalty variable's CxC block must fit the supplied buffer.
    for variable in 0..active_ti_rows.len() {
        if metric_kinds[variable] == METRIC_CATEGORICAL_PENALTY {
            let ncat = penalty_ncat[variable] as usize;
            let needed =
                (penalty_offsets[variable] as usize).saturating_add(ncat.saturating_mul(ncat));
            if needed > penalty_all.len() {
                return None;
            }
        }
    }
    let mut best_distance = f64::INFINITY;
    let mut best_coords: Option<Vec<i64>> = None;

    let max_scan = max_scan.min(win_size);

    // Random scan: effective-budget distinct positions, capped to the window,
    // in a node-local order keyed on this node's seed.
    let random_positions = if random_scan {
        random_scan_positions(win_size, scan_seed, max_scan)
    } else {
        Vec::new()
    };

    // scan_index indexes random_positions in random mode and drives the
    // wrap-around walk in sequential mode, so the range loop is intentional.
    #[allow(clippy::needless_range_loop)]
    for scan_index in 0..max_scan {
        let position = if random_scan {
            random_positions[scan_index]
        } else {
            ((start % win_size) + scan_index) % win_size
        };
        let mut coords = vec![0_i64; dim];
        let mut remainder = position;
        for axis in 0..dim {
            let local = remainder / win_strides[axis];
            coords[axis] = lo[axis] + local as i64;
            remainder %= win_strides[axis];
        }
        let base: i64 = coords
            .iter()
            .zip(ti_strides.iter())
            .map(|(&coordinate, &stride)| coordinate * stride)
            .sum();

        if check_centers
            && target_ti_rows
                .iter()
                .any(|&row| !ti_flat[(row as usize, base as usize)].is_finite())
        {
            continue;
        }

        let mut distance = 0.0_f64;
        for variable in 0..active_ti_rows.len() {
            // Skip zero-weight variables before evaluating the metric: an
            // all-undefined masked event returns +inf, and 0 * inf is
            // NaN, which would poison the best-candidate/threshold comparison.
            if variable_weights[variable] == 0.0 {
                continue;
            }
            let event_start = event_offsets[variable] as usize;
            let event_end = event_offsets[variable + 1] as usize;
            let de_var = de_sim.slice(s![event_start..event_end]);
            let lag_var = lag_flat.slice(s![event_start..event_end]);
            let weight_var = node_weights.slice(s![event_start..event_end]);
            let ti_var = ti_flat.row(active_ti_rows[variable] as usize);
            let masked = has_nan[variable] != 0;
            let variable_distance = match metric_kinds[variable] {
                METRIC_CATEGORICAL => {
                    if masked {
                        categorical_masked_candidate_distance(
                            base, de_var, ti_var, lag_var, weight_var,
                        )
                    } else {
                        categorical_candidate_distance(base, de_var, ti_var, lag_var, weight_var)
                    }
                }
                METRIC_CATEGORICAL_PENALTY => categorical_penalty_candidate_distance(
                    base,
                    de_var,
                    ti_var,
                    lag_var,
                    weight_var,
                    penalty_all,
                    penalty_offsets[variable] as usize,
                    penalty_ncat[variable] as usize,
                    masked,
                ),
                METRIC_LP => continuous_candidate_distance::<false>(
                    base,
                    de_var,
                    ti_var,
                    lag_var,
                    weight_var,
                    d_max[variable],
                    p_norm[variable],
                    masked,
                ),
                METRIC_VARIATION => variation_candidate_distance(
                    base,
                    de_var,
                    ti_var,
                    lag_var,
                    weight_var,
                    d_max[variable],
                    p_norm[variable],
                    masked,
                ),
                _ => f64::INFINITY,
            };
            distance += variable_weights[variable] * variable_distance;
        }
        if active_weight_total > 0.0 && active_weight_total < 1.0 {
            distance /= active_weight_total;
        }

        if (dsbc && distance <= 0.0) || (!dsbc && distance < threshold) {
            return Some(Array1::from_vec(coords));
        }
        if distance < best_distance {
            best_distance = distance;
            best_coords = Some(coords);
        }
    }

    best_coords.map(Array1::from_vec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn sampler_prefixes_cover_permutations_and_cap_budgets() {
        for size in [1, 2, 3, 4, 7, 8, 10, 31] {
            for seed in [0, 1, u64::MAX, 0x8000_0000_0000_0000] {
                let full = random_scan_positions(size, seed, size);
                let mut sorted = full.clone();
                sorted.sort_unstable();
                assert_eq!(sorted, (0..size).collect::<Vec<_>>());
                assert_eq!(full, random_scan_positions(size, seed, size + 7));
                for count in 0..=size {
                    assert_eq!(full[..count], random_scan_positions(size, seed, count));
                }
            }
        }
        assert!(random_scan_positions(0, 0, 5).is_empty());
    }

    #[test]
    fn sampler_ordered_prefix_frequency_regression() {
        // Fixed sample and predeclared generous tolerance: every ordered triple
        // of four distinct positions has probability 1/24. This detects gross
        // prefix bias, not a proof of PRNG uniformity or stream independence.
        let mut counts = std::collections::HashMap::new();
        for seed in 0..24_000 {
            *counts.entry(random_scan_positions(4, seed, 3)).or_insert(0) += 1;
        }
        assert_eq!(counts.len(), 24);
        assert!(counts.values().all(|&n| (800..=1200).contains(&n)));
    }

    #[test]
    fn bounded_integer_rejects_low_product_region() {
        let bound = (1_u64 << 63) + 1;
        let threshold = bound.wrapping_neg() % bound;
        let initial = (0..100)
            .find(|&seed| {
                let mut state = seed;
                ((splitmix64(&mut state) as u128 * bound as u128) as u64) < threshold
            })
            .unwrap();
        let mut expected_state = initial;
        let mut draws = 0;
        let expected = loop {
            let product = splitmix64(&mut expected_state) as u128 * bound as u128;
            draws += 1;
            if product as u64 >= threshold {
                break (product >> 64) as u64;
            }
        };
        assert!(draws > 1);
        let mut state = initial;
        assert_eq!(bounded_u64(&mut state, bound), expected);
        assert_eq!(state, expected_state);
    }

    #[test]
    fn bounded_integer_edges_stay_in_range() {
        for bound in [1, 2, 3, 7, 8, u64::MAX / 2 + 1, u64::MAX] {
            let mut state = u64::MAX;
            for _ in 0..1000 {
                assert!(bounded_u64(&mut state, bound) < bound);
            }
        }
    }

    #[test]
    fn random_scan_positions_are_distinct_and_in_range() {
        use std::collections::HashSet;
        // Full window: a permutation of [0, win_size).
        let full = random_scan_positions(10, 12345, 10);
        assert_eq!(full.len(), 10);
        assert_eq!(full.iter().copied().collect::<HashSet<_>>().len(), 10);
        assert!(full.iter().all(|&p| p < 10));
        // Non-power-of-two window, partial budget: still distinct + in range.
        let partial = random_scan_positions(7, 999, 5);
        assert_eq!(partial.len(), 5);
        assert_eq!(partial.iter().copied().collect::<HashSet<_>>().len(), 5);
        assert!(partial.iter().all(|&p| p < 7));
        // Deterministic for a fixed seed; different seeds generally differ.
        assert_eq!(
            random_scan_positions(64, 42, 8),
            random_scan_positions(64, 42, 8)
        );
        assert_ne!(
            random_scan_positions(64, 42, 8),
            random_scan_positions(64, 43, 8)
        );
    }

    #[test]
    fn random_scan_first_position_is_unbiased() {
        // A 4-cell window with a budget of 1 must be able to
        // pick every position first. The old power-of-two LCG produced only
        // 1 or 2 mod 4 first, never 0 or 3.
        use std::collections::HashSet;
        let firsts: HashSet<usize> = (0..64u64)
            .map(|seed| random_scan_positions(4, seed, 1)[0])
            .collect();
        assert_eq!(firsts, HashSet::from([0, 1, 2, 3]));
    }

    #[test]
    fn full_scan_multivariate_uses_one_shared_anchor() {
        let lo = array![0_i64];
        let win_shape = array![4_i64];
        let ti_flat = array![[0.0_f64, 1.0, 1.0, 0.0], [0.0_f64, 9.0, 2.0, 5.0],];
        let ti_strides = array![1_i64];
        let active_rows = array![0_i64, 1_i64];
        let offsets = array![0_i64, 1_i64, 2_i64];
        let de_sim = array![1.0_f64, 2.0_f64];
        let lag_flat = array![0_i64, 0_i64];
        let node_weights = array![1.0_f64, 1.0_f64];
        let variable_weights = array![0.5_f64, 0.5_f64];
        let metric_kinds = array![METRIC_CATEGORICAL, METRIC_LP];
        let has_nan = array![0_u8, 0_u8];
        let d_max = array![1.0_f64, 10.0_f64];
        let p_norm = array![1.0_f64, 1.0_f64];
        let target_rows = array![0_i64, 1_i64];

        let result = scan_node(
            lo.view(),
            win_shape.view(),
            0,
            4,
            0.0,
            ti_flat.view(),
            ti_strides.view(),
            active_rows.view(),
            offsets.view(),
            de_sim.view(),
            lag_flat.view(),
            node_weights.view(),
            variable_weights.view(),
            metric_kinds.view(),
            has_nan.view(),
            d_max.view(),
            p_norm.view(),
            false,
            0,
            Array1::<f64>::zeros(0).view(),
            Array1::<i64>::zeros(metric_kinds.len()).view(),
            Array1::<i64>::zeros(metric_kinds.len()).view(),
            target_rows.view(),
            false,
        )
        .unwrap();
        assert_eq!(result, array![2_i64]);
    }

    #[test]
    fn full_scan_ds_threshold_is_strict() {
        let lo = array![0_i64];
        let win_shape = array![2_i64];
        let ti_flat = array![[0.5_f64, 0.4_f64]];
        let ti_strides = array![1_i64];
        let active_rows = array![0_i64];
        let offsets = array![0_i64, 1_i64];
        let de_sim = array![0.0_f64];
        let lag_flat = array![0_i64];
        let node_weights = array![1.0_f64];
        let variable_weights = array![1.0_f64];
        let metric_kinds = array![METRIC_LP];
        let has_nan = array![0_u8];
        let d_max = array![1.0_f64];
        let p_norm = array![1.0_f64];
        let target_rows = array![0_i64];

        let result = scan_node(
            lo.view(),
            win_shape.view(),
            0,
            2,
            0.5,
            ti_flat.view(),
            ti_strides.view(),
            active_rows.view(),
            offsets.view(),
            de_sim.view(),
            lag_flat.view(),
            node_weights.view(),
            variable_weights.view(),
            metric_kinds.view(),
            has_nan.view(),
            d_max.view(),
            p_norm.view(),
            false,
            0,
            Array1::<f64>::zeros(0).view(),
            Array1::<i64>::zeros(metric_kinds.len()).view(),
            Array1::<i64>::zeros(metric_kinds.len()).view(),
            target_rows.view(),
            false,
        )
        .unwrap();
        assert_eq!(result, array![1_i64]);
    }

    #[test]
    fn full_scan_dsbc_tie_keeps_first_in_scan_order() {
        let lo = array![0_i64];
        let win_shape = array![3_i64];
        let ti_flat = array![[0.0_f64, 1.0_f64, 1.0_f64]];
        let ti_strides = array![1_i64];
        let active_rows = array![0_i64];
        let offsets = array![0_i64, 1_i64];
        let de_sim = array![1.0_f64];
        let lag_flat = array![0_i64];
        let node_weights = array![1.0_f64];
        let variable_weights = array![1.0_f64];
        let metric_kinds = array![METRIC_CATEGORICAL];
        let has_nan = array![0_u8];
        let d_max = array![1.0_f64];
        let p_norm = array![1.0_f64];
        let target_rows = array![0_i64];

        let result = scan_node(
            lo.view(),
            win_shape.view(),
            1,
            2,
            0.0,
            ti_flat.view(),
            ti_strides.view(),
            active_rows.view(),
            offsets.view(),
            de_sim.view(),
            lag_flat.view(),
            node_weights.view(),
            variable_weights.view(),
            metric_kinds.view(),
            has_nan.view(),
            d_max.view(),
            p_norm.view(),
            false,
            0,
            Array1::<f64>::zeros(0).view(),
            Array1::<i64>::zeros(metric_kinds.len()).view(),
            Array1::<i64>::zeros(metric_kinds.len()).view(),
            target_rows.view(),
            false,
        )
        .unwrap();
        assert_eq!(result, array![1_i64]);
    }

    #[test]
    fn full_scan_skips_invalid_target_centres_and_can_return_none() {
        let lo = array![0_i64];
        let win_shape = array![3_i64];
        let ti_flat = array![[1.0_f64, 1.0_f64, 1.0_f64], [f64::NAN, 7.0_f64, 8.0_f64],];
        let ti_strides = array![1_i64];
        let active_rows = array![0_i64];
        let offsets = array![0_i64, 1_i64];
        let de_sim = array![1.0_f64];
        let lag_flat = array![0_i64];
        let node_weights = array![1.0_f64];
        let variable_weights = array![1.0_f64];
        let metric_kinds = array![METRIC_CATEGORICAL];
        let has_nan = array![0_u8];
        let d_max = array![1.0_f64];
        let p_norm = array![1.0_f64];
        let target_rows = array![1_i64];

        let result = scan_node(
            lo.view(),
            win_shape.view(),
            0,
            3,
            0.0,
            ti_flat.view(),
            ti_strides.view(),
            active_rows.view(),
            offsets.view(),
            de_sim.view(),
            lag_flat.view(),
            node_weights.view(),
            variable_weights.view(),
            metric_kinds.view(),
            has_nan.view(),
            d_max.view(),
            p_norm.view(),
            false,
            0,
            Array1::<f64>::zeros(0).view(),
            Array1::<i64>::zeros(metric_kinds.len()).view(),
            Array1::<i64>::zeros(metric_kinds.len()).view(),
            target_rows.view(),
            true,
        )
        .unwrap();
        assert_eq!(result, array![1_i64]);

        let all_invalid_ti = array![[1.0_f64, 1.0_f64, 1.0_f64], [f64::NAN, f64::NAN, f64::NAN],];
        let no_result = scan_node(
            lo.view(),
            win_shape.view(),
            0,
            3,
            0.0,
            all_invalid_ti.view(),
            ti_strides.view(),
            active_rows.view(),
            offsets.view(),
            de_sim.view(),
            lag_flat.view(),
            node_weights.view(),
            variable_weights.view(),
            metric_kinds.view(),
            has_nan.view(),
            d_max.view(),
            p_norm.view(),
            false,
            0,
            Array1::<f64>::zeros(0).view(),
            Array1::<i64>::zeros(metric_kinds.len()).view(),
            Array1::<i64>::zeros(metric_kinds.len()).view(),
            target_rows.view(),
            true,
        );
        assert!(no_result.is_none());
    }

    #[test]
    fn full_scan_supports_l1_l2_lp_and_variation() {
        let lo = array![0_i64];
        let win_shape = array![3_i64];
        let ti_flat = array![[0.0_f64, 0.0_f64, 1.0_f64, 3.0_f64]];
        let ti_strides = array![1_i64];
        let active_rows = array![0_i64];
        let offsets = array![0_i64, 2_i64];
        let de_sim = array![1.0_f64, 3.0_f64];
        let lag_flat = array![0_i64, 1_i64];
        let node_weights = array![0.5_f64, 0.5_f64];
        let variable_weights = array![1.0_f64];
        let has_nan = array![0_u8];
        let d_max = array![3.0_f64];
        let target_rows = array![0_i64];

        for (metric, p) in [
            (METRIC_LP, 1.0_f64),
            (METRIC_LP, 2.0_f64),
            (METRIC_LP, 3.0_f64),
            (METRIC_VARIATION, 1.5_f64),
        ] {
            let metric_kinds = array![metric];
            let p_norm = array![p];
            let result = scan_node(
                lo.view(),
                win_shape.view(),
                0,
                3,
                0.0,
                ti_flat.view(),
                ti_strides.view(),
                active_rows.view(),
                offsets.view(),
                de_sim.view(),
                lag_flat.view(),
                node_weights.view(),
                variable_weights.view(),
                metric_kinds.view(),
                has_nan.view(),
                d_max.view(),
                p_norm.view(),
                false,
                0,
                Array1::<f64>::zeros(0).view(),
                Array1::<i64>::zeros(metric_kinds.len()).view(),
                Array1::<i64>::zeros(metric_kinds.len()).view(),
                target_rows.view(),
                false,
            )
            .unwrap();
            assert_eq!(result, array![2_i64]);
        }
    }

    #[test]
    fn full_scan_masked_event_renormalizes_common_support() {
        let lo = array![0_i64];
        let win_shape = array![2_i64];
        let ti_flat = array![[1.0_f64, f64::NAN, 0.0_f64]];
        let ti_strides = array![1_i64];
        let active_rows = array![0_i64];
        let offsets = array![0_i64, 2_i64];
        let de_sim = array![1.0_f64, 2.0_f64];
        let lag_flat = array![0_i64, 1_i64];
        let node_weights = array![0.25_f64, 0.75_f64];
        let variable_weights = array![1.0_f64];
        let metric_kinds = array![METRIC_LP];
        let has_nan = array![1_u8];
        let d_max = array![2.0_f64];
        let p_norm = array![1.0_f64];
        let target_rows = array![0_i64];

        let result = scan_node(
            lo.view(),
            win_shape.view(),
            0,
            2,
            0.0,
            ti_flat.view(),
            ti_strides.view(),
            active_rows.view(),
            offsets.view(),
            de_sim.view(),
            lag_flat.view(),
            node_weights.view(),
            variable_weights.view(),
            metric_kinds.view(),
            has_nan.view(),
            d_max.view(),
            p_norm.view(),
            false,
            0,
            Array1::<f64>::zeros(0).view(),
            Array1::<i64>::zeros(metric_kinds.len()).view(),
            Array1::<i64>::zeros(metric_kinds.len()).view(),
            target_rows.view(),
            false,
        )
        .unwrap();
        assert_eq!(result, array![0_i64]);
    }

    #[test]
    fn scan_node_cat_finds_exact_match() {
        // TI (1D): [1,2,3,2,1], window lo=[0], shape=[5], de=[2], lag=[0], w=[1.0]
        // DSBC: first exact match at scan position 1 (ti[1]=2) → return [1]
        let lo = array![0_i64];
        let win_shape = array![5_i64];
        let ti_flat = array![1.0_f64, 2.0_f64, 3.0_f64, 2.0_f64, 1.0_f64];
        let ti_strides = array![1_i64];
        let de_sim = array![2.0_f64];
        let lag_flat = array![0_i64];
        let weights = array![1.0_f64];
        let result = scan_node_categorical(
            lo.view(),
            win_shape.view(),
            0,
            5,
            0.0,
            de_sim.view(),
            ti_flat.view(),
            ti_strides.view(),
            lag_flat.view(),
            weights.view(),
        );
        assert!(result.is_some());
        assert_eq!(result.unwrap()[0], 1);
    }

    #[test]
    fn scan_node_cat_returns_best_when_no_exact() {
        // TI: [0,0,1], de=[2], DSBC → no exact match → best is any (all d=1.0) → first scanned
        let lo = array![0_i64];
        let win_shape = array![3_i64];
        let ti_flat = array![0.0_f64, 0.0_f64, 1.0_f64];
        let ti_strides = array![1_i64];
        let de_sim = array![2.0_f64];
        let lag_flat = array![0_i64];
        let weights = array![1.0_f64];
        let result = scan_node_categorical(
            lo.view(),
            win_shape.view(),
            0,
            3,
            0.0,
            de_sim.view(),
            ti_flat.view(),
            ti_strides.view(),
            lag_flat.view(),
            weights.view(),
        );
        assert!(result.is_some());
        assert_eq!(result.unwrap()[0], 0); // first scanned, all equal d=1.0
    }

    #[test]
    fn scan_node_cat_ds_mode_early_exit() {
        // DS mode: threshold=0.6. TI: [0,1,2], de=[1]
        // candidate 0: ti[0]=0 ≠ 1 → d=1.0 (≥0.6, no exit); candidate 1: ti[1]=1 == 1 → d=0.0 < 0.6 → exit
        let lo = array![0_i64];
        let win_shape = array![3_i64];
        let ti_flat = array![0.0_f64, 1.0_f64, 2.0_f64];
        let ti_strides = array![1_i64];
        let de_sim = array![1.0_f64];
        let lag_flat = array![0_i64];
        let weights = array![1.0_f64];
        let result = scan_node_categorical(
            lo.view(),
            win_shape.view(),
            0,
            3,
            0.6,
            de_sim.view(),
            ti_flat.view(),
            ti_strides.view(),
            lag_flat.view(),
            weights.view(),
        );
        assert!(result.is_some());
        assert_eq!(result.unwrap()[0], 1);
    }

    #[test]
    fn scan_node_cat_distinguishes_close_labels() {
        // Candidate 0 (0.2) differs from de=0.1; candidate 1 is the exact match.
        // The old tolerance-based comparison incorrectly accepted candidate 0.
        let lo = array![0_i64];
        let win_shape = array![2_i64];
        let ti_flat = array![0.2_f64, 0.1_f64];
        let ti_strides = array![1_i64];
        let de_sim = array![0.1_f64];
        let lag_flat = array![0_i64];
        let weights = array![1.0_f64];
        let result = scan_node_categorical(
            lo.view(),
            win_shape.view(),
            0,
            2,
            0.0,
            de_sim.view(),
            ti_flat.view(),
            ti_strides.view(),
            lag_flat.view(),
            weights.view(),
        );
        assert!(result.is_some());
        assert_eq!(result.unwrap()[0], 1);
    }
}
