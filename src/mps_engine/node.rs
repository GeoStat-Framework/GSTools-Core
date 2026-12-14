use super::input::{Domain, Grid, PathInputs, PreparedPass, SearchParams};
use super::schedule::{select_neighbors, simulation_dependency, Dependency};
use super::PassMode;
use crate::mps::{
    scan_prepared, EventView, Metric, MpsError, PreparedEvent, ScanOrder, ScanScratch, ScanWindow,
    TiRow,
};
use ndarray::{ArrayView1, ArrayView2};
use std::cmp::Reverse;

/// One variable's data event. `lags` holds `dim` SG (or transformed TI)
/// components per position, in the same order as the other fields.
#[derive(Default)]
struct Event {
    dim: usize,
    values: Vec<f64>,
    conditioned: Vec<bool>,
    lags: Vec<i64>,
    lag_norms: Vec<f64>,
}

impl Event {
    #[cfg(test)]
    fn with_capacity(dim: usize, capacity: usize) -> Self {
        Self {
            dim,
            values: Vec::with_capacity(capacity),
            conditioned: Vec::with_capacity(capacity),
            lags: Vec::with_capacity(capacity * dim),
            lag_norms: Vec::with_capacity(capacity),
        }
    }

    /// Empty the event for reuse, keeping its allocations.
    fn reset(&mut self, dim: usize) {
        self.dim = dim;
        self.values.clear();
        self.conditioned.clear();
        self.lags.clear();
        self.lag_norms.clear();
    }

    fn len(&self) -> usize {
        self.values.len()
    }

    fn lag_rows(&self) -> std::slice::ChunksExact<'_, i64> {
        self.lags.chunks_exact(self.dim.max(1))
    }

    fn push(
        &mut self,
        value: f64,
        conditioned: bool,
        lag: impl IntoIterator<Item = i64>,
        norm: f64,
    ) {
        self.values.push(value);
        self.conditioned.push(conditioned);
        self.lags.extend(lag);
        self.lag_norms.push(norm);
    }

    fn truncate(&mut self, keep: usize) {
        self.values.truncate(keep);
        self.conditioned.truncate(keep);
        self.lags.truncate(keep * self.dim);
        self.lag_norms.truncate(keep);
    }

    /// Keep the positions marked in `keep`, in order.
    fn retain(&mut self, keep: &[bool]) {
        let dim = self.dim;
        let kept_indices = keep.iter().enumerate().filter(|&(_, &kept)| kept);
        let mut kept = 0;
        for (index, _) in kept_indices {
            self.values[kept] = self.values[index];
            self.conditioned[kept] = self.conditioned[index];
            self.lag_norms[kept] = self.lag_norms[index];
            self.lags
                .copy_within(index * dim..(index + 1) * dim, kept * dim);
            kept += 1;
        }
        self.truncate(kept);
    }
}

/// Buffers for transforming and reducing one event.
#[derive(Default)]
struct TransformScratch {
    transformed: Vec<i64>,
    order: Vec<usize>,
    keep: Vec<bool>,
    nonzero: Vec<usize>,
    excess: Vec<i64>,
}

/// Per-variable scoring support built from a finished event.
#[derive(Default)]
struct Support {
    lags: Vec<i64>,
    weights: Vec<f64>,
}

/// Buffers reused across the nodes evaluated by one worker. Every buffer is
/// cleared before use, so results never depend on an earlier node.
#[derive(Default)]
pub(super) struct NodeScratch {
    targets: Vec<usize>,
    events: Vec<Event>,
    support: Vec<Support>,
    transform: TransformScratch,
    min_lag: Vec<i64>,
    max_lag: Vec<i64>,
    win_lo: Vec<i64>,
    win_hi: Vec<i64>,
    win_shape: Vec<usize>,
    scan: ScanScratch,
}

pub(super) struct NodeResult {
    pub(super) flat: usize,
    pub(super) values: Vec<(usize, f64)>,
    pub(super) strict_fallback_count: usize,
    pub(super) collapsed_lag_count: usize,
}

/// Normalized spatial and conditioning weights of one event, written to `weights`.
fn compute_node_weights(
    lag_norms: &[f64],
    conditioned: &[bool],
    distance_power: f64,
    cond_weight: f64,
    weights: &mut Vec<f64>,
) {
    weights.clear();
    weights.resize(lag_norms.len(), 1.0);
    if distance_power != 0.0 {
        for (weight, &norm) in weights.iter_mut().zip(lag_norms.iter()) {
            if norm != 0.0 {
                *weight = norm.powf(-distance_power);
            }
        }
    }
    for (weight, &is_conditioned) in weights.iter_mut().zip(conditioned.iter()) {
        if is_conditioned {
            *weight *= cond_weight;
        }
    }
    let total: f64 = weights.iter().sum();
    if total.is_finite() && total > 0.0 {
        // Direct normalization preserves the ordinary-case arithmetic order.
        for weight in weights.iter_mut() {
            *weight /= total;
        }
        return;
    }

    // Degenerate direct sum: raw weights overflowed to +inf (large
    // finite cond_weight) or every positive weight underflowed to 0 (large
    // distance_power). Rebuild in the log domain so neither extreme collapses
    // to a uniform or all-zero event. A node is a structural zero only by
    // intent: a conditioning node with cond_weight == 0.
    let count = weights.len();
    let structural_zero = |index: usize| cond_weight == 0.0 && conditioned[index];
    if (0..count).all(structural_zero) {
        weights.fill(0.0);
        return;
    }
    // log weight_i = -power * (log r_i - min log r) + log(cond_weight?), with
    // r_i = 1 for a zero-lag baseline; then subtract the max before exp.
    let log_lag: Vec<f64> = lag_norms
        .iter()
        .map(|&norm| {
            if distance_power != 0.0 && norm != 0.0 {
                norm.ln()
            } else {
                0.0
            }
        })
        .collect();
    let min_log_lag = (0..count)
        .filter(|&i| !structural_zero(i))
        .map(|i| log_lag[i])
        .fold(f64::INFINITY, f64::min);
    let log_cond = if cond_weight > 0.0 {
        cond_weight.ln()
    } else {
        0.0
    };
    let mut log_w: Vec<f64> = (0..count)
        .map(|i| {
            if structural_zero(i) {
                f64::NEG_INFINITY
            } else {
                let mut value = -distance_power * (log_lag[i] - min_log_lag);
                if conditioned[i] {
                    value += log_cond;
                }
                value
            }
        })
        .collect();
    let max_log_w = log_w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for value in &mut log_w {
        *value -= max_log_w;
    }
    for (weight, &value) in weights.iter_mut().zip(log_w.iter()) {
        *weight = if value.is_finite() { value.exp() } else { 0.0 };
    }
    let total: f64 = weights.iter().sum();
    for weight in weights.iter_mut() {
        *weight /= total;
    }
}

/// Length of the longest event prefix that fits the TI, with its per-axis
/// lag range in `min_lag` and `max_lag`. Validated TI extents fit `i64`.
///
/// Returns `None` when a nonempty event has no fitting nonempty prefix. The
/// flag reports a strict window that had to drop lags. Adding a lag only
/// widens the per-axis lag range, so the valid prefix ends just before the
/// first lag that does not fit.
fn window_prefix(
    event: &Event,
    ti_shape: ArrayView1<'_, usize>,
    partial_boundary: bool,
    min_lag: &mut Vec<i64>,
    max_lag: &mut Vec<i64>,
) -> (Option<usize>, bool) {
    let dim = ti_shape.len();
    // The centre (zero lag) is always part of the window.
    min_lag.clear();
    min_lag.resize(dim, 0);
    max_lag.clear();
    max_lag.resize(dim, 0);
    let mut keep = 0;
    for lag in event.lag_rows() {
        let fits = (0..dim).all(|axis| {
            // Validation bounds the lags, so the spread cannot overflow.
            max_lag[axis].max(lag[axis]) - min_lag[axis].min(lag[axis]) < ti_shape[axis] as i64
        });
        if !fits {
            break;
        }
        for axis in 0..dim {
            min_lag[axis] = min_lag[axis].min(lag[axis]);
            max_lag[axis] = max_lag[axis].max(lag[axis]);
        }
        keep += 1;
    }
    let strict_fallback = keep < event.len() && !partial_boundary;
    if keep == 0 && event.len() > 0 {
        return (None, strict_fallback);
    }
    (Some(keep), strict_fallback)
}

/// Map an event's SG lags into TI lags, drop collapsed duplicates and then
/// the lags that cannot fit the TI. Returns the number of collapsed lags.
///
/// The first of several equal transformed lags is kept. While the nonzero
/// lags span more than the TI along some axis, the axis with the largest
/// excess (lowest index on ties) loses its largest absolute lag (earliest
/// on ties).
fn transform_and_reduce_event(
    event: &mut Event,
    matrix: ArrayView2<'_, f64>,
    ti_shape: ArrayView1<'_, usize>,
    scratch: &mut TransformScratch,
) -> usize {
    let dim = event.dim;
    let TransformScratch {
        transformed,
        order,
        keep,
        nonzero,
        excess,
    } = scratch;
    transformed.clear();
    for lag in event.lag_rows() {
        for output_axis in 0..dim {
            let value: f64 = (0..dim)
                .map(|input_axis| lag[input_axis] as f64 * matrix[(output_axis, input_axis)])
                .sum();
            transformed.push(value.round_ties_even() as i64);
        }
    }
    // Keep the first of equal lags: a stable sort groups equal lags in
    // position order, and every later member of a group is dropped.
    let width = dim.max(1);
    let row = |index: usize| &transformed[index * width..(index + 1) * width];
    order.clear();
    order.extend(0..event.len());
    order.sort_by(|&a, &b| row(a).cmp(row(b)));
    keep.clear();
    keep.resize(event.len(), true);
    for pair in order.windows(2) {
        if row(pair[0]) == row(pair[1]) {
            keep[pair[1]] = false;
        }
    }
    let collapsed = keep.iter().filter(|&&kept| !kept).count();
    std::mem::swap(&mut event.lags, transformed);
    event.retain(keep);

    nonzero.clear();
    nonzero.extend(
        event.lag_rows().enumerate().filter_map(|(index, lag)| {
            lag.iter().any(|&component| component != 0).then_some(index)
        }),
    );
    let alive = keep;
    alive.clear();
    alive.resize(event.len(), true);
    let lag = |index: usize, axis: usize| event.lags[index * dim + axis];
    loop {
        let survivors = || nonzero.iter().copied().filter(|&index| alive[index]);
        excess.clear();
        excess.extend((0..dim).map(|axis| {
            let min_lag = survivors()
                .map(|index| lag(index, axis))
                .min()
                .unwrap_or(0)
                .min(0);
            let max_lag = survivors()
                .map(|index| lag(index, axis))
                .max()
                .unwrap_or(0)
                .max(0);
            max_lag - min_lag - (ti_shape[axis] as i64 - 1)
        }));
        if excess.iter().all(|&amount| amount <= 0) {
            break;
        }
        let axis = excess
            .iter()
            .enumerate()
            .max_by_key(|&(index, &amount)| (amount, Reverse(index)))
            .map_or(0, |(index, _)| index);
        let Some(drop) = survivors().max_by_key(|&index| (lag(index, axis).abs(), Reverse(index)))
        else {
            break;
        };
        alive[drop] = false;
    }
    event.retain(alive);
    collapsed
}

/// TI cell pasted when no candidate is scored: a uniformly drawn jointly
/// defined cell for a TI with missing values, or a cell drawn per axis.
fn fallback_flat(node: usize, u_fallback: ArrayView2<'_, f64>, domain: &Domain<'_>) -> usize {
    match &domain.joint_valid {
        // Uniforms lie in [0, 1), so the truncated index is below the length.
        Some(valid) => valid[(u_fallback[(node, 0)] * valid.len() as f64) as usize],
        None => (0..domain.shape.len())
            .map(|axis| {
                let extent = domain.shape[axis];
                let coordinate = (u_fallback[(node, axis)] * extent as f64) as i64;
                coordinate * domain.strides[axis]
            })
            .sum::<i64>() as usize,
    }
}

pub(super) fn simulate_node(
    node: usize,
    fields: ArrayView2<'_, f64>,
    inputs: &PreparedPass<'_>,
    domain: &Domain<'_>,
    mode: PassMode,
    scratch: &mut NodeScratch,
) -> Result<NodeResult, MpsError> {
    let Grid {
        shape: sim_shape,
        conditioned,
        ..
    } = inputs.grid;
    let PathInputs {
        u_start,
        u_fallback,
        ..
    } = inputs.path;
    let variables = inputs.variables;
    let SearchParams {
        threshold,
        scan_fraction,
        random_scan,
        partial_boundary,
        ..
    } = inputs.search;
    let NodeScratch {
        targets,
        events,
        support,
        transform,
        min_lag,
        max_lag,
        win_lo,
        win_hi,
        win_shape,
        scan,
    } = scratch;
    let ti = domain.ti;
    let ti_shape = domain.shape;
    let d_max = domain.d_max;
    let cleanup = mode.is_cleanup();
    let ti_strides = &domain.strides;
    let node_flat = inputs.path_flat[node];
    // Cleanup reopens an already-complete field: a non-conditioned variable is
    // always a target (its stale value is suppressed, never a self-constraint),
    // and only a hard-conditioned variable stays as a collocated h=0 row. The
    // main pass instead keys both off the uninformed (NaN) state.
    let is_target = |variable: usize| {
        if cleanup {
            conditioned[(variable, node_flat)] == 0
        } else {
            fields[(variable, node_flat)].is_nan()
        }
    };
    targets.clear();
    targets.extend((0..fields.nrows()).filter(|&v| is_target(v)));
    let targets = &*targets;

    let fallback = |strict_fallback_count, collapsed_lag_count| {
        let source = fallback_flat(node, u_fallback, domain);
        Ok(NodeResult {
            flat: node_flat,
            values: targets
                .iter()
                .map(|&variable| (variable, ti[(variable, source)]))
                .collect(),
            strict_fallback_count,
            collapsed_lag_count,
        })
    };

    let dim = sim_shape.len();
    events.resize_with(variables.len(), Event::default);
    let mut collapsed_lag_count = 0_usize;
    for ((variable, config), event) in variables.iter().enumerate().zip(events.iter_mut()) {
        event.reset(dim);
        // Zero-weight variables are excluded before search geometry.
        // An empty event places no constraint on the TI-window
        // intersection and is never scored, so an ignored variable cannot
        // discard a valid positive-weight match. Its centre is still pasted
        // from the chosen anchor (targets are independent of weight).
        if config.weight == 0.0 {
            continue;
        }
        if !is_target(variable) {
            event.push(
                fields[(variable, node_flat)],
                conditioned[(variable, node_flat)] != 0,
                std::iter::repeat_n(0, dim),
                0.0,
            );
        }
        // The level builders made the same selection, so every cell read here
        // is hard data or was committed in an earlier level.
        select_neighbors(inputs, node, variable, |offset_index, flat| {
            if !cleanup
                && matches!(
                    simulation_dependency(inputs, node, variable, flat),
                    Dependency::Unavailable
                )
            {
                return false;
            }
            event.push(
                fields[(variable, flat)],
                conditioned[(variable, flat)] != 0,
                inputs.offsets.rows.row(offset_index).iter().copied(),
                inputs.offsets.norm(offset_index),
            );
            true
        });
        if let Some(lag_matrices) = inputs.path.lag_matrices {
            collapsed_lag_count += transform_and_reduce_event(
                event,
                lag_matrices.slice(ndarray::s![node, .., ..]),
                ti_shape,
                transform,
            );
        }
    }
    let events = &mut events[..variables.len()];

    if events.iter().all(|event| event.len() == 0) {
        return fallback(0, collapsed_lag_count);
    }

    win_lo.clear();
    win_lo.resize(ti_shape.len(), 0);
    win_hi.clear();
    win_hi.extend(ti_shape.iter().map(|&size| size as i64 - 1));
    let mut strict_fallback_count = 0_usize;
    for event in events.iter_mut() {
        let (keep, strict_fallback) =
            window_prefix(event, ti_shape, partial_boundary, min_lag, max_lag);
        if strict_fallback {
            strict_fallback_count += 1;
        }
        let Some(keep) = keep else {
            return fallback(strict_fallback_count, collapsed_lag_count);
        };
        event.truncate(keep);
        for axis in 0..ti_shape.len() {
            win_lo[axis] = win_lo[axis].max(-min_lag[axis]);
            win_hi[axis] = win_hi[axis].min(ti_shape[axis] as i64 - 1 - max_lag[axis]);
        }
    }
    if win_lo.iter().zip(win_hi.iter()).any(|(&lo, &hi)| lo > hi) {
        return fallback(strict_fallback_count, collapsed_lag_count);
    }

    // Build scoring support only after transforms, duplicate reduction and
    // window truncation. Prepared events borrow these stable buffers.
    support.resize_with(variables.len(), Support::default);
    for ((event, config), support) in events.iter().zip(variables).zip(support.iter_mut()) {
        support.lags.clear();
        support.weights.clear();
        if event.len() == 0 {
            continue;
        }
        support.lags.extend(event.lag_rows().map(|lag| {
            lag.iter()
                .zip(ti_strides.iter())
                .map(|(&component, &stride)| component * stride)
                .sum::<i64>()
        }));
        compute_node_weights(
            &event.lag_norms,
            &event.conditioned,
            config.distance_power,
            config.cond_weight,
            &mut support.weights,
        );
    }
    // All-zero-weight events still count toward the total but are not scored;
    // masked kernels would read them as +inf.
    let active_weight_total: f64 = events
        .iter()
        .zip(variables)
        .filter(|(event, _)| event.len() > 0)
        .map(|(_, config)| config.weight)
        .sum();
    let prepared: Vec<_> = events
        .iter()
        .zip(support.iter())
        .enumerate()
        .filter(|(_, (event, support))| {
            event.len() > 0 && support.weights.iter().any(|&weight| weight != 0.0)
        })
        .map(|(variable, (event, support))| {
            let config = &variables[variable];
            PreparedEvent {
                ti: TiRow::new(ti.row(variable)),
                event: EventView {
                    values: ArrayView1::from(event.values.as_slice()),
                    lags: ArrayView1::from(support.lags.as_slice()),
                    weights: ArrayView1::from(support.weights.as_slice()),
                },
                variable_weight: config.weight,
                metric: config.metric,
                masked: domain.has_nan[variable],
                range: d_max[variable],
            }
        })
        .collect();

    win_shape.clear();
    win_shape.extend(
        win_lo
            .iter()
            .zip(win_hi.iter())
            // An empty window was rejected above, so the extent is positive.
            .map(|(&lo, &hi)| (hi - lo + 1) as usize),
    );
    let window = ScanWindow::new(
        ArrayView1::from(win_lo.as_slice()),
        ArrayView1::from(win_shape.as_slice()),
        ArrayView1::from(ti_strides.as_slice()),
    )
    .ok_or("MPS search window is empty or exceeds the training image")?;
    let win_size = window.size();
    let max_scan = 1_usize.max(win_size.min((scan_fraction * domain.size as f64) as usize));
    let start = (u_start[node] * win_size as f64) as usize;
    // Node-local random-scan seed from the 53 significant bits of the uniform.
    let scan_seed = (u_start[node] * 9007199254740992.0) as u64; // 2^53

    let order = ScanOrder {
        start,
        budget: max_scan,
        threshold,
        random: random_scan,
        seed: scan_seed,
    };
    let anchor = scan_prepared(
        &window,
        &prepared,
        &order,
        &inputs.penalty,
        active_weight_total,
        |base| {
            domain.joint_valid.is_none() || targets.iter().all(|&row| ti[(row, base)].is_finite())
        },
        scan,
    );
    let Some(anchor) = anchor else {
        return fallback(strict_fallback_count, collapsed_lag_count);
    };
    let anchor_flat = anchor.flat;

    let values = targets
        .iter()
        .map(|&variable| {
            let center = ti[(variable, anchor_flat)];
            if !matches!(variables[variable].metric, Metric::Variation { .. })
                || events[variable].len() == 0
            {
                return (variable, center);
            }
            // Common-support mean shift: average SG - TI over only
            // the lags where BOTH the SG event value and the anchored TI value
            // are finite — the exact support the variation score used. The
            // means computed independently would shift the paste using values
            // outside the event support used for scoring.
            let event = &events[variable];
            let mut shift_sum = 0.0_f64;
            let mut common = 0_usize;
            for (index, lag) in event.lag_rows().enumerate() {
                let sg_value = event.values[index];
                if !sg_value.is_finite() {
                    continue;
                }
                let lag_flat: i64 = lag
                    .iter()
                    .zip(ti_strides.iter())
                    .map(|(&component, &stride)| component * stride)
                    .sum();
                let ti_value = ti[(variable, (anchor_flat as i64 + lag_flat) as usize)];
                if !ti_value.is_finite() {
                    continue;
                }
                shift_sum += sg_value - ti_value;
                common += 1;
            }
            let shift = if common > 0 {
                shift_sum / common as f64
            } else {
                0.0
            };
            (variable, center + shift)
        })
        .collect();

    Ok(NodeResult {
        flat: node_flat,
        values,
        strict_fallback_count,
        collapsed_lag_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mps_engine::{
        simulate_engine, PassInputs, TrainingImages, VariableConfig, Variables,
    };
    use ndarray::{array, Array1, Array2};

    type WindowBounds = Option<(Vec<i64>, Vec<i64>, usize)>;

    /// Window corners and prefix length from [`window_prefix`].
    fn window_bounds(
        event: &Event,
        ti_shape: ArrayView1<'_, i64>,
        partial_boundary: bool,
    ) -> (WindowBounds, bool) {
        let (mut min_lag, mut max_lag) = (vec![9; 5], vec![-9; 5]);
        let extents = ti_shape.mapv(|extent| extent as usize);
        let (keep, strict) = window_prefix(
            event,
            extents.view(),
            partial_boundary,
            &mut min_lag,
            &mut max_lag,
        );
        let bounds = keep.map(|keep| {
            let lo = min_lag.iter().map(|&lag| -lag).collect();
            let hi = (0..ti_shape.len())
                .map(|axis| ti_shape[axis] - 1 - max_lag[axis])
                .collect();
            (lo, hi, keep)
        });
        (bounds, strict)
    }

    fn weights(norms: &[f64], conditioned: &[bool], power: f64, cond: f64) -> Vec<f64> {
        // Stale content must not leak into the result.
        let mut out = vec![7.0; 3];
        compute_node_weights(norms, conditioned, power, cond, &mut out);
        out
    }

    /// Transform with a scratch already used by an unrelated event.
    fn transform(
        event: &mut Event,
        matrix: ArrayView2<'_, f64>,
        shape: ArrayView1<'_, i64>,
    ) -> usize {
        let mut scratch = TransformScratch::default();
        let mut other = Event::with_capacity(3, 4);
        for k in 0..4 {
            other.push(k as f64, false, [k, -k, 2 * k], 1.0);
        }
        transform_and_reduce_event(
            &mut other,
            array![[0.5, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].view(),
            array![2_usize, 3, 4].view(),
            &mut scratch,
        );
        let extents = shape.mapv(|extent| extent as usize);
        transform_and_reduce_event(event, matrix, extents.view(), &mut scratch)
    }

    fn event(lags: &[&[i64]]) -> Event {
        let dim = lags.first().map_or(1, |lag| lag.len());
        let mut event = Event::with_capacity(dim, lags.len());
        for (index, lag) in lags.iter().enumerate() {
            let norm = lag.iter().map(|&x| (x * x) as f64).sum::<f64>().sqrt();
            event.push(index as f64, index % 2 == 0, lag.iter().copied(), norm);
        }
        event
    }

    fn rows(event: &Event) -> Vec<Vec<i64>> {
        event.lag_rows().map(<[i64]>::to_vec).collect()
    }

    /// Previous implementation: try every prefix from longest to shortest.
    fn oracle_window(lags: &[Vec<i64>], shape: &[i64], partial: bool) -> (WindowBounds, bool) {
        let bounds = |keep: usize| {
            let nonzero: Vec<_> = lags[..keep]
                .iter()
                .filter(|l| l.iter().any(|&c| c != 0))
                .collect();
            let mut lo = vec![0_i64; shape.len()];
            let mut hi: Vec<i64> = shape.iter().map(|&n| n - 1).collect();
            for axis in 0..shape.len() {
                let min = nonzero.iter().map(|l| l[axis]).min().unwrap_or(0);
                let max = nonzero.iter().map(|l| l[axis]).max().unwrap_or(0);
                lo[axis] = 0_i64.max(-min);
                hi[axis] = (shape[axis] - 1).min(shape[axis] - 1 - max);
            }
            lo.iter().zip(&hi).all(|(a, b)| a <= b).then_some((lo, hi))
        };
        if let Some((lo, hi)) = bounds(lags.len()) {
            return (Some((lo, hi, lags.len())), false);
        }
        for keep in (1..lags.len()).rev() {
            if let Some((lo, hi)) = bounds(keep) {
                return (Some((lo, hi, keep)), !partial);
            }
        }
        (None, !partial)
    }

    /// Previous implementation: quadratic deduplication and repeated removal.
    fn oracle_transform(
        lags: &[Vec<i64>],
        matrix: &Array2<f64>,
        shape: &[i64],
    ) -> (Vec<usize>, usize) {
        let dim = shape.len();
        let mapped: Vec<Vec<i64>> = lags
            .iter()
            .map(|lag| {
                (0..dim)
                    .map(|o| {
                        (0..dim)
                            .map(|i| lag[i] as f64 * matrix[(o, i)])
                            .sum::<f64>()
                            .round_ties_even() as i64
                    })
                    .collect()
            })
            .collect();
        let mut keep: Vec<usize> = Vec::new();
        for index in 0..mapped.len() {
            if !keep.iter().any(|&prior| mapped[prior] == mapped[index]) {
                keep.push(index);
            }
        }
        let collapsed = mapped.len() - keep.len();
        loop {
            let nonzero: Vec<usize> = (0..keep.len())
                .filter(|&k| mapped[keep[k]].iter().any(|&c| c != 0))
                .collect();
            if nonzero.is_empty() {
                break;
            }
            let over: Vec<i64> = (0..dim)
                .map(|axis| {
                    let min = nonzero
                        .iter()
                        .map(|&k| mapped[keep[k]][axis])
                        .min()
                        .unwrap_or(0)
                        .min(0);
                    let max = nonzero
                        .iter()
                        .map(|&k| mapped[keep[k]][axis])
                        .max()
                        .unwrap_or(0)
                        .max(0);
                    max - min - (shape[axis] - 1)
                })
                .collect();
            if over.iter().all(|&x| x <= 0) {
                break;
            }
            let axis = over
                .iter()
                .enumerate()
                .max_by_key(|&(i, &x)| (x, Reverse(i)))
                .map(|(i, _)| i)
                .unwrap();
            let drop = nonzero
                .iter()
                .copied()
                .max_by_key(|&k| (mapped[keep[k]][axis].abs(), Reverse(k)))
                .unwrap();
            keep.remove(drop);
        }
        (keep, collapsed)
    }

    /// Small deterministic generator for property tests.
    fn lcg(state: &mut u64) -> i64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 33) as i64
    }

    #[test]
    fn transformed_event_keeps_first_duplicate_and_reduces_to_fit() {
        let mut event = Event::with_capacity(2, 3);
        event.push(5.0, true, [0, 1], 1.0);
        event.push(9.0, false, [0, 2], 2.0);
        event.push(12.0, false, [10, 0], 10.0);
        let collapsed = transform(
            &mut event,
            array![[1.0, 0.0], [0.0, 0.1]].view(),
            array![4_i64, 4_i64].view(),
        );
        assert_eq!(collapsed, 1);
        assert_eq!(rows(&event), vec![vec![0, 0]]);
        assert_eq!(event.values, vec![5.0]);
        assert_eq!(event.conditioned, vec![true]);
        assert_eq!(event.lag_norms, vec![1.0]);
    }

    #[test]
    fn strict_window_reports_fallback_even_when_no_prefix_fits() {
        let lags = event(&[&[10]]);
        let (bounds, strict_fallback) = window_bounds(&lags, array![4_i64].view(), false);
        assert!(bounds.is_none());
        assert!(strict_fallback);

        let (bounds, strict_fallback) = window_bounds(&lags, array![4_i64].view(), true);
        assert!(bounds.is_none());
        assert!(!strict_fallback);

        let empty = event(&[]);
        let (bounds, strict_fallback) = window_bounds(&empty, array![4_i64].view(), false);
        assert_eq!(bounds, Some((vec![0], vec![3], 0)));
        assert!(!strict_fallback);
    }

    #[test]
    fn window_prefix_matches_longest_to_shortest_search() {
        let mut state = 7_u64;
        for case in 0..4000 {
            let dim = 1 + case % 3;
            let shape: Vec<i64> = (0..dim).map(|_| 1 + lcg(&mut state) % 6).collect();
            let count = (lcg(&mut state) % 7) as usize;
            let lags: Vec<Vec<i64>> = (0..count)
                .map(|_| (0..dim).map(|_| lcg(&mut state) % 9 - 4).collect())
                .collect();
            let refs: Vec<&[i64]> = lags.iter().map(Vec::as_slice).collect();
            let partial = case % 2 == 0;
            let shape_view = Array1::from(shape.clone());
            let got = if refs.is_empty() {
                window_bounds(&Event::with_capacity(dim, 0), shape_view.view(), partial)
            } else {
                window_bounds(&event(&refs), shape_view.view(), partial)
            };
            assert_eq!(
                got,
                oracle_window(&lags, &shape, partial),
                "{lags:?} {shape:?}"
            );
        }
    }

    #[test]
    fn transform_reduction_matches_previous_algorithm() {
        let mut state = 11_u64;
        for case in 0..3000 {
            let dim = 1 + case % 3;
            let shape: Vec<i64> = (0..dim).map(|_| 1 + lcg(&mut state) % 5).collect();
            let count = 1 + (lcg(&mut state) % 9) as usize;
            let mut lags: Vec<Vec<i64>> = (0..count)
                .map(|_| (0..dim).map(|_| lcg(&mut state) % 11 - 5).collect())
                .collect();
            if case % 4 == 0 {
                lags[0] = vec![0; dim];
            }
            // Halves and quarter steps exercise ties-to-even and collapse.
            let matrix =
                Array2::from_shape_fn((dim, dim), |_| (lcg(&mut state) % 9 - 4) as f64 * 0.25);
            let refs: Vec<&[i64]> = lags.iter().map(Vec::as_slice).collect();
            let mut got = event(&refs);
            let collapsed = transform(&mut got, matrix.view(), Array1::from(shape.clone()).view());
            let (keep, expected_collapsed) = oracle_transform(&lags, &matrix, &shape);
            assert_eq!(collapsed, expected_collapsed);
            let source = event(&refs);
            assert_eq!(
                got.values,
                keep.iter().map(|&k| source.values[k]).collect::<Vec<_>>()
            );
            assert_eq!(
                got.conditioned,
                keep.iter()
                    .map(|&k| source.conditioned[k])
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                got.lag_norms,
                keep.iter()
                    .map(|&k| source.lag_norms[k])
                    .collect::<Vec<_>>()
            );
            let mapped: Vec<Vec<i64>> = keep
                .iter()
                .map(|&k| {
                    (0..dim)
                        .map(|o| {
                            (0..dim)
                                .map(|i| lags[k][i] as f64 * matrix[(o, i)])
                                .sum::<f64>()
                                .round_ties_even() as i64
                        })
                        .collect()
                })
                .collect();
            assert_eq!(rows(&got), mapped);
        }
    }

    #[test]
    fn compute_node_weights_handles_overflow_and_underflow() {
        // F1: a large finite cond_weight overflows the raw sum; the two hard
        // nodes must still normalize to 0.5 each, not a uniform third.
        let over = weights(&[1.0, 1.0, 1.0], &[true, true, false], 0.0, 1e308);
        assert!((over[0] - 0.5).abs() < 1e-9);
        assert!((over[1] - 0.5).abs() < 1e-9);
        assert!(over[2] > 0.0 && over[2] < 1e-300);
        // A large distance_power underflows the far node to 0; the near node
        // must keep weight 1, not collapse the whole event to zero.
        let under = weights(&[2.0, 3.0], &[false, false], 2048.0, 1.0);
        assert_eq!(under, vec![1.0, 0.0]);
        // Ordinary inputs stay on the direct path and sum to one.
        let ordinary = weights(&[1.0, 2.0], &[false, false], 1.0, 1.0);
        assert!((ordinary.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        // Intentional all-conditioning zero-weight event stays all-zero.
        let zeroed = weights(&[0.0, 1.0], &[true, true], 0.0, 0.0);
        assert_eq!(zeroed, vec![0.0, 0.0]);
    }

    #[test]
    fn variation_retrieval_applies_mean_shift() {
        let mut fields = array![[5.0, f64::NAN]];
        simulate_engine(
            &PassInputs {
                training: TrainingImages {
                    rows: array![[10.0, 11.0, 20.0, 21.0]].view(),
                    shape: array![4_usize].view(),
                    ranges: array![11.0].view(),
                    zones: None,
                },
                grid: Grid {
                    conditioned: array![[1_u8, 0]].view(),
                    shape: array![2_usize].view(),
                    active_mask: None,
                },
                path: PathInputs {
                    coords: array![[1_i64]].view(),
                    lag_matrices: None,
                    u_start: array![0.0].view(),
                    u_fallback: array![[0.0]].view(),
                    domain: array![0_i64].view(),
                },
                offsets: array![[-1_i64], [1_i64]].view(),
                variables: Variables {
                    configs: &[VariableConfig {
                        n_neighbors: 1,
                        max_radius: None,
                        weight: 1.0,
                        metric: Metric::Variation { p: 2.0 },
                        distance_power: 0.0,
                        cond_weight: 1.0,
                    }],
                    penalty: Array1::<f64>::zeros(0).view(),
                },
                search: SearchParams {
                    threshold: 1.0,
                    scan_fraction: 1.0,
                    random_scan: false,
                    partial_boundary: false,
                    num_threads: Some(1),
                },
            },
            fields.view_mut(),
        )
        .expect("valid variation fixture");
        assert_eq!(fields[(0, 1)], 6.0);
    }

    #[test]
    fn zero_weight_masked_event_does_not_block_the_search() {
        // Variable 0 has a NaN in its TI (masked) and only a hard neighbour
        // with cond_weight 0, so its event weights are all zero. Variable 1
        // matches only at base 3; the search must find it, not fall back.
        let mut fields = array![[0.0, f64::NAN], [0.0, f64::NAN]];
        let config = |cond_weight| VariableConfig {
            n_neighbors: 1,
            max_radius: None,
            weight: 1.0,
            metric: Metric::Categorical,
            distance_power: 0.0,
            cond_weight,
        };
        simulate_engine(
            &PassInputs {
                training: TrainingImages {
                    rows: array![[f64::NAN, 2.0, 3.0, 4.0], [1.0, 1.0, 0.0, 5.0]].view(),
                    shape: array![4_usize].view(),
                    ranges: array![1.0, 1.0].view(),
                    zones: None,
                },
                grid: Grid {
                    conditioned: array![[1_u8, 0], [1, 0]].view(),
                    shape: array![2_usize].view(),
                    active_mask: None,
                },
                path: PathInputs {
                    coords: array![[1_i64]].view(),
                    lag_matrices: None,
                    u_start: array![0.0].view(),
                    u_fallback: array![[0.0]].view(),
                    domain: array![0_i64].view(),
                },
                offsets: array![[-1_i64], [1_i64]].view(),
                variables: Variables {
                    configs: &[config(0.0), config(1.0)],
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
        )
        .expect("valid masked fixture");
        assert_eq!(fields.column(1).to_vec(), vec![4.0, 5.0]);
    }
}
