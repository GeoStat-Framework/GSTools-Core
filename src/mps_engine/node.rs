use super::input::{Domain, PassInputs};
use super::schedule::CachedNode;
use super::{c_strides, flat_index, flat_index_iter, PassMode};
use crate::mps::scan_node;
use ndarray::{Array1, ArrayView1, ArrayView2};

struct Event {
    values: Vec<f64>,
    conditioned: Vec<bool>,
    lags: Vec<Vec<i64>>,
    lag_norms: Vec<f64>,
}

impl Event {
    fn len(&self) -> usize {
        self.values.len()
    }

    fn truncate(&mut self, keep: usize) {
        self.values.truncate(keep);
        self.conditioned.truncate(keep);
        self.lags.truncate(keep);
        self.lag_norms.truncate(keep);
    }
}

pub(super) struct NodeResult {
    pub(super) flat: usize,
    pub(super) values: Vec<(usize, f64)>,
    pub(super) strict_fallback_count: usize,
    pub(super) collapsed_lag_count: usize,
}

type WindowBounds = Option<(Vec<i64>, Vec<i64>, usize)>;

fn compute_node_weights(
    lag_norms: &[f64],
    conditioned: &[bool],
    distance_power: f64,
    cond_weight: f64,
) -> Vec<f64> {
    let mut weights = vec![1.0_f64; lag_norms.len()];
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
        for weight in &mut weights {
            *weight /= total;
        }
        return weights;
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
        return weights;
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
    for weight in &mut weights {
        *weight /= total;
    }
    weights
}

fn bounds_for_prefix(
    lags: &[Vec<i64>],
    keep: usize,
    ti_shape: ArrayView1<'_, i64>,
) -> Option<(Vec<i64>, Vec<i64>)> {
    let dim = ti_shape.len();
    let nonzero: Vec<&Vec<i64>> = lags[..keep]
        .iter()
        .filter(|lag| lag.iter().any(|&component| component != 0))
        .collect();
    if nonzero.is_empty() {
        return Some((
            vec![0_i64; dim],
            ti_shape.iter().map(|&size| size - 1).collect(),
        ));
    }
    let mut lo = vec![0_i64; dim];
    let mut hi: Vec<i64> = ti_shape.iter().map(|&size| size - 1).collect();
    for axis in 0..dim {
        let min_lag = nonzero.iter().map(|lag| lag[axis]).min().unwrap_or(0);
        let max_lag = nonzero.iter().map(|lag| lag[axis]).max().unwrap_or(0);
        lo[axis] = 0_i64.max(-min_lag);
        hi[axis] = (ti_shape[axis] - 1).min(ti_shape[axis] - 1 - max_lag);
    }
    lo.iter()
        .zip(hi.iter())
        .all(|(&lower, &upper)| lower <= upper)
        .then_some((lo, hi))
}

fn window_bounds(
    lags: &[Vec<i64>],
    ti_shape: ArrayView1<'_, i64>,
    partial_boundary: bool,
) -> (WindowBounds, bool) {
    if let Some((lo, hi)) = bounds_for_prefix(lags, lags.len(), ti_shape) {
        return (Some((lo, hi, lags.len())), false);
    }
    let strict_fallback = !partial_boundary;
    for keep in (1..lags.len()).rev() {
        if let Some((lo, hi)) = bounds_for_prefix(lags, keep, ti_shape) {
            return (Some((lo, hi, keep)), strict_fallback);
        }
    }
    (None, strict_fallback)
}

fn transform_and_reduce_event(
    event: &mut Event,
    matrix: ArrayView2<'_, f64>,
    ti_shape: ArrayView1<'_, i64>,
) -> usize {
    let mut transformed = Vec::with_capacity(event.len());
    for lag in &event.lags {
        let mut mapped = vec![0_i64; lag.len()];
        for output_axis in 0..lag.len() {
            let value: f64 = (0..lag.len())
                .map(|input_axis| lag[input_axis] as f64 * matrix[(output_axis, input_axis)])
                .sum();
            mapped[output_axis] = value.round_ties_even() as i64;
        }
        transformed.push(mapped);
    }

    let mut keep = Vec::with_capacity(transformed.len());
    for index in 0..transformed.len() {
        if !keep
            .iter()
            .any(|&prior| transformed[prior] == transformed[index])
        {
            keep.push(index);
        }
    }
    let collapsed = transformed.len() - keep.len();
    if collapsed > 0 {
        event.values = keep.iter().map(|&index| event.values[index]).collect();
        event.conditioned = keep.iter().map(|&index| event.conditioned[index]).collect();
        event.lag_norms = keep.iter().map(|&index| event.lag_norms[index]).collect();
        transformed = keep
            .iter()
            .map(|&index| transformed[index].clone())
            .collect();
    }
    event.lags = transformed;

    loop {
        let nonzero: Vec<usize> = event
            .lags
            .iter()
            .enumerate()
            .filter_map(|(index, lag)| lag.iter().any(|&component| component != 0).then_some(index))
            .collect();
        if nonzero.is_empty() {
            break;
        }
        let mut over = vec![0_i64; ti_shape.len()];
        for axis in 0..ti_shape.len() {
            let min_lag = nonzero
                .iter()
                .map(|&index| event.lags[index][axis])
                .min()
                .unwrap_or(0)
                .min(0);
            let max_lag = nonzero
                .iter()
                .map(|&index| event.lags[index][axis])
                .max()
                .unwrap_or(0)
                .max(0);
            over[axis] = max_lag - min_lag - (ti_shape[axis] - 1);
        }
        if over.iter().all(|&amount| amount <= 0) {
            break;
        }
        let axis = over
            .iter()
            .enumerate()
            .max_by_key(|&(index, &amount)| (amount, std::cmp::Reverse(index)))
            .map(|(index, _)| index)
            .unwrap_or(0);
        let drop = nonzero
            .iter()
            .copied()
            .max_by_key(|&index| (event.lags[index][axis].abs(), std::cmp::Reverse(index)))
            .unwrap_or(0);
        event.values.remove(drop);
        event.conditioned.remove(drop);
        event.lags.remove(drop);
        event.lag_norms.remove(drop);
    }
    collapsed
}

fn fallback_flat(
    node: usize,
    u_fallback: ArrayView2<'_, f64>,
    ti_shape: ArrayView1<'_, i64>,
    ti_strides: &[i64],
    finite_all: &[usize],
    ti_has_nan: bool,
) -> usize {
    if ti_has_nan {
        let index = (u_fallback[(node, 0)] * finite_all.len() as f64) as usize;
        finite_all[index]
    } else {
        let coords: Vec<i64> = (0..ti_shape.len())
            .map(|axis| (u_fallback[(node, axis)] * ti_shape[axis] as f64) as i64)
            .collect();
        flat_index(&coords, ti_strides)
    }
}

#[allow(clippy::too_many_arguments)]
fn fallback_result(
    node: usize,
    node_flat: usize,
    targets: &[usize],
    ti: ArrayView2<'_, f64>,
    u_fallback: ArrayView2<'_, f64>,
    ti_shape: ArrayView1<'_, i64>,
    ti_strides: &[i64],
    finite_all: &[usize],
    ti_has_nan: bool,
    strict_fallback_count: usize,
    collapsed_lag_count: usize,
) -> NodeResult {
    let source = fallback_flat(
        node, u_fallback, ti_shape, ti_strides, finite_all, ti_has_nan,
    );
    NodeResult {
        flat: node_flat,
        values: targets
            .iter()
            .map(|&variable| (variable, ti[(variable, source)]))
            .collect(),
        strict_fallback_count,
        collapsed_lag_count,
    }
}

pub(super) fn simulate_node(
    node: usize,
    cached: &CachedNode,
    fields: ArrayView2<'_, f64>,
    inputs: &PassInputs<'_>,
    domain: &Domain<'_>,
    mode: PassMode,
) -> NodeResult {
    let PassInputs {
        sim_shape,
        path,
        lag_matrices,
        u_start,
        u_fallback,
        conditioned,
        variable_weights,
        metric_kinds,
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
        ..
    } = *inputs;
    let ti = domain.ti;
    let ti_shape = domain.shape;
    let d_max = domain.d_max;
    let has_nan = domain.has_nan.view();
    let cleanup = mode.is_cleanup();
    let ti_strides = c_strides(ti_shape);
    let sim_strides = c_strides(sim_shape);
    let node_coords = path.row(node);
    let node_flat = flat_index_iter(node_coords.iter().copied(), &sim_strides);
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
    let targets: Vec<usize> = (0..fields.nrows()).filter(|&v| is_target(v)).collect();

    let fallback = |strict_count, collapsed_count| {
        fallback_result(
            node,
            node_flat,
            &targets,
            ti,
            u_fallback,
            ti_shape,
            &ti_strides,
            &domain.finite_all,
            domain.ti_has_nan,
            strict_count,
            collapsed_count,
        )
    };

    let mut events = Vec::with_capacity(fields.nrows());
    let mut collapsed_lag_count = 0_usize;
    for variable in 0..fields.nrows() {
        // Zero-weight variables are excluded before search geometry.
        // An empty event places no constraint on the TI-window
        // intersection and is never scored, so an ignored variable cannot
        // discard a valid positive-weight match. Its centre is still pasted
        // from the chosen anchor (targets are independent of weight).
        if variable_weights[variable] == 0.0 {
            events.push(Event {
                values: Vec::new(),
                conditioned: Vec::new(),
                lags: Vec::new(),
                lag_norms: Vec::new(),
            });
            continue;
        }
        let collocated = !is_target(variable);
        let capacity = cached.by_variable[variable].len() + usize::from(collocated);
        let mut event = Event {
            values: Vec::with_capacity(capacity),
            conditioned: Vec::with_capacity(capacity),
            lags: Vec::with_capacity(capacity),
            lag_norms: Vec::with_capacity(capacity),
        };
        if collocated {
            event.values.push(fields[(variable, node_flat)]);
            event
                .conditioned
                .push(conditioned[(variable, node_flat)] != 0);
            event.lags.push(vec![0_i64; sim_shape.len()]);
            event.lag_norms.push(0.0);
        }
        for neighbor in &cached.by_variable[variable] {
            event.values.push(fields[(variable, neighbor.flat)]);
            event
                .conditioned
                .push(conditioned[(variable, neighbor.flat)] != 0);
            event.lags.push(neighbor.lag.clone());
            event.lag_norms.push(
                neighbor
                    .lag
                    .iter()
                    .map(|&component| (component as f64) * (component as f64))
                    .sum::<f64>()
                    .sqrt(),
            );
        }
        if !lag_matrices.is_empty() {
            collapsed_lag_count += transform_and_reduce_event(
                &mut event,
                lag_matrices.slice(ndarray::s![node, .., ..]),
                ti_shape,
            );
        }
        events.push(event);
    }

    if events.iter().all(|event| event.len() == 0) {
        return fallback(0, collapsed_lag_count);
    }

    let mut win_lo = vec![0_i64; ti_shape.len()];
    let mut win_hi: Vec<i64> = ti_shape.iter().map(|&size| size - 1).collect();
    let mut strict_fallback_count = 0_usize;
    for event in &mut events {
        let (bounds, strict_fallback) = window_bounds(&event.lags, ti_shape, partial_boundary);
        if strict_fallback {
            strict_fallback_count += 1;
        }
        let Some((lo, hi, keep)) = bounds else {
            return fallback(strict_fallback_count, collapsed_lag_count);
        };
        event.truncate(keep);
        for axis in 0..ti_shape.len() {
            win_lo[axis] = win_lo[axis].max(lo[axis]);
            win_hi[axis] = win_hi[axis].min(hi[axis]);
        }
    }
    if win_lo.iter().zip(win_hi.iter()).any(|(&lo, &hi)| lo > hi) {
        return fallback(strict_fallback_count, collapsed_lag_count);
    }

    let active: Vec<usize> = (0..events.len())
        .filter(|&variable| events[variable].len() > 0)
        .collect();
    let mut event_offsets = Vec::with_capacity(active.len() + 1);
    let mut de_sim = Vec::new();
    let mut lag_flat = Vec::new();
    let mut node_weights = Vec::new();
    event_offsets.push(0_i64);
    for &variable in &active {
        let event = &events[variable];
        de_sim.extend_from_slice(&event.values);
        lag_flat.extend(event.lags.iter().map(|lag| {
            lag.iter()
                .zip(ti_strides.iter())
                .map(|(&component, &stride)| component * stride)
                .sum::<i64>()
        }));
        node_weights.extend(compute_node_weights(
            &event.lag_norms,
            &event.conditioned,
            distance_power[variable],
            cond_weight[variable],
        ));
        event_offsets.push(de_sim.len() as i64);
    }

    let win_shape: Vec<i64> = win_lo
        .iter()
        .zip(win_hi.iter())
        .map(|(&lo, &hi)| hi - lo + 1)
        .collect();
    let win_size = win_shape.iter().product::<i64>() as usize;
    let ti_size = ti_shape.iter().product::<i64>() as usize;
    let max_scan = 1_usize.max(win_size.min((scan_fraction * ti_size as f64) as usize));
    let start = (u_start[node] * win_size as f64) as usize;
    // Node-local random-scan seed (reference derives the same from u_start_i).
    let scan_seed = (u_start[node] * 9007199254740992.0) as u64; // 2^53

    let active_rows = Array1::from_iter(active.iter().map(|&value| value as i64));
    let active_variable_weights =
        Array1::from_iter(active.iter().map(|&value| variable_weights[value]));
    let active_metrics = Array1::from_iter(active.iter().map(|&value| metric_kinds[value]));
    let active_has_nan = Array1::from_iter(active.iter().map(|&value| has_nan[value]));
    let active_d_max = Array1::from_iter(active.iter().map(|&value| d_max[value]));
    let active_p_norm = Array1::from_iter(active.iter().map(|&value| p_norm[value]));
    let active_penalty_offsets =
        Array1::from_iter(active.iter().map(|&value| penalty_offsets[value]));
    let active_penalty_ncat = Array1::from_iter(active.iter().map(|&value| penalty_ncat[value]));
    let target_rows = Array1::from_iter(targets.iter().map(|&value| value as i64));

    let anchor = scan_node(
        Array1::from_vec(win_lo).view(),
        Array1::from_vec(win_shape).view(),
        start,
        max_scan,
        threshold,
        ti,
        Array1::from_vec(ti_strides.clone()).view(),
        active_rows.view(),
        Array1::from_vec(event_offsets).view(),
        Array1::from_vec(de_sim).view(),
        Array1::from_vec(lag_flat).view(),
        Array1::from_vec(node_weights).view(),
        active_variable_weights.view(),
        active_metrics.view(),
        active_has_nan.view(),
        active_d_max.view(),
        active_p_norm.view(),
        random_scan,
        scan_seed,
        penalty_flat,
        active_penalty_offsets.view(),
        active_penalty_ncat.view(),
        target_rows.view(),
        domain.ti_has_nan,
    );
    let Some(anchor) = anchor else {
        return fallback(strict_fallback_count, collapsed_lag_count);
    };
    let anchor_flat = flat_index(anchor.as_slice().expect("contiguous anchor"), &ti_strides);

    let values = targets
        .iter()
        .map(|&variable| {
            let center = ti[(variable, anchor_flat)];
            if metric_kinds[variable] != 2 || events[variable].len() == 0 {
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
            for (index, lag) in event.lags.iter().enumerate() {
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

    NodeResult {
        flat: node_flat,
        values,
        strict_fallback_count,
        collapsed_lag_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mps_engine::simulate_engine;
    use ndarray::{array, Array2, Array3};

    #[test]
    fn transformed_event_keeps_first_duplicate_and_reduces_to_fit() {
        let mut event = Event {
            values: vec![5.0, 9.0, 12.0],
            conditioned: vec![true, false, false],
            lags: vec![vec![0, 1], vec![0, 2], vec![10, 0]],
            lag_norms: vec![1.0, 2.0, 10.0],
        };
        let collapsed = transform_and_reduce_event(
            &mut event,
            array![[1.0, 0.0], [0.0, 0.1]].view(),
            array![4_i64, 4_i64].view(),
        );
        assert_eq!(collapsed, 1);
        assert_eq!(event.lags, vec![vec![0, 0]]);
        assert_eq!(event.values, vec![5.0]);
        assert_eq!(event.conditioned, vec![true]);
    }

    #[test]
    fn strict_window_reports_fallback_even_when_no_prefix_fits() {
        let lags = vec![vec![10_i64]];
        let (bounds, strict_fallback) = window_bounds(&lags, array![4_i64].view(), false);
        assert!(bounds.is_none());
        assert!(strict_fallback);

        let (bounds, strict_fallback) = window_bounds(&lags, array![4_i64].view(), true);
        assert!(bounds.is_none());
        assert!(!strict_fallback);
    }

    #[allow(clippy::too_many_arguments)]
    #[test]
    fn compute_node_weights_handles_overflow_and_underflow() {
        // F1: a large finite cond_weight overflows the raw sum; the two hard
        // nodes must still normalize to 0.5 each, not a uniform third.
        let over = compute_node_weights(&[1.0, 1.0, 1.0], &[true, true, false], 0.0, 1e308);
        assert!((over[0] - 0.5).abs() < 1e-9);
        assert!((over[1] - 0.5).abs() < 1e-9);
        assert!(over[2] > 0.0 && over[2] < 1e-300);
        // A large distance_power underflows the far node to 0; the near node
        // must keep weight 1, not collapse the whole event to zero.
        let under = compute_node_weights(&[2.0, 3.0], &[false, false], 2048.0, 1.0);
        assert_eq!(under, vec![1.0, 0.0]);
        // Ordinary inputs stay on the direct path and sum to one.
        let ordinary = compute_node_weights(&[1.0, 2.0], &[false, false], 1.0, 1.0);
        assert!((ordinary.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        // Intentional all-conditioning zero-weight event stays all-zero.
        let zeroed = compute_node_weights(&[0.0, 1.0], &[true, true], 0.0, 0.0);
        assert_eq!(zeroed, vec![0.0, 0.0]);
    }

    #[test]
    fn variation_retrieval_applies_mean_shift() {
        let output = simulate_engine(
            array![[10.0, 11.0, 20.0, 21.0]].view(),
            array![4_i64].view(),
            array![[5.0, f64::NAN]].view(),
            array![[1_u8, 0]].view(),
            array![2_i64].view(),
            array![[1_i64]].view(),
            Array3::<f64>::zeros((0, 1, 1)).view(),
            array![0.0].view(),
            array![[0.0]].view(),
            array![[-1_i64], [1_i64]].view(),
            array![1_i64].view(),
            array![f64::NAN].view(),
            array![1.0].view(),
            array![2_i64].view(),
            array![0_u8].view(),
            array![11.0].view(),
            array![2.0].view(),
            Array1::<f64>::zeros(0).view(),
            array![0_i64].view(),
            array![0_i64].view(),
            1.0,
            1.0,
            false,
            array![0.0].view(),
            array![1.0].view(),
            false,
            1,
            Array2::<f64>::zeros((1, 0)).view(),
            array![0_i64].view(),
            Array2::<i64>::zeros((0, 1)).view(),
            Array2::<f64>::zeros((0, 1)).view(),
            array![0_i64].view(),
            None,
        )
        .expect("valid variation fixture");
        assert_eq!(output.fields[(0, 1)], 6.0);
    }
}
