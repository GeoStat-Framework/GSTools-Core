use super::scan::{contiguous_slice, normalize, Metric};
use super::validation::validate_block_inputs;
use super::MpsError;
use ndarray::{Array1, ArrayView1};
use std::ops::Index;

#[derive(Clone, Copy)]
pub(crate) enum TiRow<'a> {
    Contiguous(&'a [f64]),
    Strided(ArrayView1<'a, f64>),
}

impl<'a> TiRow<'a> {
    pub(crate) fn new(view: ArrayView1<'a, f64>) -> Self {
        match view.to_slice() {
            Some(data) => Self::Contiguous(data),
            None => Self::Strided(view),
        }
    }
}

// Select the layout before evaluating lags. Both instantiations use the
// same scoring code and checked indexing.
macro_rules! with_ti_row {
    ($ti:expr, $row:ident, $body:expr) => {
        match $ti {
            TiRow::Contiguous($row) => $body,
            TiRow::Strided(ref $row) => $body,
        }
    };
}
pub(super) use with_ti_row;

/// One variable's data event: observed values, flat TI lags and node weights.
#[derive(Clone, Copy)]
pub(crate) struct EventView<'a> {
    pub(crate) values: &'a [f64],
    pub(crate) lags: &'a [i64],
    pub(crate) weights: &'a [f64],
}

/// Fold `term(weight, event value, TI value)` over an event in lag order.
///
/// Returns the summed terms and the summed weights. With `MASKED`, positions
/// whose TI value is NaN are skipped.
#[inline(always)]
fn fold_terms<const MASKED: bool>(
    base: i64,
    event: EventView<'_>,
    ti: &(impl Index<usize, Output = f64> + ?Sized),
    term: impl Fn(f64, f64, f64) -> f64,
) -> (f64, f64) {
    event
        .values
        .iter()
        .zip(event.lags.iter())
        .zip(event.weights.iter())
        .fold(
            (0.0_f64, 0.0_f64),
            |(aggregate, weight_sum), ((&value, &lag), &weight)| {
                let ti_value = ti[(base + lag) as usize];
                if MASKED && ti_value.is_nan() {
                    (aggregate, weight_sum)
                } else {
                    (
                        aggregate + term(weight, value, ti_value),
                        weight_sum + weight,
                    )
                }
            },
        )
}

/// Rejection test of the scan, applied while one variable is scored.
///
/// The candidate is ruled out once the combined lower bound
/// `normalize(prior + weight * root(aggregate))` is finite and reaches
/// `bound`. The kernels that use it add nonnegative terms in lag order, so a
/// partial aggregate never exceeds the complete one, and both roots used
/// (identity and the correctly rounded `sqrt`) are monotone.
#[derive(Clone, Copy)]
pub(super) struct Cutoff {
    pub(super) prior: f64,
    pub(super) weight: f64,
    pub(super) total: f64,
    pub(super) bound: f64,
}

impl Cutoff {
    /// A cutoff that never rejects.
    #[cfg(test)]
    pub(super) const NONE: Self = Self {
        prior: 0.0,
        weight: 1.0,
        total: 1.0,
        bound: f64::INFINITY,
    };

    #[inline(always)]
    pub(super) fn rejects(&self, distance: f64) -> bool {
        let lower = normalize(self.prior + self.weight * distance, self.total);
        lower.is_finite() && lower >= self.bound
    }

    /// Aggregate below which [`Cutoff::rejects`] cannot hold, with a wide
    /// margin for rounding. It only decides when the exact test is evaluated.
    #[inline(always)]
    fn hint(&self, squared: bool) -> f64 {
        let target = if self.total > 0.0 && self.total < 1.0 {
            self.bound * self.total
        } else {
            self.bound
        };
        let mut cut = (target - self.prior) / self.weight;
        if squared {
            cut = cut.max(0.0) * cut.max(0.0);
        }
        if cut.is_finite() {
            cut - cut.abs() * 1e-6
        } else if cut < 0.0 {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        }
    }
}

/// [`fold_terms`] without a mask, stopping once `cutoff` rejects the
/// candidate. Returns the summed terms, or `None` for a rejected candidate.
/// With `SQRT` the distance tested is the root of the partial sum.
#[inline(always)]
fn fold_terms_pruned<const SQRT: bool>(
    base: i64,
    event: EventView<'_>,
    ti: &(impl Index<usize, Output = f64> + ?Sized),
    cutoff: &Cutoff,
    term: impl Fn(f64, f64, f64) -> f64,
) -> Option<f64> {
    let hint = cutoff.hint(SQRT);
    let mut aggregate = 0.0_f64;
    for ((&value, &lag), &weight) in event
        .values
        .iter()
        .zip(event.lags.iter())
        .zip(event.weights.iter())
    {
        aggregate += term(weight, value, ti[(base + lag) as usize]);
        if aggregate >= hint && cutoff.rejects(if SQRT { aggregate.sqrt() } else { aggregate }) {
            return None;
        }
    }
    Some(aggregate)
}

/// Unmasked categorical, penalty, L1 or L2 distance with in-variable
/// rejection, or `None` when this metric is always scored in full.
#[inline(always)]
pub(super) fn pruned_candidate_distance(
    base: i64,
    event: EventView<'_>,
    ti: &(impl Index<usize, Output = f64> + ?Sized),
    metric: Metric,
    d_max: f64,
    penalty: &[f64],
    cutoff: &Cutoff,
) -> Option<Option<f64>> {
    Some(match metric {
        Metric::Categorical => {
            fold_terms_pruned::<false>(
                base,
                event,
                ti,
                cutoff,
                |w, s, t| {
                    if s != t {
                        w
                    } else {
                        0.0
                    }
                },
            )
        }
        Metric::CategoricalPenalty { offset, ncat } => {
            fold_terms_pruned::<false>(base, event, ti, cutoff, |w, s, t| {
                w * penalty_cost(penalty, offset, ncat, s, t)
            })
        }
        Metric::Lp { p: 1.0 } => {
            fold_terms_pruned::<false>(base, event, ti, cutoff, |w, s, t| w * (s - t).abs() / d_max)
        }
        Metric::Lp { p: 2.0 } => fold_terms_pruned::<true>(base, event, ti, cutoff, |w, s, t| {
            let diff = (s - t) / d_max;
            w * diff * diff
        })
        .map(f64::sqrt),
        _ => return None,
    })
}

/// Weighted categorical mismatch for one candidate.
///
/// $$
/// d = \sum_i w_i \, [s_i \ne t_i].
/// $$
/// The masked form skips missing TI values and divides by the surviving
/// weight; a candidate without support is $+\infty$.
#[inline]
pub(super) fn categorical_candidate_distance(
    base: i64,
    event: EventView<'_>,
    ti: &(impl Index<usize, Output = f64> + ?Sized),
    masked: bool,
) -> f64 {
    let mismatch = |weight, value, ti_value| if value != ti_value { weight } else { 0.0 };
    if !masked {
        return fold_terms::<false>(base, event, ti, mismatch).0;
    }
    let (mismatch, weight_sum) = fold_terms::<true>(base, event, ti, mismatch);
    if weight_sum > 0.0 {
        mismatch / weight_sum
    } else {
        f64::INFINITY
    }
}

/// Penalty cost $T_{s,t}$ for one flattened `ncat x ncat` matrix.
///
/// Codes are read from `f64` values. A negative, out-of-range or non-integer
/// code costs `1.0`, a full mismatch, as under the plain categorical metric.
#[inline]
fn penalty_cost(penalty: &[f64], offset: usize, ncat: usize, sim_val: f64, ti_val: f64) -> f64 {
    let sim_code = sim_val as usize;
    let ti_code = ti_val as usize;
    if sim_val < 0.0
        || ti_val < 0.0
        || sim_val.fract() != 0.0
        || ti_val.fract() != 0.0
        || sim_code >= ncat
        || ti_code >= ncat
    {
        return 1.0;
    }
    penalty[offset + sim_code * ncat + ti_code]
}

/// Weighted categorical **penalty** distance for one candidate.
///
/// Like [`categorical_candidate_distance`] but replaces the 0/1 mismatch with
/// the asymmetric cost $T_{s_i,t_i}$ (zero diagonal, off-diagonal in
/// $[0, 1]$). `penalty` holds the variable's flattened `ncat x ncat` matrix
/// at `offset`.
#[inline]
pub(super) fn categorical_penalty_candidate_distance(
    base: i64,
    event: EventView<'_>,
    ti: &(impl Index<usize, Output = f64> + ?Sized),
    penalty: &[f64],
    offset: usize,
    ncat: usize,
    masked: bool,
) -> f64 {
    let cost = |weight: f64, value, ti_value| {
        weight * penalty_cost(penalty, offset, ncat, value, ti_value)
    };
    if !masked {
        return fold_terms::<false>(base, event, ti, cost).0;
    }
    let (cost, weight_sum) = fold_terms::<true>(base, event, ti, cost);
    if weight_sum > 0.0 {
        cost / weight_sum
    } else {
        f64::INFINITY
    }
}

/// Root of a summed Lp aggregate, specialized for `p = 1` and `p = 2`.
#[inline(always)]
fn lp_root(aggregate: f64, p: f64) -> f64 {
    if p == 1.0 {
        aggregate
    } else if p == 2.0 {
        aggregate.sqrt()
    } else {
        aggregate.powf(p.recip())
    }
}

#[inline(always)]
fn continuous_with<const MASKED: bool>(
    base: i64,
    event: EventView<'_>,
    ti: &(impl Index<usize, Output = f64> + ?Sized),
    p: f64,
    term: impl Fn(f64, f64, f64) -> f64,
) -> f64 {
    let (aggregate, weight_sum) = fold_terms::<MASKED>(base, event, ti, term);
    if MASKED {
        // Validated weights are finite and nonnegative, so a subset sum is
        // either positive or a candidate without support.
        if weight_sum <= 0.0 {
            return f64::INFINITY;
        }
        lp_root(aggregate / weight_sum, p)
    } else {
        lp_root(aggregate, p)
    }
}

/// Normalized weighted Lp distance for one candidate.
///
/// $$
/// d = \left[\sum_i w_i \left|\frac{s_i-t_i}{d_{\max}}\right|^p\right]^{1/p}.
/// $$
/// The masked form skips missing TI values and divides by the surviving
/// weight before the root; a candidate without support is $+\infty$.
/// `p = 1` and `p = 2` avoid `powf` with their own operation order.
#[inline]
pub(super) fn continuous_candidate_distance(
    base: i64,
    event: EventView<'_>,
    ti: &(impl Index<usize, Output = f64> + ?Sized),
    d_max: f64,
    p: f64,
    masked: bool,
) -> f64 {
    let l1 = |weight: f64, value: f64, ti_value: f64| weight * (value - ti_value).abs() / d_max;
    let l2 = |weight: f64, value: f64, ti_value: f64| {
        let diff = (value - ti_value) / d_max;
        weight * diff * diff
    };
    let lp = |weight: f64, value: f64, ti_value: f64| {
        let diff = (value - ti_value).abs() / d_max;
        weight * diff.powf(p)
    };
    match (masked, p) {
        (false, p) if p == 1.0 => continuous_with::<false>(base, event, ti, p, l1),
        (false, p) if p == 2.0 => continuous_with::<false>(base, event, ti, p, l2),
        (false, p) => continuous_with::<false>(base, event, ti, p, lp),
        (true, p) if p == 1.0 => continuous_with::<true>(base, event, ti, p, l1),
        (true, p) if p == 2.0 => continuous_with::<true>(base, event, ti, p, l2),
        (true, p) => continuous_with::<true>(base, event, ti, p, lp),
    }
}

#[inline(always)]
fn variation_with<const MASKED: bool>(
    base: i64,
    event: EventView<'_>,
    ti: &(impl Index<usize, Output = f64> + ?Sized),
    d_max: f64,
    p: f64,
    contribution: impl Fn(f64) -> f64,
) -> f64 {
    let (sum, ti_sum, support) = event.values.iter().zip(event.lags.iter()).fold(
        (0.0_f64, 0.0_f64, 0_usize),
        |(sum, ti_sum, count), (&value, &lag)| {
            let ti_value = ti[(base + lag) as usize];
            if MASKED && ti_value.is_nan() {
                (sum, ti_sum, count)
            } else {
                (sum + value, ti_sum + ti_value, count + 1)
            }
        },
    );
    if support == 0 {
        return f64::INFINITY;
    }
    let count = support as f64;
    let (mean, ti_mean) = (sum / count, ti_sum / count);
    let two_dmax = 2.0 * d_max;
    let (aggregate, weight_sum) =
        fold_terms::<MASKED>(base, event, ti, |weight, value, ti_value| {
            weight * contribution(((value - mean) - (ti_value - ti_mean)) / two_dmax)
        });
    if MASKED {
        if weight_sum <= 0.0 || !weight_sum.is_finite() {
            return f64::INFINITY;
        }
        let distance = lp_root(aggregate / weight_sum, p);
        if distance.is_finite() {
            distance.min(1.0)
        } else {
            f64::INFINITY
        }
    } else {
        let distance = lp_root(aggregate, p);
        if distance.is_nan() {
            distance
        } else {
            distance.min(1.0)
        }
    }
}

/// Common-support mean-centered variation distance for one candidate.
///
/// With unweighted means $\bar s$ and $\bar t$ over the compared positions,
/// $$
/// d = \min\left(1, \left[\sum_i w_i \left|\frac{(s_i-\bar s)-(t_i-\bar t)}
///     {2 d_{\max}}\right|^p\right]^{1/p}\right).
/// $$
/// The masked form uses the common defined support, divides by its weight,
/// and returns $+\infty$ without support or for a nonfinite result.
#[inline]
pub(super) fn variation_candidate_distance(
    base: i64,
    event: EventView<'_>,
    ti: &(impl Index<usize, Output = f64> + ?Sized),
    d_max: f64,
    p: f64,
    masked: bool,
) -> f64 {
    let abs = |centered: f64| centered.abs();
    let square = |centered: f64| centered * centered;
    let power = |centered: f64| centered.abs().powf(p);
    match (masked, p) {
        (false, p) if p == 1.0 => variation_with::<false>(base, event, ti, d_max, p, abs),
        (false, p) if p == 2.0 => variation_with::<false>(base, event, ti, d_max, p, square),
        (false, p) => variation_with::<false>(base, event, ti, d_max, p, power),
        (true, p) if p == 1.0 => variation_with::<true>(base, event, ti, d_max, p, abs),
        (true, p) if p == 2.0 => variation_with::<true>(base, event, ti, d_max, p, square),
        (true, p) => variation_with::<true>(base, event, ti, d_max, p, power),
    }
}

/// Inputs to [`dist_block`]: one event scored at a block of TI candidates.
pub struct BlockInputs<'a> {
    /// Finite event values.
    pub values: ArrayView1<'a, f64>,
    /// Flattened TI; NaN marks a missing value and requires `masked`.
    pub ti: ArrayView1<'a, f64>,
    /// Flat TI index of each candidate centre.
    pub bases: ArrayView1<'a, i64>,
    /// Flat TI offset of each event position, added to every base.
    pub lags: ArrayView1<'a, i64>,
    /// Finite nonnegative weight of each event position.
    pub weights: ArrayView1<'a, f64>,
    /// Categorical, Lp or variation metric. Penalty matrices are not supported.
    pub metric: Metric,
    /// Skip missing TI values and renormalize by the surviving weight.
    pub masked: bool,
    /// Positive normalization range for Lp and variation; ignored otherwise.
    pub range: f64,
}

/// Distance of one data event at each candidate centre, in input order.
///
/// Uses the scanner's per-candidate arithmetic. Masked candidates and
/// variation events without support are $+\infty$. Returns an error for
/// inconsistent lengths, out-of-bounds gathers, invalid weights or values,
/// a nonpositive range or exponent, or a penalty metric.
pub fn dist_block(inputs: &BlockInputs<'_>) -> Result<Array1<f64>, MpsError> {
    let BlockInputs {
        values,
        ti,
        bases,
        lags,
        weights,
        metric,
        masked,
        range,
    } = *inputs;
    let continuous = match metric {
        Metric::Lp { p } | Metric::Variation { p } => Some((range, p)),
        Metric::Categorical | Metric::CategoricalPenalty { .. } => None,
    };
    validate_block_inputs(values, ti, bases, lags, weights, masked, continuous)?;
    let event = EventView {
        values: &contiguous_slice(values),
        lags: &contiguous_slice(lags),
        weights: &contiguous_slice(weights),
    };
    with_ti_row!(TiRow::new(ti), row, {
        let distances =
            match metric {
                Metric::Categorical => Array1::from_iter(
                    bases
                        .iter()
                        .map(|&base| categorical_candidate_distance(base, event, row, masked)),
                ),
                Metric::Lp { p } => Array1::from_iter(bases.iter().map(|&base| {
                    continuous_candidate_distance(base, event, row, range, p, masked)
                })),
                Metric::Variation { p } => {
                    Array1::from_iter(bases.iter().map(|&base| {
                        variation_candidate_distance(base, event, row, range, p, masked)
                    }))
                }
                Metric::CategoricalPenalty { .. } => {
                    return Err("MPS block distances do not support penalty matrices".into())
                }
            };
        Ok(distances)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    type Values = Array1<f64>;
    type Indices = Array1<i64>;

    fn event<'a>(values: &'a Values, lags: &'a Indices, weights: &'a Values) -> EventView<'a> {
        EventView {
            values: values.as_slice().unwrap(),
            lags: lags.as_slice().unwrap(),
            weights: weights.as_slice().unwrap(),
        }
    }

    /// Validated block distances; panics on invalid test inputs.
    fn block(
        metric: Metric,
        masked: bool,
        range: f64,
        arrays: (
            ArrayView1<'_, f64>,
            ArrayView1<'_, f64>,
            ArrayView1<'_, i64>,
        ),
        lags: ArrayView1<'_, i64>,
        weights: ArrayView1<'_, f64>,
    ) -> Array1<f64> {
        let (values, ti, bases) = arrays;
        dist_block(&BlockInputs {
            values,
            ti,
            bases,
            lags,
            weights,
            metric,
            masked,
            range,
        })
        .expect("valid block inputs")
    }

    // Named forms of the former per-metric block helpers.
    macro_rules! named_block {
        ($name:ident, $masked:expr, $metric:expr) => {
            fn $name(
                values: ArrayView1<'_, f64>,
                ti: ArrayView1<'_, f64>,
                bases: ArrayView1<'_, i64>,
                lags: ArrayView1<'_, i64>,
                weights: ArrayView1<'_, f64>,
            ) -> Array1<f64> {
                block($metric, $masked, 1.0, (values, ti, bases), lags, weights)
            }
        };
        ($name:ident, $masked:expr, $metric:expr, range) => {
            fn $name(
                values: ArrayView1<'_, f64>,
                ti: ArrayView1<'_, f64>,
                bases: ArrayView1<'_, i64>,
                lags: ArrayView1<'_, i64>,
                weights: ArrayView1<'_, f64>,
                range: f64,
            ) -> Array1<f64> {
                block($metric, $masked, range, (values, ti, bases), lags, weights)
            }
        };
        ($name:ident, $masked:expr, $metric:ident, range, p) => {
            fn $name(
                values: ArrayView1<'_, f64>,
                ti: ArrayView1<'_, f64>,
                bases: ArrayView1<'_, i64>,
                lags: ArrayView1<'_, i64>,
                weights: ArrayView1<'_, f64>,
                range: f64,
                p: f64,
            ) -> Array1<f64> {
                block(
                    Metric::$metric { p },
                    $masked,
                    range,
                    (values, ti, bases),
                    lags,
                    weights,
                )
            }
        };
    }
    named_block!(dist_block_categorical, false, Metric::Categorical);
    named_block!(dist_block_categorical_masked, true, Metric::Categorical);
    named_block!(dist_block_l1, false, Metric::Lp { p: 1.0 }, range);
    named_block!(dist_block_l1_masked, true, Metric::Lp { p: 1.0 }, range);
    named_block!(dist_block_l2, false, Metric::Lp { p: 2.0 }, range);
    named_block!(dist_block_l2_masked, true, Metric::Lp { p: 2.0 }, range);
    named_block!(dist_block_lp, false, Lp, range, p);
    named_block!(dist_block_lp_masked, true, Lp, range, p);
    named_block!(dist_block_variation, false, Variation, range, p);
    named_block!(dist_block_variation_masked, true, Variation, range, p);

    #[test]
    fn categorical_exact_match() {
        // TI: [3.0, 7.0], candidate base=0, lag=0 → ti[0]=3.0 == de[0]=3.0 → d=0.0
        let de_sim = array![3.0_f64];
        let ti_flat = array![3.0_f64, 7.0_f64];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64];
        let weights = array![1.0_f64];
        let d = dist_block_categorical(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
        );
        assert_eq!(d.len(), 1);
        assert_abs_diff_eq!(d[0], 0.0, epsilon = 1e-12);
    }

    #[test]
    fn categorical_full_mismatch() {
        // base=1: ti[1+0]=7.0 != de[0]=3.0 → d=1.0
        let de_sim = array![3.0_f64];
        let ti_flat = array![3.0_f64, 7.0_f64];
        let base_flat = array![1_i64];
        let lag_flat = array![0_i64];
        let weights = array![1.0_f64];
        let d = dist_block_categorical(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
        );
        assert_abs_diff_eq!(d[0], 1.0, epsilon = 1e-12);
    }

    #[test]
    fn categorical_partial_match() {
        // TI=[1,2,3], de=[1,9], base=0, lags=[0,1], weights=[0.5,0.5]
        // lag 0: ti[0]=1 == de[0]=1 → 0 mismatch; lag 1: ti[1]=2 != de[1]=9 → 1 mismatch
        // d = 0.0*0.5 + 1.0*0.5 = 0.5
        let de_sim = array![1.0_f64, 9.0_f64];
        let ti_flat = array![1.0_f64, 2.0_f64, 3.0_f64];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64, 1_i64];
        let weights = array![0.5_f64, 0.5_f64];
        let d = dist_block_categorical(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
        );
        assert_abs_diff_eq!(d[0], 0.5, epsilon = 1e-12);
    }

    #[test]
    fn categorical_close_distinct_labels_are_mismatch() {
        // Categorical labels need not be integer-spaced: 0.1 and 0.2 are distinct.
        let de_sim = array![0.1_f64];
        let ti_flat = array![0.2_f64];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64];
        let weights = array![1.0_f64];
        let d = dist_block_categorical(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
        );
        assert_abs_diff_eq!(d[0], 1.0, epsilon = 1e-12);
    }

    #[test]
    fn categorical_two_candidates() {
        // TI=[5,5,7], de=[5], lag=[0], weights=[1.0]
        // base 0: ti[0]=5 == 5 → d=0.0; base 2: ti[2]=7 != 5 → d=1.0
        let de_sim = array![5.0_f64];
        let ti_flat = array![5.0_f64, 5.0_f64, 7.0_f64];
        let base_flat = array![0_i64, 2_i64];
        let lag_flat = array![0_i64];
        let weights = array![1.0_f64];
        let d = dist_block_categorical(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
        );
        assert_abs_diff_eq!(d[0], 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(d[1], 1.0, epsilon = 1e-12);
    }

    #[test]
    fn categorical_negative_lag() {
        // TI=[1,2,3], de=[2], base=2, lag=-1 → ti[2-1]=ti[1]=2 == 2 → d=0.0
        let de_sim = array![2.0_f64];
        let ti_flat = array![1.0_f64, 2.0_f64, 3.0_f64];
        let base_flat = array![2_i64];
        let lag_flat = array![-1_i64];
        let weights = array![1.0_f64];
        let d = dist_block_categorical(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
        );
        assert_abs_diff_eq!(d[0], 0.0, epsilon = 1e-12);
    }

    #[test]
    fn categorical_masked_renormalizes_each_candidate() {
        let de_sim = array![0.1_f64, 0.2_f64, 0.3_f64];
        let ti_flat = array![
            0.1_f64,
            f64::NAN,
            0.4_f64,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            0.2_f64,
            0.2_f64,
            0.3_f64,
        ];
        let base_flat = array![0_i64, 3_i64, 6_i64];
        let lag_flat = array![0_i64, 1_i64, 2_i64];
        let weights = array![0.2_f64, 0.3_f64, 0.5_f64];
        let d = dist_block_categorical_masked(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
        );
        // Candidate 0: only positions 0 and 2 survive. Position 2 mismatches,
        // so distance = 0.5 / (0.2 + 0.5) = 5/7.
        assert_abs_diff_eq!(d[0], 5.0 / 7.0, epsilon = 1e-12);
        assert!(d[1].is_infinite());
        // Candidate 2 differs only at the first close numeric label.
        assert_abs_diff_eq!(d[2], 0.2, epsilon = 1e-12);
    }

    #[test]
    fn categorical_masked_zero_surviving_weight_is_infinite() {
        let de_sim = array![1.0_f64, 1.0_f64];
        let ti_flat = array![2.0_f64, f64::NAN];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64, 1_i64];
        let weights = array![0.0_f64, 1.0_f64];
        let d = dist_block_categorical_masked(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
        );
        assert!(d[0].is_infinite());
    }

    #[test]
    fn categorical_masked_matches_unmasked_without_nan() {
        let de_sim = array![0.1_f64, 0.2_f64, 0.3_f64];
        let ti_flat = array![0.2_f64, 0.2_f64, 0.4_f64];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64, 1_i64, 2_i64];
        let weights = array![0.25_f64, 0.25_f64, 0.5_f64];
        let plain = dist_block_categorical(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
        );
        let masked = dist_block_categorical_masked(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
        );
        assert_abs_diff_eq!(masked[0], plain[0], epsilon = 1e-12);
    }

    #[test]
    fn penalty_cost_uses_asymmetric_matrix_orientation() {
        // T[sim, ti]; asymmetric so orientation is observable.
        let penalty = [0.0, 0.5, 0.3, 0.0];
        // sim=1, ti=0 -> row 1, col 0 -> 0.3 (not 0.5).
        assert_abs_diff_eq!(penalty_cost(&penalty, 0, 2, 1.0, 0.0), 0.3);
        assert_abs_diff_eq!(penalty_cost(&penalty, 0, 2, 0.0, 1.0), 0.5);
        // diagonal / exact match is free.
        assert_abs_diff_eq!(penalty_cost(&penalty, 0, 2, 1.0, 1.0), 0.0);
        // out-of-range codes fall back to full mismatch 1.0 (no panic).
        assert_abs_diff_eq!(penalty_cost(&penalty, 0, 2, 5.0, 0.0), 1.0);
        // non-integer codes are a full mismatch, not truncated to a code.
        assert_abs_diff_eq!(penalty_cost(&penalty, 0, 2, 0.7, 0.0), 1.0);
        assert_abs_diff_eq!(penalty_cost(&penalty, 0, 2, 1.0, 1.5), 1.0);
    }

    #[test]
    fn categorical_penalty_candidate_distance_hand_computed() {
        // de_sim=[0,1], matched TI values both 0 (ti_flat[base+lag]).
        let de_sim = array![0.0_f64, 1.0_f64];
        let ti_flat = array![0.0_f64, 0.0_f64];
        let lag_flat = array![0_i64, 1_i64];
        let weights = array![0.5_f64, 0.5_f64];
        // T[sim, ti] with ncat = 2. Node 0 costs 0.5 * T[0, 0] = 0 and node 1
        // costs 0.5 * T[1, 0] = 0.15.
        let penalty = [0.0, 0.5, 0.3, 0.0];
        let d = categorical_penalty_candidate_distance(
            0,
            event(&de_sim, &lag_flat, &weights),
            &ti_flat.view(),
            &penalty,
            0,
            2,
            false,
        );
        assert_abs_diff_eq!(d, 0.15, epsilon = 1e-12);
    }

    #[test]
    fn categorical_penalty_all_ones_matches_plain_mismatch() {
        // T with off-diagonal 1.0 reproduces the plain 0/1 categorical distance.
        let de_sim = array![0.0_f64, 1.0_f64, 1.0_f64];
        let ti_flat = array![0.0_f64, 0.0_f64, 1.0_f64];
        let lag_flat = array![0_i64, 1_i64, 2_i64];
        let weights = array![0.25_f64, 0.25_f64, 0.5_f64];
        let penalty = [0.0, 1.0, 1.0, 0.0];
        let pen = categorical_penalty_candidate_distance(
            0,
            event(&de_sim, &lag_flat, &weights),
            &ti_flat.view(),
            &penalty,
            0,
            2,
            false,
        );
        let plain = categorical_candidate_distance(
            0,
            event(&de_sim, &lag_flat, &weights),
            &ti_flat.view(),
            false,
        );
        assert_abs_diff_eq!(pen, plain, epsilon = 1e-12);
    }

    #[test]
    fn l1_single_lag() {
        // |5.0 - 3.0| / 4.0 * 1.0 = 0.5
        let de_sim = array![5.0_f64];
        let ti_flat = array![3.0_f64];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64];
        let weights = array![1.0_f64];
        let d = dist_block_l1(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            4.0,
        );
        assert_abs_diff_eq!(d[0], 0.5, epsilon = 1e-12);
    }

    #[test]
    fn l1_two_candidates() {
        // TI=[0,2,4], de=[4,0], weights=[0.5,0.5], d_max=4.0
        // base 0, lags=[0,1]: ti=[0,2]; |4-0|/4*0.5 + |0-2|/4*0.5 = 0.5 + 0.25 = 0.75
        // base 1, lags=[0,1]: ti=[2,4]; |4-2|/4*0.5 + |0-4|/4*0.5 = 0.25 + 0.5 = 0.75
        let de_sim = array![4.0_f64, 0.0_f64];
        let ti_flat = array![0.0_f64, 2.0_f64, 4.0_f64];
        let base_flat = array![0_i64, 1_i64];
        let lag_flat = array![0_i64, 1_i64];
        let weights = array![0.5_f64, 0.5_f64];
        let d = dist_block_l1(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            4.0,
        );
        assert_abs_diff_eq!(d[0], 0.75, epsilon = 1e-12);
        assert_abs_diff_eq!(d[1], 0.75, epsilon = 1e-12);
    }

    #[test]
    fn l2_single_lag() {
        // √(1.0 * ((5-3)/4)²) = √(0.25) = 0.5
        let de_sim = array![5.0_f64];
        let ti_flat = array![3.0_f64];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64];
        let weights = array![1.0_f64];
        let d = dist_block_l2(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            4.0,
        );
        assert_abs_diff_eq!(d[0], 0.5, epsilon = 1e-12);
    }

    #[test]
    fn l2_masked_renormalizes_each_candidate() {
        let de_sim = array![0.0_f64, 2.0_f64, 4.0_f64];
        let ti_flat = array![2.0_f64, f64::NAN, 0.0_f64, f64::NAN, f64::NAN, f64::NAN];
        let base_flat = array![0_i64, 3_i64];
        let lag_flat = array![0_i64, 1_i64, 2_i64];
        let weights = array![0.2_f64, 0.3_f64, 0.5_f64];
        let d = dist_block_l2_masked(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            4.0,
        );
        // Candidate 0 keeps lags 0 and 2. Squared weighted error is
        // 0.2*(2/4)^2 + 0.5*(4/4)^2 = 0.55, renormalized by 0.7.
        assert_abs_diff_eq!(d[0], (0.55_f64 / 0.7).sqrt(), epsilon = 1e-12);
        assert!(d[1].is_infinite());
    }

    #[test]
    fn l2_masked_zero_surviving_weight_is_infinite() {
        let de_sim = array![0.0_f64, 2.0_f64];
        let ti_flat = array![1.0_f64, f64::NAN];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64, 1_i64];
        let weights = array![0.0_f64, 1.0_f64];
        let d = dist_block_l2_masked(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            4.0,
        );
        assert!(d[0].is_infinite());
    }

    #[test]
    fn l2_masked_matches_unmasked_without_nan() {
        let de_sim = array![0.0_f64, 2.0_f64, 4.0_f64];
        let ti_flat = array![2.0_f64, 1.0_f64, 0.0_f64];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64, 1_i64, 2_i64];
        let weights = array![0.2_f64, 0.3_f64, 0.5_f64];
        let plain = dist_block_l2(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            4.0,
        );
        let masked = dist_block_l2_masked(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            4.0,
        );
        assert_eq!(masked, plain);
    }

    #[test]
    fn lp_p1_matches_l1() {
        // lp(p=1) must equal l1 for same inputs
        let de_sim = array![5.0_f64];
        let ti_flat = array![3.0_f64];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64];
        let weights = array![1.0_f64];
        let d_l1 = dist_block_l1(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            4.0,
        );
        let d_lp = dist_block_lp(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            4.0,
            1.0,
        );
        assert_abs_diff_eq!(d_l1[0], d_lp[0], epsilon = 1e-12);
    }

    #[test]
    fn lp_p2_matches_l2() {
        let de_sim = array![5.0_f64];
        let ti_flat = array![3.0_f64];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64];
        let weights = array![1.0_f64];
        let d_l2 = dist_block_l2(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            4.0,
        );
        let d_lp = dist_block_lp(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            4.0,
            2.0,
        );
        assert_abs_diff_eq!(d_l2[0], d_lp[0], epsilon = 1e-10);
    }

    #[test]
    fn lp_masked_general_p_renormalizes_each_candidate() {
        let de_sim = array![0.0_f64, 2.0_f64, 4.0_f64];
        let ti_flat = array![2.0_f64, f64::NAN, 0.0_f64, f64::NAN, f64::NAN, f64::NAN];
        let base_flat = array![0_i64, 3_i64];
        let lag_flat = array![0_i64, 1_i64, 2_i64];
        let weights = array![0.2_f64, 0.3_f64, 0.5_f64];
        let d = dist_block_lp_masked(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            4.0,
            3.0,
        );
        // Candidate 0 keeps lags 0 and 2. Powered weighted error is
        // 0.2*(2/4)^3 + 0.5*(4/4)^3 = 0.525, renormalized by 0.7.
        assert_abs_diff_eq!(d[0], (0.525_f64 / 0.7).powf(1.0 / 3.0), epsilon = 1e-12);
        assert!(d[1].is_infinite());
    }

    #[test]
    fn lp_masked_p1_and_p2_match_specialized_kernels() {
        let de_sim = array![0.0_f64, 2.0_f64, 4.0_f64];
        let ti_flat = array![2.0_f64, f64::NAN, 0.0_f64];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64, 1_i64, 2_i64];
        let weights = array![0.2_f64, 0.3_f64, 0.5_f64];
        let l1 = dist_block_l1_masked(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            4.0,
        );
        let lp1 = dist_block_lp_masked(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            4.0,
            1.0,
        );
        let l2 = dist_block_l2_masked(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            4.0,
        );
        let lp2 = dist_block_lp_masked(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            4.0,
            2.0,
        );
        assert_eq!(lp1, l1);
        assert_eq!(lp2, l2);
    }

    #[test]
    fn lp_masked_zero_surviving_weight_is_infinite() {
        let de_sim = array![0.0_f64, 2.0_f64];
        let ti_flat = array![1.0_f64, f64::NAN];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64, 1_i64];
        let weights = array![0.0_f64, 1.0_f64];
        let d = dist_block_lp_masked(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            4.0,
            3.0,
        );
        assert!(d[0].is_infinite());
    }

    #[test]
    fn lp_masked_matches_unmasked_without_nan() {
        let de_sim = array![0.0_f64, 2.0_f64, 4.0_f64];
        let ti_flat = array![2.0_f64, 1.0_f64, 0.0_f64];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64, 1_i64, 2_i64];
        let weights = array![0.2_f64, 0.3_f64, 0.5_f64];
        let plain = dist_block_lp(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            4.0,
            3.0,
        );
        let masked = dist_block_lp_masked(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            4.0,
            3.0,
        );
        assert_eq!(masked, plain);
    }

    #[test]
    fn variation_identical_pattern_zero() {
        // de == ti exactly → centered diffs are 0 → distance 0.
        let de_sim = array![0.0_f64, 1.0_f64, 2.0_f64, 1.0_f64];
        let ti_flat = array![0.0_f64, 1.0_f64, 2.0_f64, 1.0_f64];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64, 1_i64, 2_i64, 3_i64];
        let weights = array![0.25_f64, 0.25_f64, 0.25_f64, 0.25_f64];
        let d = dist_block_variation(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            2.0,
            2.0,
        );
        assert_abs_diff_eq!(d[0], 0.0, epsilon = 1e-12);
    }

    #[test]
    fn variation_constant_shift_zero() {
        // ti = de + 5 (constant vertical shift) → variation distance 0.
        let de_sim = array![1.0_f64, 2.0_f64, 3.0_f64];
        let ti_flat = array![6.0_f64, 7.0_f64, 8.0_f64];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64, 1_i64, 2_i64];
        let weights = array![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];
        let d = dist_block_variation(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            2.0,
            2.0,
        );
        assert_abs_diff_eq!(d[0], 0.0, epsilon = 1e-12);
    }

    #[test]
    fn variation_p1_hand_calc() {
        // de=[0,2] mean=1 → de_c=[-1,1]; ti=[0,4] mean=2 → ti_c=[-2,2].
        // diff = de_c - ti_c = [1,-1]; d_max=1 → 2*d_max=2; |diff/2|=[0.5,0.5].
        // p=1, w=[0.5,0.5]: inner = 0.5*0.5 + 0.5*0.5 = 0.5 → d = 0.5.
        let de_sim = array![0.0_f64, 2.0_f64];
        let ti_flat = array![0.0_f64, 4.0_f64];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64, 1_i64];
        let weights = array![0.5_f64, 0.5_f64];
        let d = dist_block_variation(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            1.0,
            1.0,
        );
        assert_abs_diff_eq!(d[0], 0.5, epsilon = 1e-12);
    }

    #[test]
    fn variation_p2_hand_calc() {
        // Same inputs as p1 case but p=2:
        // inner = 0.5*0.5^2 + 0.5*0.5^2 = 0.25 → d = sqrt(0.25) = 0.5.
        let de_sim = array![0.0_f64, 2.0_f64];
        let ti_flat = array![0.0_f64, 4.0_f64];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64, 1_i64];
        let weights = array![0.5_f64, 0.5_f64];
        let d = dist_block_variation(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            1.0,
            2.0,
        );
        assert_abs_diff_eq!(d[0], 0.5, epsilon = 1e-12);
    }

    #[test]
    fn variation_nonuniform_weights() {
        // de=[0,3] mean=1.5 → de_c=[-1.5,1.5]; ti=[0,1] mean=0.5 → ti_c=[-0.5,0.5].
        // diff=[-1,1]; d_max=1 → 2*d_max=2; |diff/2|=[0.5,0.5]; p=1.
        // w=[0.25,0.75]: inner = 0.25*0.5 + 0.75*0.5 = 0.5 → d = 0.5.
        let de_sim = array![0.0_f64, 3.0_f64];
        let ti_flat = array![0.0_f64, 1.0_f64];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64, 1_i64];
        let weights = array![0.25_f64, 0.75_f64];
        let d = dist_block_variation(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            1.0,
            1.0,
        );
        assert_abs_diff_eq!(d[0], 0.5, epsilon = 1e-12);
    }

    #[test]
    fn variation_clamps_to_one() {
        // de=[0,10] mean=5 → de_c=[-5,5]; ti=[0,0] mean=0 → ti_c=[0,0].
        // diff=[-5,5]; d_max=1 → |diff/2|=[2.5,2.5]; p=1, w=[0.5,0.5]:
        // inner = 2.5 → raw d = 2.5, clamped to 1.0.
        let de_sim = array![0.0_f64, 10.0_f64];
        let ti_flat = array![0.0_f64, 0.0_f64];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64, 1_i64];
        let weights = array![0.5_f64, 0.5_f64];
        let d = dist_block_variation(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            1.0,
            1.0,
        );
        assert_abs_diff_eq!(d[0], 1.0, epsilon = 1e-12);
    }

    #[test]
    fn variation_two_candidates() {
        // TI=[0,2,0,4], de=[0,2] mean=1. d_max=1, p=1, w=[0.5,0.5].
        // base 0, lags=[0,1]: ti=[0,2] mean=1 → ti_c=[-1,1]; de_c=[-1,1]; diff=0 → d=0.
        // base 2, lags=[0,1]: ti=[0,4] mean=2 → ti_c=[-2,2]; diff=[1,-1]; |.|/2=0.5 → d=0.5.
        let de_sim = array![0.0_f64, 2.0_f64];
        let ti_flat = array![0.0_f64, 2.0_f64, 0.0_f64, 4.0_f64];
        let base_flat = array![0_i64, 2_i64];
        let lag_flat = array![0_i64, 1_i64];
        let weights = array![0.5_f64, 0.5_f64];
        let d = dist_block_variation(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            1.0,
            1.0,
        );
        assert_abs_diff_eq!(d[0], 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(d[1], 0.5, epsilon = 1e-12);
    }

    #[test]
    fn variation_masked_uses_candidate_common_support() {
        let de_sim = array![0.0_f64, 2.0_f64, 8.0_f64];
        let ti_flat = array![2.0_f64, f64::NAN, 6.0_f64];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64, 1_i64, 2_i64];
        let weights = array![0.2_f64, 0.3_f64, 0.5_f64];
        let d = dist_block_variation_masked(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            8.0,
            2.0,
        );
        // Common support is lags 0 and 2. SG mean=4, TI mean=4, so centered
        // differences are -2 and +2. Both normalized absolute errors are 1/8.
        assert_abs_diff_eq!(d[0], 0.125, epsilon = 1e-12);
    }

    #[test]
    fn variation_masked_constant_shift_on_common_support_is_zero() {
        let de_sim = array![0.0_f64, 10.0_f64, 20.0_f64];
        let ti_flat = array![5.0_f64, f64::NAN, 25.0_f64];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64, 1_i64, 2_i64];
        let weights = array![0.2_f64, 0.3_f64, 0.5_f64];
        let d = dist_block_variation_masked(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            25.0,
            2.0,
        );
        assert_abs_diff_eq!(d[0], 0.0, epsilon = 1e-12);
    }

    #[test]
    fn variation_masked_p1_p2_and_fractional_agree_on_equal_errors() {
        let de_sim = array![0.0_f64, 2.0_f64, 8.0_f64];
        let ti_flat = array![2.0_f64, f64::NAN, 6.0_f64];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64, 1_i64, 2_i64];
        let weights = array![0.2_f64, 0.3_f64, 0.5_f64];
        for p in [1.0_f64, 1.5, 2.0, 3.0] {
            let d = dist_block_variation_masked(
                de_sim.view(),
                ti_flat.view(),
                base_flat.view(),
                lag_flat.view(),
                weights.view(),
                8.0,
                p,
            );
            assert_abs_diff_eq!(d[0], 0.125, epsilon = 1e-12);
        }
    }

    #[test]
    fn variation_masked_empty_or_zero_weight_support_is_infinite() {
        let de_sim = array![0.0_f64, 2.0_f64];
        let ti_flat = array![f64::NAN, f64::NAN, 1.0_f64, f64::NAN];
        let base_flat = array![0_i64, 2_i64];
        let lag_flat = array![0_i64, 1_i64];
        let weights = array![0.0_f64, 1.0_f64];
        let d = dist_block_variation_masked(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            2.0,
            2.0,
        );
        assert!(d[0].is_infinite());
        assert!(d[1].is_infinite());
    }

    #[test]
    fn variation_masked_matches_unmasked_without_nan() {
        let de_sim = array![0.0_f64, 2.0_f64, 8.0_f64];
        let ti_flat = array![2.0_f64, 3.0_f64, 6.0_f64];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64, 1_i64, 2_i64];
        let weights = array![0.2_f64, 0.3_f64, 0.5_f64];
        for p in [1.0_f64, 1.5, 2.0] {
            let plain = dist_block_variation(
                de_sim.view(),
                ti_flat.view(),
                base_flat.view(),
                lag_flat.view(),
                weights.view(),
                8.0,
                p,
            );
            let masked = dist_block_variation_masked(
                de_sim.view(),
                ti_flat.view(),
                base_flat.view(),
                lag_flat.view(),
                weights.view(),
                8.0,
                p,
            );
            assert_abs_diff_eq!(masked[0], plain[0], epsilon = 1e-12);
        }
    }

    #[test]
    fn variation_masked_nonfinite_aggregate_is_excluded() {
        // Finite extremes overflow both means; centering then yields NaN.
        let de_sim = array![1.7e308_f64, 1.7e308_f64];
        let ti_flat = array![1.7e308_f64, 1.7e308_f64];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64, 1_i64];
        let weights = array![0.5_f64, 0.5_f64];
        let d = dist_block_variation_masked(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            2.0,
            2.0,
        );
        assert!(d[0].is_infinite());
    }

    #[test]
    fn l1_masked_renormalizes_each_candidate() {
        let de_sim = array![0.0_f64, 10.0_f64, 20.0_f64];
        let ti_flat = array![
            2.0_f64,
            f64::NAN,
            10.0_f64,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            0.0_f64,
            0.0_f64,
            20.0_f64,
        ];
        let base_flat = array![0_i64, 3_i64, 6_i64];
        let lag_flat = array![0_i64, 1_i64, 2_i64];
        let weights = array![0.2_f64, 0.3_f64, 0.5_f64];
        let d = dist_block_l1_masked(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            20.0,
        );
        // Candidate 0 numerator = 0.2*(2/20) + 0.5*(10/20) = 0.27;
        // surviving weight = 0.7.
        assert_abs_diff_eq!(d[0], 0.27 / 0.7, epsilon = 1e-12);
        assert!(d[1].is_infinite());
        assert_abs_diff_eq!(d[2], 0.15, epsilon = 1e-12);
    }

    #[test]
    fn l1_masked_zero_surviving_weight_is_infinite() {
        let de_sim = array![1.0_f64, 1.0_f64];
        let ti_flat = array![2.0_f64, f64::NAN];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64, 1_i64];
        let weights = array![0.0_f64, 1.0_f64];
        let d = dist_block_l1_masked(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            1.0,
        );
        assert!(d[0].is_infinite());
    }

    #[test]
    fn l1_masked_matches_unmasked_without_nan() {
        let de_sim = array![0.0_f64, 10.0_f64, 20.0_f64];
        let ti_flat = array![2.0_f64, 4.0_f64, 10.0_f64];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64, 1_i64, 2_i64];
        let weights = array![0.25_f64, 0.25_f64, 0.5_f64];
        let plain = dist_block_l1(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            20.0,
        );
        let masked = dist_block_l1_masked(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            20.0,
        );
        assert_abs_diff_eq!(masked[0], plain[0], epsilon = 1e-12);
    }

    #[test]
    fn variation_nonfinite_input_propagates_nan_like_numpy() {
        // Finite extremes overflow both means; centering then produces NaN.
        // NumPy propagates that NaN through its final clamp.
        let de_sim = array![1.7e308_f64, 1.7e308_f64];
        let ti_flat = array![1.7e308_f64, 1.7e308_f64];
        let base_flat = array![0_i64];
        let lag_flat = array![0_i64, 1_i64];
        let weights = array![0.5_f64, 0.5_f64];
        let d = dist_block_variation(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
            1.0,
            2.0,
        );
        assert!(d[0].is_nan());
    }

    #[test]
    fn block_rejects_invalid_inputs_without_panicking() {
        let values = array![0.0_f64];
        let lags = array![0_i64];
        let weights = array![1.0_f64];
        let bases = array![0_i64];
        let call = |ti: &Values, metric, masked, range, weights: &Values| {
            dist_block(&BlockInputs {
                values: values.view(),
                ti: ti.view(),
                bases: bases.view(),
                lags: lags.view(),
                weights: weights.view(),
                metric,
                masked,
                range,
            })
        };
        let ti = array![1.0_f64];
        assert!(call(
            &array![f64::INFINITY],
            Metric::Categorical,
            true,
            1.0,
            &weights
        )
        .is_err());
        assert!(call(&array![f64::NAN], Metric::Categorical, false, 1.0, &weights).is_err());
        assert!(call(&ti, Metric::Lp { p: 2.0 }, false, f64::NAN, &weights).is_err());
        assert!(call(&ti, Metric::Variation { p: 0.0 }, false, 1.0, &weights).is_err());
        assert!(call(&ti, Metric::Categorical, false, 1.0, &array![-1.0]).is_err());
        let penalty = Metric::CategoricalPenalty { offset: 0, ncat: 1 };
        assert!(call(&ti, penalty, false, 1.0, &weights).is_err());
        assert!(call(&ti, Metric::Categorical, false, 1.0, &weights).is_ok());
    }
}
