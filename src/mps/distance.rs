use ndarray::{Array1, ArrayView1};
use rayon::prelude::{IntoParallelIterator, ParallelIterator};

#[inline]
pub(super) fn categorical_candidate_distance(
    base: i64,
    de_sim: ArrayView1<'_, f64>,
    ti_flat: ArrayView1<'_, f64>,
    lag_flat: ArrayView1<'_, i64>,
    node_weights: ArrayView1<'_, f64>,
) -> f64 {
    de_sim
        .iter()
        .zip(lag_flat.iter())
        .zip(node_weights.iter())
        .fold(0.0_f64, |distance, ((&de_val, &lag), &weight)| {
            let ti_val = ti_flat[(base + lag) as usize];
            distance + if de_val != ti_val { weight } else { 0.0 }
        })
}

#[inline]
pub(super) fn categorical_masked_candidate_distance(
    base: i64,
    de_sim: ArrayView1<'_, f64>,
    ti_flat: ArrayView1<'_, f64>,
    lag_flat: ArrayView1<'_, i64>,
    node_weights: ArrayView1<'_, f64>,
) -> f64 {
    let (mismatch, weight_sum) = de_sim
        .iter()
        .zip(lag_flat.iter())
        .zip(node_weights.iter())
        .fold(
            (0.0_f64, 0.0_f64),
            |(mismatch, weight_sum), ((&de_val, &lag), &weight)| {
                let ti_val = ti_flat[(base + lag) as usize];
                if ti_val.is_nan() {
                    (mismatch, weight_sum)
                } else {
                    (
                        mismatch + if de_val != ti_val { weight } else { 0.0 },
                        weight_sum + weight,
                    )
                }
            },
        );
    if weight_sum > 0.0 {
        mismatch / weight_sum
    } else {
        f64::INFINITY
    }
}

/// Fused gather + weighted categorical distance over a block of TI candidates.
///
/// For each candidate `b`, reads TI values at flat positions
/// `base_flat[b] + lag_flat[i]` for each lag `i` and computes the weighted
/// categorical mismatch against `de_sim`:
///
/// `dist[b] = Σᵢ node_weights[i] · (de_sim[i] ≠ ti_flat[base_flat[b] + lag_flat[i]])`
///
/// The caller guarantees all `base_flat[b] + lag_flat[i]` indices are in-bounds.
/// Python exports validate this invariant; the production Rust engine
/// constructs valid TI search windows before calling the trusted kernels.
///
/// # Returns
///
/// Distance array of shape `(B,)` with values in `[0.0, 1.0]`.
pub fn dist_block_categorical(
    de_sim: ArrayView1<'_, f64>,
    ti_flat: ArrayView1<'_, f64>,
    base_flat: ArrayView1<'_, i64>,
    lag_flat: ArrayView1<'_, i64>,
    node_weights: ArrayView1<'_, f64>,
) -> Array1<f64> {
    Array1::from_iter(
        base_flat.iter().map(|&base| {
            categorical_candidate_distance(base, de_sim, ti_flat, lag_flat, node_weights)
        }),
    )
}

/// Parallel (Rayon) variant of [`dist_block_categorical`] for standalone
/// benchmarking; not used by the production DS engine.
///
/// Candidate rows are independent and are evaluated in parallel. Rayon uses
/// an indexed iterator, so the returned array preserves the input candidate
/// order. The lag/weight accumulation within each candidate remains strictly
/// sequential, preserving the scalar summation order and thread-count-
/// independent results.
///
/// This function uses the currently installed Rayon pool. Set
/// `RAYON_NUM_THREADS` before the first Rayon call to configure that pool.
///
/// # Arguments
///
/// Arguments have the same meaning and shape contract as
/// [`dist_block_categorical`].
///
/// # Returns
///
/// Distance array of shape `(B,)` in the original candidate order.
pub fn dist_block_categorical_rayon(
    de_sim: ArrayView1<'_, f64>,
    ti_flat: ArrayView1<'_, f64>,
    base_flat: ArrayView1<'_, i64>,
    lag_flat: ArrayView1<'_, i64>,
    node_weights: ArrayView1<'_, f64>,
) -> Array1<f64> {
    let distances: Vec<f64> = (0..base_flat.len())
        .into_par_iter()
        .map(|index| {
            categorical_candidate_distance(
                base_flat[index],
                de_sim,
                ti_flat,
                lag_flat,
                node_weights,
            )
        })
        .collect();
    Array1::from_vec(distances)
}

/// Fused gather + masked weighted categorical distance over TI candidates.
///
/// This is the masked counterpart of [`dist_block_categorical`]. For every
/// candidate, TI event positions whose value is `NaN` are excluded. The
/// surviving node weights are renormalized within that candidate:
///
/// `dist[b] = Σ(valid mismatch weights) / Σ(valid weights)`
///
/// A candidate with no positive surviving weight returns `+∞`, matching
/// the masked distance contract. TI NaN values denote missing support; the
/// public boundary rejects infinity and nonfinite simulation events.
///
/// The caller guarantees all flat indices are in bounds. The Rust production
/// engine validates candidate centers, selects the winner, handles fallback,
/// retrieves the selected value, and writes the simulation grid.
///
/// # Returns
///
/// Distance array of shape `(B,)`; excluded candidates contain `+∞`.
pub fn dist_block_categorical_masked(
    de_sim: ArrayView1<'_, f64>,
    ti_flat: ArrayView1<'_, f64>,
    base_flat: ArrayView1<'_, i64>,
    lag_flat: ArrayView1<'_, i64>,
    node_weights: ArrayView1<'_, f64>,
) -> Array1<f64> {
    Array1::from_iter(base_flat.iter().map(|&base| {
        categorical_masked_candidate_distance(base, de_sim, ti_flat, lag_flat, node_weights)
    }))
}

/// Parallel (Rayon) masked categorical kernel for standalone benchmarking only.
///
/// It preserves candidate order and keeps each candidate's masked lag
/// reduction sequential. It is not wired into the production DS engine.
///
/// # Arguments
///
/// Arguments have the same meaning and shape contract as
/// [`dist_block_categorical_masked`].
///
/// # Returns
///
/// Distance array of shape `(B,)`; excluded candidates contain `+∞`.
pub fn dist_block_categorical_masked_rayon(
    de_sim: ArrayView1<'_, f64>,
    ti_flat: ArrayView1<'_, f64>,
    base_flat: ArrayView1<'_, i64>,
    lag_flat: ArrayView1<'_, i64>,
    node_weights: ArrayView1<'_, f64>,
) -> Array1<f64> {
    let distances: Vec<f64> = (0..base_flat.len())
        .into_par_iter()
        .map(|index| {
            categorical_masked_candidate_distance(
                base_flat[index],
                de_sim,
                ti_flat,
                lag_flat,
                node_weights,
            )
        })
        .collect();
    Array1::from_vec(distances)
}

/// Fused gather + weighted L1 distance over a block of TI candidates.
///
/// `dist[b] = Σᵢ node_weights[i] · |de_sim[i] − ti_flat[base_flat[b] + lag_flat[i]]| / d_max`
///
/// # Arguments
///
/// * `d_max` – TI value range (max − min over finite cells); from `Variable.d_max`.
///   `Variable._data_range` guarantees this is positive.
///
/// # Returns
///
/// Distance array of shape `(B,)`, values nominally in `[0, 1]`.
pub fn dist_block_l1(
    de_sim: ArrayView1<'_, f64>,
    ti_flat: ArrayView1<'_, f64>,
    base_flat: ArrayView1<'_, i64>,
    lag_flat: ArrayView1<'_, i64>,
    node_weights: ArrayView1<'_, f64>,
    d_max: f64,
) -> Array1<f64> {
    Array1::from_iter(base_flat.iter().map(|&base| {
        continuous_candidate_distance::<true>(
            base,
            de_sim,
            ti_flat,
            lag_flat,
            node_weights,
            d_max,
            1.0,
            false,
        )
    }))
}

/// Fused gather + masked weighted L1 distance over TI candidates.
///
/// This preserves `vec_l1_dist(..., has_nan=True)`: candidate TI event
/// positions containing `NaN` are excluded, surviving node weights are
/// renormalized per candidate, and a candidate with no positive surviving
/// weight returns `+∞`.
///
/// `dist[b] = Σ(valid weight · |SG − TI| / d_max) / Σ(valid weights)`
///
/// Missingness is deliberately `is_nan`, not `is_finite`, to match the current
/// Python oracle exactly. For complete TIs, use [`dist_block_l1`].
///
/// # Arguments
///
/// * `d_max` – TI finite-value range used for normalization. Must be positive.
///
/// # Returns
///
/// Distance array of shape `(B,)`; excluded candidates contain `+∞`.
pub fn dist_block_l1_masked(
    de_sim: ArrayView1<'_, f64>,
    ti_flat: ArrayView1<'_, f64>,
    base_flat: ArrayView1<'_, i64>,
    lag_flat: ArrayView1<'_, i64>,
    node_weights: ArrayView1<'_, f64>,
    d_max: f64,
) -> Array1<f64> {
    Array1::from_iter(base_flat.iter().map(|&base| {
        continuous_candidate_distance::<true>(
            base,
            de_sim,
            ti_flat,
            lag_flat,
            node_weights,
            d_max,
            1.0,
            true,
        )
    }))
}

/// Fused gather + weighted L2 distance over a block of TI candidates.
///
/// `dist[b] = √(Σᵢ node_weights[i] · ((de_sim[i] − ti_flat[base_flat[b] + lag_flat[i]]) / d_max)²)`
///
/// # Arguments
///
/// * `d_max` – TI value range for normalization. Must be positive.
///
/// # Returns
///
/// Distance array of shape `(B,)`.
pub fn dist_block_l2(
    de_sim: ArrayView1<'_, f64>,
    ti_flat: ArrayView1<'_, f64>,
    base_flat: ArrayView1<'_, i64>,
    lag_flat: ArrayView1<'_, i64>,
    node_weights: ArrayView1<'_, f64>,
    d_max: f64,
) -> Array1<f64> {
    Array1::from_iter(base_flat.iter().map(|&base| {
        continuous_candidate_distance::<true>(
            base,
            de_sim,
            ti_flat,
            lag_flat,
            node_weights,
            d_max,
            2.0,
            false,
        )
    }))
}

/// Fused gather + masked weighted L2 distance over TI candidates.
///
/// Candidate TI event positions containing `NaN` are excluded. Surviving
/// node weights are renormalized for each candidate before taking the square
/// root:
///
/// `dist[b] = √(Σ(valid weight · ((SG − TI) / d_max)²) / Σ(valid weights))`
///
/// A candidate with no positive surviving weight returns `+∞`. Missingness is
/// defined by `is_nan`; Python-callable boundaries reject infinite inputs.
///
/// # Arguments
///
/// * `d_max` – TI finite-value range used for normalization. Must be positive.
///
/// # Returns
///
/// Distance array of shape `(B,)`; excluded candidates contain `+∞`.
pub fn dist_block_l2_masked(
    de_sim: ArrayView1<'_, f64>,
    ti_flat: ArrayView1<'_, f64>,
    base_flat: ArrayView1<'_, i64>,
    lag_flat: ArrayView1<'_, i64>,
    node_weights: ArrayView1<'_, f64>,
    d_max: f64,
) -> Array1<f64> {
    Array1::from_iter(base_flat.iter().map(|&base| {
        continuous_candidate_distance::<true>(
            base,
            de_sim,
            ti_flat,
            lag_flat,
            node_weights,
            d_max,
            2.0,
            true,
        )
    }))
}

/// Fused gather + weighted Lp distance over a block of TI candidates.
///
/// `dist[b] = (Σᵢ node_weights[i] · |de_sim[i] − ti_flat[base_flat[b] + lag_flat[i]]|ᵖ / d_maxᵖ)^(1/p)`
///
/// For `p ∈ {1, 2}` the formulas match L1 and L2 in real arithmetic. This helper
/// retains the generic power operations, which may round differently.
///
/// # Arguments
///
/// * `d_max` – TI value range for normalization. Must be positive.
/// * `p` – Lp norm exponent; from `Variable.p_norm`. Must be positive.
///
/// # Returns
///
/// Distance array of shape `(B,)`.
pub fn dist_block_lp(
    de_sim: ArrayView1<'_, f64>,
    ti_flat: ArrayView1<'_, f64>,
    base_flat: ArrayView1<'_, i64>,
    lag_flat: ArrayView1<'_, i64>,
    node_weights: ArrayView1<'_, f64>,
    d_max: f64,
    p: f64,
) -> Array1<f64> {
    let inv_p = p.recip();
    Array1::from_iter(base_flat.iter().map(|&base| {
        de_sim
            .iter()
            .zip(lag_flat.iter())
            .zip(node_weights.iter())
            .fold(0.0_f64, |acc, ((&de_val, &lag), &wt)| {
                let diff = (de_val - ti_flat[(base + lag) as usize]).abs() / d_max;
                acc + wt * diff.powf(p)
            })
            .powf(inv_p)
    }))
}

/// Fused gather + masked weighted Lp distance over TI candidates.
///
/// Candidate TI event positions containing `NaN` are excluded and surviving
/// weights are renormalized per candidate:
///
/// `dist[b] = (Σ(valid weight · |(SG − TI) / d_max|ᵖ) / Σ(valid weights))^(1/p)`
///
/// A candidate with no positive surviving weight returns `+∞`. The `p = 1`
/// and `p = 2` cases use the same arithmetic as the specialized masked L1 and L2 helpers.
///
/// # Arguments
///
/// * `d_max` – TI finite-value range used for normalization. Must be positive.
/// * `p` – Lp norm exponent. Must be positive.
///
/// # Returns
///
/// Distance array of shape `(B,)`; excluded candidates contain `+∞`.
#[allow(clippy::too_many_arguments)]
pub fn dist_block_lp_masked(
    de_sim: ArrayView1<'_, f64>,
    ti_flat: ArrayView1<'_, f64>,
    base_flat: ArrayView1<'_, i64>,
    lag_flat: ArrayView1<'_, i64>,
    node_weights: ArrayView1<'_, f64>,
    d_max: f64,
    p: f64,
) -> Array1<f64> {
    Array1::from_iter(base_flat.iter().map(|&base| {
        continuous_candidate_distance::<true>(
            base,
            de_sim,
            ti_flat,
            lag_flat,
            node_weights,
            d_max,
            p,
            true,
        )
    }))
}

/// Fused gather + weighted variation distance over a block of TI candidates.
///
/// Variation distance compares the *shape* of the pattern (deviation from the
/// local mean) rather than raw values, so a constant vertical shift between two
/// otherwise identical patterns has distance zero. For each candidate `b`, with
/// SG mean `S̄ = mean(de_sim)` and candidate TI mean `T̄_b = mean over the event
/// positions of that candidate`:
///
/// `dist[b] = min(1, [Σᵢ node_weights[i] · |((de_sim[i] − S̄) − (T_{b,i} − T̄_b)) / (2·d_max)|ᵖ]^(1/p))`
///
/// Both means are **unweighted** arithmetic means over the `n` event positions;
/// the node weights apply only to the centered error contributions. The `S̄`
/// mean is computed once per call; `T̄_b` is candidate-specific and needs one
/// extra pass over the event positions per candidate.
///
/// This kernel is the NaN-free counterpart of `vec_variation_dist` in
/// `tests/_mps_distance_ref.py`. It returns only the distance vector — the
/// winning-anchor mean shift is applied separately by the Rust production
/// engine or the retained `TrainingImage.adjust_value` helper.
///
/// # Arguments
///
/// * `d_max` – TI value range for normalization. Must be positive.
/// * `p` – Variation Lp exponent; from `Variable.variation_p_norm`. Must be positive.
///
/// # Returns
///
/// Distance array of shape `(B,)` with values in `[0, 1]`.
#[allow(clippy::too_many_arguments)]
pub fn dist_block_variation(
    de_sim: ArrayView1<'_, f64>,
    ti_flat: ArrayView1<'_, f64>,
    base_flat: ArrayView1<'_, i64>,
    lag_flat: ArrayView1<'_, i64>,
    node_weights: ArrayView1<'_, f64>,
    d_max: f64,
    p: f64,
) -> Array1<f64> {
    let n = de_sim.len() as f64;
    // SG mean is the same for every candidate; compute it once.
    let de_mean = de_sim.sum() / n;
    let two_dmax = 2.0 * d_max;
    // `f64::min` ignores a NaN operand, whereas NumPy's `minimum` propagates
    // it. Preserve the Python oracle for non-finite direct-FFI inputs too.
    let clamp = |value: f64| {
        if value.is_nan() {
            value
        } else {
            value.min(1.0)
        }
    };

    // Candidate TI mean over the event positions (unweighted); one pass.
    let ti_mean = |base: i64| -> f64 {
        lag_flat
            .iter()
            .map(|&lag| ti_flat[(base + lag) as usize])
            .sum::<f64>()
            / n
    };

    // Specialize p == 2 (the `variation` default) and p == 1 to avoid a
    // per-element `powf`, which otherwise dominates runtime and makes the
    // fused kernel slower than NumPy's vectorized power. General `p` keeps the
    // `powf` path. `2*d_max` normalizes the common case to [0, 1]; SG values
    // are not bounded by the TI range (conditioning / mean-shifts), so clamp.
    if p == 2.0 {
        Array1::from_iter(base_flat.iter().map(|&base| {
            let tm = ti_mean(base);
            let inner = de_sim
                .iter()
                .zip(lag_flat.iter())
                .zip(node_weights.iter())
                .fold(0.0_f64, |acc, ((&de_val, &lag), &wt)| {
                    let ti_val = ti_flat[(base + lag) as usize];
                    let c = ((de_val - de_mean) - (ti_val - tm)) / two_dmax;
                    acc + wt * c * c
                });
            clamp(inner.sqrt())
        }))
    } else if p == 1.0 {
        Array1::from_iter(base_flat.iter().map(|&base| {
            let tm = ti_mean(base);
            let inner = de_sim
                .iter()
                .zip(lag_flat.iter())
                .zip(node_weights.iter())
                .fold(0.0_f64, |acc, ((&de_val, &lag), &wt)| {
                    let ti_val = ti_flat[(base + lag) as usize];
                    let c = ((de_val - de_mean) - (ti_val - tm)) / two_dmax;
                    acc + wt * c.abs()
                });
            clamp(inner)
        }))
    } else {
        let inv_p = p.recip();
        Array1::from_iter(base_flat.iter().map(|&base| {
            let tm = ti_mean(base);
            let inner = de_sim
                .iter()
                .zip(lag_flat.iter())
                .zip(node_weights.iter())
                .fold(0.0_f64, |acc, ((&de_val, &lag), &wt)| {
                    let ti_val = ti_flat[(base + lag) as usize];
                    let diff = (de_val - de_mean) - (ti_val - tm);
                    acc + wt * (diff / two_dmax).abs().powf(p)
                });
            clamp(inner.powf(inv_p))
        }))
    }
}

/// Fused gather + masked weighted variation distance over TI candidates.
///
/// For each candidate, TI event positions containing `NaN` are excluded. The
/// SG and TI means are both computed over that candidate's common defined
/// support, then the centered powered error is aggregated with the surviving
/// node weights and renormalized:
///
/// `dist[b] = min(1, [Σ(valid weight · |centered_error / (2·d_max)|ᵖ) / Σ(valid weights)]^(1/p))`
///
/// The support means are unweighted; weights apply only to the centered error.
/// Empty support, zero surviving weight, and non-finite aggregates return
/// `+∞`, so the candidate cannot be selected. The production engine applies
/// the accepted-value mean shift separately; this block kernel returns distances.
///
/// # Arguments
///
/// * `d_max` – TI finite-value range used for normalization. Must be positive.
/// * `p` – Variation Lp exponent. Must be positive.
///
/// # Returns
///
/// Distance array of shape `(B,)` in `[0, 1]`; excluded candidates contain `+∞`.
#[allow(clippy::too_many_arguments)]
pub fn dist_block_variation_masked(
    de_sim: ArrayView1<'_, f64>,
    ti_flat: ArrayView1<'_, f64>,
    base_flat: ArrayView1<'_, i64>,
    lag_flat: ArrayView1<'_, i64>,
    node_weights: ArrayView1<'_, f64>,
    d_max: f64,
    p: f64,
) -> Array1<f64> {
    Array1::from_iter(base_flat.iter().map(|&base| {
        variation_candidate_distance(
            base,
            de_sim,
            ti_flat,
            lag_flat,
            node_weights,
            d_max,
            p,
            true,
        )
    }))
}

/// Penalty cost `T[sim_code, ti_code]` for one flattened `ncat x ncat` matrix.
///
/// Codes are read from `f64` event/TI values and are validated on the Python
/// side (`_check_category_codes`); an out-of-range code here is treated as a
/// full mismatch (cost `1.0`) instead of panicking (release profile aborts on
/// panic).
#[inline]
fn penalty_cost(penalty: &[f64], offset: usize, ncat: usize, sim_val: f64, ti_val: f64) -> f64 {
    let sim_code = sim_val as usize;
    let ti_code = ti_val as usize;
    if sim_val < 0.0 || ti_val < 0.0 || sim_code >= ncat || ti_code >= ncat {
        return 1.0;
    }
    penalty[offset + sim_code * ncat + ti_code]
}

/// Weighted categorical **penalty** distance for one candidate.
///
/// Like [`categorical_candidate_distance`] but replaces the 0/1 mismatch with
/// the asymmetric cost `T[sim_code, ti_code]` (zero diagonal, off-diagonal in
/// `[0, 1]`). `penalty` is the variable's flattened `ncat x ncat` matrix.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn categorical_penalty_candidate_distance(
    base: i64,
    de_sim: ArrayView1<'_, f64>,
    ti_flat: ArrayView1<'_, f64>,
    lag_flat: ArrayView1<'_, i64>,
    node_weights: ArrayView1<'_, f64>,
    penalty: &[f64],
    offset: usize,
    ncat: usize,
    masked: bool,
) -> f64 {
    if masked {
        let (cost, weight_sum) = de_sim
            .iter()
            .zip(lag_flat.iter())
            .zip(node_weights.iter())
            .fold(
                (0.0_f64, 0.0_f64),
                |(cost, weight_sum), ((&de_val, &lag), &weight)| {
                    let ti_val = ti_flat[(base + lag) as usize];
                    if ti_val.is_nan() {
                        (cost, weight_sum)
                    } else {
                        (
                            cost + weight * penalty_cost(penalty, offset, ncat, de_val, ti_val),
                            weight_sum + weight,
                        )
                    }
                },
            );
        if weight_sum > 0.0 {
            cost / weight_sum
        } else {
            f64::INFINITY
        }
    } else {
        de_sim
            .iter()
            .zip(lag_flat.iter())
            .zip(node_weights.iter())
            .fold(0.0_f64, |distance, ((&de_val, &lag), &weight)| {
                let ti_val = ti_flat[(base + lag) as usize];
                distance + weight * penalty_cost(penalty, offset, ncat, de_val, ti_val)
            })
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn continuous_candidate_distance<const BLOCK: bool>(
    base: i64,
    de_sim: ArrayView1<'_, f64>,
    ti_flat: ArrayView1<'_, f64>,
    lag_flat: ArrayView1<'_, i64>,
    node_weights: ArrayView1<'_, f64>,
    d_max: f64,
    p: f64,
    masked: bool,
) -> f64 {
    let (aggregate, weight_sum) = de_sim
        .iter()
        .zip(lag_flat.iter())
        .zip(node_weights.iter())
        .fold(
            (0.0_f64, 0.0_f64),
            |(aggregate, weight_sum), ((&de_val, &lag), &weight)| {
                let ti_val = ti_flat[(base + lag) as usize];
                if masked && ti_val.is_nan() {
                    (aggregate, weight_sum)
                } else {
                    let weighted_contribution = if p == 1.0 {
                        weight * (de_val - ti_val).abs() / d_max
                    } else if p == 2.0 {
                        let diff = (de_val - ti_val) / d_max;
                        weight * diff * diff
                    } else {
                        let diff = (de_val - ti_val).abs() / d_max;
                        weight * diff.powf(p)
                    };
                    (aggregate + weighted_contribution, weight_sum + weight)
                }
            },
        );

    let normalized = if masked {
        // Raw Rust block callers get infinity for an unordered weight sum.
        // Keep the scanner's existing nonpositive-only check.
        let no_support = if BLOCK {
            weight_sum.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
        } else {
            weight_sum <= 0.0
        };
        if no_support {
            return f64::INFINITY;
        }
        aggregate / weight_sum
    } else {
        aggregate
    };
    if p == 1.0 {
        normalized
    } else if p == 2.0 {
        normalized.sqrt()
    } else {
        normalized.powf(p.recip())
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn variation_candidate_distance(
    base: i64,
    de_sim: ArrayView1<'_, f64>,
    ti_flat: ArrayView1<'_, f64>,
    lag_flat: ArrayView1<'_, i64>,
    node_weights: ArrayView1<'_, f64>,
    d_max: f64,
    p: f64,
    masked: bool,
) -> f64 {
    let (de_sum, ti_sum, support_count) = de_sim.iter().zip(lag_flat.iter()).fold(
        (0.0_f64, 0.0_f64, 0_usize),
        |(de_sum, ti_sum, count), (&de_val, &lag)| {
            let ti_val = ti_flat[(base + lag) as usize];
            if masked && ti_val.is_nan() {
                (de_sum, ti_sum, count)
            } else {
                (de_sum + de_val, ti_sum + ti_val, count + 1)
            }
        },
    );
    if support_count == 0 {
        return f64::INFINITY;
    }
    let count = support_count as f64;
    let de_mean = de_sum / count;
    let ti_mean = ti_sum / count;
    let two_dmax = 2.0 * d_max;

    let (aggregate, weight_sum) = de_sim
        .iter()
        .zip(lag_flat.iter())
        .zip(node_weights.iter())
        .fold(
            (0.0_f64, 0.0_f64),
            |(aggregate, weight_sum), ((&de_val, &lag), &weight)| {
                let ti_val = ti_flat[(base + lag) as usize];
                if masked && ti_val.is_nan() {
                    (aggregate, weight_sum)
                } else {
                    let centered = ((de_val - de_mean) - (ti_val - ti_mean)) / two_dmax;
                    let contribution = if p == 1.0 {
                        centered.abs()
                    } else if p == 2.0 {
                        centered * centered
                    } else {
                        centered.abs().powf(p)
                    };
                    (aggregate + weight * contribution, weight_sum + weight)
                }
            },
        );

    let normalized = if masked {
        if weight_sum <= 0.0 || !weight_sum.is_finite() {
            return f64::INFINITY;
        }
        aggregate / weight_sum
    } else {
        aggregate
    };
    let distance = if p == 1.0 {
        normalized
    } else if p == 2.0 {
        normalized.sqrt()
    } else {
        normalized.powf(p.recip())
    };
    if masked {
        if distance.is_finite() {
            distance.min(1.0)
        } else {
            f64::INFINITY
        }
    } else if distance.is_nan() {
        distance
    } else {
        distance.min(1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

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
    fn categorical_rayon_matches_serial_for_thread_counts_and_sizes() {
        let n_lags = 16_usize;
        let de_sim = Array1::from_iter((0..n_lags).map(|index| (index % 3) as f64));
        let lag_flat = Array1::from_iter((0..n_lags).map(|index| index as i64));
        let weights = Array1::from_elem(n_lags, 1.0 / n_lags as f64);

        let mut thread_counts = vec![1_usize, 2, 4];
        thread_counts.push(
            std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1),
        );
        thread_counts.sort_unstable();
        thread_counts.dedup();

        for candidate_count in [1_usize, 7, 256, 4095, 4096, 4097] {
            let ti_flat = Array1::from_iter(
                (0..candidate_count * n_lags).map(|index| ((index / 5) % 3) as f64),
            );
            let base_flat =
                Array1::from_iter((0..candidate_count).map(|index| (index * n_lags) as i64));
            let expected = dist_block_categorical(
                de_sim.view(),
                ti_flat.view(),
                base_flat.view(),
                lag_flat.view(),
                weights.view(),
            );

            for &thread_count in &thread_counts {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(thread_count)
                    .build()
                    .expect("test Rayon pool");
                let actual = pool.install(|| {
                    dist_block_categorical_rayon(
                        de_sim.view(),
                        ti_flat.view(),
                        base_flat.view(),
                        lag_flat.view(),
                        weights.view(),
                    )
                });
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn categorical_masked_rayon_matches_serial_for_thread_counts() {
        let n_lags = 12_usize;
        let candidate_count = 513_usize;
        let de_sim = Array1::from_iter((0..n_lags).map(|index| (index % 4) as f64));
        let lag_flat = Array1::from_iter((0..n_lags).map(|index| index as i64));
        let weights = Array1::from_elem(n_lags, 1.0 / n_lags as f64);
        let ti_flat = Array1::from_iter((0..candidate_count * n_lags).map(|index| {
            if index % 17 == 0 {
                f64::NAN
            } else {
                ((index / 7) % 4) as f64
            }
        }));
        let base_flat =
            Array1::from_iter((0..candidate_count).map(|index| (index * n_lags) as i64));
        let expected = dist_block_categorical_masked(
            de_sim.view(),
            ti_flat.view(),
            base_flat.view(),
            lag_flat.view(),
            weights.view(),
        );

        let mut thread_counts = vec![1_usize, 2, 4];
        thread_counts.push(
            std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1),
        );
        thread_counts.sort_unstable();
        thread_counts.dedup();

        for thread_count in thread_counts {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(thread_count)
                .build()
                .expect("test Rayon pool");
            let actual = pool.install(|| {
                dist_block_categorical_masked_rayon(
                    de_sim.view(),
                    ti_flat.view(),
                    base_flat.view(),
                    lag_flat.view(),
                    weights.view(),
                )
            });
            assert_eq!(actual, expected);
        }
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
    }

    #[test]
    fn categorical_penalty_candidate_distance_hand_computed() {
        // de_sim=[0,1], matched TI values both 0 (ti_flat[base+lag]).
        let de_sim = array![0.0_f64, 1.0_f64];
        let ti_flat = array![0.0_f64, 0.0_f64];
        let lag_flat = array![0_i64, 1_i64];
        let weights = array![0.5_f64, 0.5_f64];
        let penalty = [0.0, 0.5, 0.3, 0.0]; // T[sim, ti], ncat=2
                                            // node0: 0.5 * T[0,0]=0 ; node1: 0.5 * T[1,0]=0.5*0.3=0.15 -> 0.15
        let d = categorical_penalty_candidate_distance(
            0,
            de_sim.view(),
            ti_flat.view(),
            lag_flat.view(),
            weights.view(),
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
            de_sim.view(),
            ti_flat.view(),
            lag_flat.view(),
            weights.view(),
            &penalty,
            0,
            2,
            false,
        );
        let plain = categorical_candidate_distance(
            0,
            de_sim.view(),
            ti_flat.view(),
            lag_flat.view(),
            weights.view(),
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
        let de_sim = array![0.0_f64, 2.0_f64];
        let ti_flat = array![f64::INFINITY, 1.0_f64];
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
        // A TI event containing infinity has an infinite mean; centering then
        // produces NaN. NumPy propagates that NaN through its final clamp.
        let de_sim = array![0.0_f64, 1.0_f64];
        let ti_flat = array![0.0_f64, f64::INFINITY];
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
}
