use ndarray::{ArrayView1, ArrayView2};

/// Validate a flattened candidate block once, before trusted numerical loops.
/// Signed bases/lags are allowed when their sums are valid. Bounds use i128
/// extrema, requiring O(B+n) index checks rather than the full candidate/event
/// product. Value validation also inspects the supplied TI buffer once.
pub(crate) fn validate_block_inputs(
    de: ArrayView1<'_, f64>,
    ti: ArrayView1<'_, f64>,
    bases: ArrayView1<'_, i64>,
    lags: ArrayView1<'_, i64>,
    weights: ArrayView1<'_, f64>,
    masked: bool,
    continuous: Option<(f64, f64)>,
) -> Result<(), String> {
    if de.len() != lags.len() || de.len() != weights.len() {
        return Err("MPS block event, lag and weight lengths must agree".into());
    }
    if de.iter().any(|v| !v.is_finite())
        || ti
            .iter()
            .any(|v| v.is_infinite() || (!masked && v.is_nan()))
    {
        return Err("MPS block values must be finite (masked TI values may be NaN)".into());
    }
    validate_weights(weights)?;
    if let Some((range, exponent)) = continuous {
        if !range.is_finite() || range <= 0.0 || !exponent.is_finite() || exponent <= 0.0 {
            return Err("MPS continuous range and exponent must be finite and positive".into());
        }
    }
    if let (Some(min_lag), Some(max_lag)) = (lags.iter().min(), lags.iter().max()) {
        for &base in bases.iter() {
            if (base as i128 + *min_lag as i128) < 0
                || (base as i128 + *max_lag as i128) >= ti.len() as i128
            {
                return Err("MPS flattened TI index out of bounds".into());
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_weights(weights: ArrayView1<'_, f64>) -> Result<(), String> {
    if weights.iter().any(|w| !w.is_finite() || *w < 0.0) || !weights.sum().is_finite() {
        return Err("MPS weights must be finite, nonnegative, with a finite sum".into());
    }
    Ok(())
}

/// Checked geometry for raw scans. The signature exposes flattened buffers,
/// not full TI axes; this proves flattened memory safety, not physical geometry.
pub(crate) fn validate_scan_geometry(
    lo: ArrayView1<'_, i64>,
    shape: ArrayView1<'_, i64>,
    strides: ArrayView1<'_, i64>,
    ti_size: usize,
    lags: ArrayView1<'_, i64>,
    threshold: f64,
) -> Result<(), String> {
    if lo.len() != shape.len() || lo.len() != strides.len() {
        return Err("MPS scan coordinate, window and stride dimensions must agree".into());
    }
    if !threshold.is_finite() || threshold < 0.0 {
        return Err("MPS scan threshold must be finite and nonnegative".into());
    }
    let mut size = 1_usize;
    let mut min_base = 0_i128;
    let mut max_base = 0_i128;
    for ((&lower, &extent), &stride) in lo.iter().zip(shape.iter()).zip(strides.iter()) {
        if extent < 0 || stride <= 0 {
            return Err("MPS scan sizes must be nonnegative and strides positive".into());
        }
        size = size
            .checked_mul(extent as usize)
            .filter(|&n| n <= i64::MAX as usize)
            .ok_or("MPS scan window size overflow")?;
        let upper = lower
            .checked_add(extent.saturating_sub(1))
            .ok_or("MPS scan coordinate overflow")?;
        let lower_term = lower as i128 * stride as i128;
        let upper_term = upper as i128 * stride as i128;
        // The trusted loop multiplies in i64 before adding terms.
        if lower_term < i64::MIN as i128 || upper_term > i64::MAX as i128 {
            return Err("MPS scan stride arithmetic overflow".into());
        }
        min_base = min_base
            .checked_add(lower_term)
            .ok_or("MPS scan index overflow")?;
        max_base = max_base
            .checked_add(upper_term)
            .ok_or("MPS scan index overflow")?;
    }
    if lo.is_empty() || size == 0 {
        return Ok(());
    }
    // Nonnegative coordinates prevent overflow in intermediate signed sums.
    if lo.iter().any(|&x| x < 0) || min_base < 0 || max_base >= ti_size as i128 {
        return Err("MPS scan candidate center out of bounds".into());
    }
    if let (Some(min_lag), Some(max_lag)) = (lags.iter().min(), lags.iter().max()) {
        if min_base + (*min_lag as i128) < 0 || max_base + (*max_lag as i128) >= ti_size as i128 {
            return Err("MPS scan event gather index out of bounds".into());
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_scan_inputs(
    lo: ArrayView1<'_, i64>,
    shape: ArrayView1<'_, i64>,
    threshold: f64,
    ti: ArrayView2<'_, f64>,
    strides: ArrayView1<'_, i64>,
    rows: ArrayView1<'_, i64>,
    offsets: ArrayView1<'_, i64>,
    de: ArrayView1<'_, f64>,
    lags: ArrayView1<'_, i64>,
    weights: ArrayView1<'_, f64>,
    variable_weights: ArrayView1<'_, f64>,
    metrics: ArrayView1<'_, i64>,
    has_nan: ArrayView1<'_, u8>,
    ranges: ArrayView1<'_, f64>,
    exponents: ArrayView1<'_, f64>,
    penalty: ArrayView1<'_, f64>,
    penalty_offsets: ArrayView1<'_, i64>,
    penalty_ncat: ArrayView1<'_, i64>,
    targets: ArrayView1<'_, i64>,
) -> Result<(), String> {
    validate_scan_geometry(lo, shape, strides, ti.ncols(), lags, threshold)?;
    let n = rows.len();
    if offsets.len() != n + 1
        || [
            variable_weights.len(),
            metrics.len(),
            has_nan.len(),
            ranges.len(),
            exponents.len(),
            penalty_offsets.len(),
            penalty_ncat.len(),
        ]
        .iter()
        .any(|&len| len != n)
        || de.len() != lags.len()
        || de.len() != weights.len()
    {
        return Err("MPS scan descriptor/event lengths must agree".into());
    }
    if offsets[0] != 0
        || offsets[n] != de.len() as i64
        || offsets.iter().any(|&x| x < 0 || x as usize > de.len())
        || offsets
            .iter()
            .zip(offsets.iter().skip(1))
            .any(|(a, b)| a > b)
    {
        return Err("MPS scan event offsets must partition the event arrays".into());
    }
    if rows
        .iter()
        .chain(targets.iter())
        .any(|&r| r < 0 || r as usize >= ti.nrows())
    {
        return Err("MPS scan TI row out of bounds".into());
    }
    if de.iter().any(|x| !x.is_finite()) || ti.iter().any(|x| x.is_infinite()) {
        return Err("MPS scan event values must be finite; TI may contain NaN".into());
    }
    validate_weights(weights)?;
    validate_weights(variable_weights)?;
    validate_metric_descriptors(
        metrics,
        ranges,
        exponents,
        penalty,
        penalty_offsets,
        penalty_ncat,
    )?;
    for (v, &row) in rows.iter().enumerate() {
        if has_nan[v] == 0 && ti.row(row as usize).iter().any(|x| x.is_nan()) {
            return Err("MPS scan missingness flag does not match TI row".into());
        }
    }
    Ok(())
}

pub(crate) fn validate_metric_descriptors(
    metrics: ArrayView1<'_, i64>,
    ranges: ArrayView1<'_, f64>,
    exponents: ArrayView1<'_, f64>,
    penalty: ArrayView1<'_, f64>,
    offsets: ArrayView1<'_, i64>,
    ncat: ArrayView1<'_, i64>,
) -> Result<(), String> {
    for v in 0..metrics.len() {
        if !(0..=3).contains(&metrics[v]) {
            return Err("MPS metric kind must be 0, 1, 2 or 3".into());
        }
        if !ranges[v].is_finite()
            || ranges[v] <= 0.0
            || !exponents[v].is_finite()
            || exponents[v] <= 0.0
        {
            return Err("MPS ranges and exponents must be finite and positive".into());
        }
        if offsets[v] < 0 || ncat[v] < 0 {
            return Err("MPS penalty descriptors must be nonnegative".into());
        }
        if metrics[v] == 3 {
            let count = ncat[v] as usize;
            let end = count
                .checked_mul(count)
                .and_then(|x| (offsets[v] as usize).checked_add(x))
                .ok_or("MPS penalty size overflow")?;
            if count == 0 || end > penalty.len() {
                return Err("MPS penalty block is empty or too short".into());
            }
            for i in 0..count {
                for j in 0..count {
                    let cost = penalty[offsets[v] as usize + i * count + j];
                    if !cost.is_finite() || !(0.0..=1.0).contains(&cost) || (i == j && cost != 0.0)
                    {
                        return Err(
                            "MPS penalty costs must be finite in [0,1], with zero diagonal".into(),
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn block_validator_checks_combined_signed_indices_and_lengths() {
        let event = array![0.];
        let ti = array![0.];
        let weight = array![1.];
        assert!(validate_block_inputs(
            event.view(),
            ti.view(),
            array![-1].view(),
            array![1].view(),
            weight.view(),
            false,
            None
        )
        .is_ok());
        assert!(validate_block_inputs(
            event.view(),
            ti.view(),
            array![i64::MAX].view(),
            array![1].view(),
            weight.view(),
            false,
            None
        )
        .is_err());
        assert!(validate_block_inputs(
            event.view(),
            ti.view(),
            array![0].view(),
            array![].view(),
            weight.view(),
            false,
            None
        )
        .is_err());
    }
}
