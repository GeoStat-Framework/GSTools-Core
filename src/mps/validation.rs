use super::MpsError;
use ndarray::ArrayView1;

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
) -> Result<(), MpsError> {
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
    validate_weights(weights.iter().copied())?;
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

pub(crate) fn validate_weights(weights: impl IntoIterator<Item = f64>) -> Result<(), MpsError> {
    let mut sum = 0.0_f64;
    for weight in weights {
        if !weight.is_finite() || weight < 0.0 {
            return Err("MPS weights must be finite, nonnegative, with a finite sum".into());
        }
        sum += weight;
    }
    if !sum.is_finite() {
        return Err("MPS weights must be finite, nonnegative, with a finite sum".into());
    }
    Ok(())
}

pub(crate) fn validate_penalty(
    penalty: ArrayView1<'_, f64>,
    offset: usize,
    count: usize,
) -> Result<(), MpsError> {
    let end = count
        .checked_mul(count)
        .and_then(|size| offset.checked_add(size))
        .ok_or("MPS penalty size overflow")?;
    if count == 0 || end > penalty.len() {
        return Err("MPS penalty block is empty or too short".into());
    }
    for i in 0..count {
        for j in 0..count {
            let cost = penalty[offset + i * count + j];
            if !cost.is_finite() || !(0.0..=1.0).contains(&cost) || (i == j && cost != 0.0) {
                return Err("MPS penalty costs must be finite in [0,1], with zero diagonal".into());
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
