use super::{c_strides, flat_index_iter, PassMode};
use ndarray::{s, Array1, ArrayView1, ArrayView2, ArrayView3, Axis};

fn checked_shape_size(shape: ArrayView1<'_, i64>) -> Result<usize, String> {
    if shape.is_empty() || shape.iter().any(|&s| s <= 0) {
        return Err("MPS dimensions must be nonempty and positive".into());
    }
    shape.iter().try_fold(1_usize, |size, &s| {
        size.checked_mul(s as usize)
            .filter(|&n| n <= i64::MAX as usize)
            .ok_or_else(|| "MPS shape product overflow".into())
    })
}

#[allow(clippy::too_many_arguments)]
fn validate_engine_configuration(
    ti_shape: ArrayView1<'_, i64>,
    sim_shape: ArrayView1<'_, i64>,
    fields: ArrayView2<'_, f64>,
    conditioned: ArrayView2<'_, u8>,
    path: ArrayView2<'_, i64>,
    offsets: ArrayView2<'_, i64>,
    matrices: ArrayView3<'_, f64>,
    neighbors: ArrayView1<'_, i64>,
    radius: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    metrics: ArrayView1<'_, i64>,
    ranges: ArrayView1<'_, f64>,
    exponents: ArrayView1<'_, f64>,
    penalty: ArrayView1<'_, f64>,
    penalty_offsets: ArrayView1<'_, i64>,
    penalty_ncat: ArrayView1<'_, i64>,
    distance_power: ArrayView1<'_, f64>,
    cond_weight: ArrayView1<'_, f64>,
    threshold: f64,
    scan_fraction: f64,
    cleanup: bool,
    active_mask: Option<ArrayView1<'_, u8>>,
) -> Result<(), String> {
    if ti_shape.len() != sim_shape.len() {
        return Err("MPS TI and simulation dimensionality must agree".into());
    }
    if neighbors.iter().any(|&n| n <= 0) {
        return Err("MPS neighbor counts must be positive".into());
    }
    if radius
        .iter()
        .any(|r| !r.is_nan() && (!r.is_finite() || *r <= 0.0))
    {
        return Err("MPS radii must be positive finite values or NaN (unlimited)".into());
    }
    crate::mps::validate_weights(weights)?;
    crate::mps::validate_metric_descriptors(
        metrics,
        ranges,
        exponents,
        penalty,
        penalty_offsets,
        penalty_ncat,
    )?;
    if distance_power
        .iter()
        .chain(cond_weight.iter())
        .any(|&v| !v.is_finite() || v < 0.0)
        || !threshold.is_finite()
        || threshold < 0.0
        || !scan_fraction.is_finite()
        || scan_fraction <= 0.0
    {
        return Err("MPS threshold/weighting parameters and scan fraction are invalid".into());
    }
    if let Some(mask) = active_mask {
        if mask.len() != fields.ncols() || mask.iter().any(|&v| v > 1) {
            return Err("MPS active mask must be boolean and match the flattened grid".into());
        }
        let strides = c_strides(sim_shape);
        for coords in path.rows() {
            let flat = flat_index_iter(coords.iter().copied(), &strides);
            if mask[flat] == 0 {
                return Err("MPS path must not visit inactive cells".into());
            }
        }
    }
    for ((variable, flat), value) in fields.indexed_iter() {
        let active = active_mask.is_none_or(|mask| mask[flat] != 0);
        if !active && (!value.is_nan() || conditioned[(variable, flat)] != 0) {
            return Err("MPS inactive fields must be NaN and cannot be conditioned".into());
        }
        if value.is_infinite() || (cleanup && active && !value.is_finite()) {
            return Err("MPS initial fields contain invalid nonfinite values".into());
        }
    }
    if conditioned
        .iter()
        .zip(fields.iter())
        .any(|(&hard, &value)| hard > 1 || (hard != 0 && !value.is_finite()))
    {
        return Err("MPS hard mask must be boolean and hard values finite".into());
    }
    let mut seen = std::collections::HashSet::with_capacity(path.nrows());
    for row in path.rows() {
        if !seen.insert(row.to_vec()) {
            return Err("MPS path must not contain duplicate nodes".into());
        }
    }
    if !cleanup {
        let strides = c_strides(sim_shape);
        let scheduled: std::collections::HashSet<usize> = path
            .rows()
            .into_iter()
            .map(|row| flat_index_iter(row.iter().copied(), &strides))
            .collect();
        for (variable, row) in fields.rows().into_iter().enumerate() {
            for (flat, value) in row.iter().enumerate() {
                if value.is_nan()
                    && active_mask.is_none_or(|mask| mask[flat] != 0)
                    && !scheduled.contains(&flat)
                {
                    return Err(format!("MPS undefined initial value for variable {variable} is absent from the path"));
                }
            }
        }
    }
    let max_shape = sim_shape.iter().copied().max().unwrap_or(1) as i128;
    let mut max_offsets = vec![0_f64; sim_shape.len()];
    let mut previous_norm = -1_f64;
    for row in offsets.rows() {
        let mut norm = 0_f64;
        if row.iter().all(|&x| x == 0) {
            return Err("MPS neighbor offsets must be nonzero".into());
        }
        for (axis, &x) in row.iter().enumerate() {
            if (x as i128).abs() + max_shape > i64::MAX as i128 / 4 {
                return Err("MPS neighbor offset arithmetic overflow".into());
            }
            max_offsets[axis] = max_offsets[axis].max((x as f64).abs());
            norm += (x as f64) * (x as f64);
        }
        if norm < previous_norm {
            return Err("MPS neighbor offsets must be ordered by distance".into());
        }
        previous_norm = norm;
    }
    if matrices.iter().any(|v| !v.is_finite()) {
        return Err("MPS lag transforms must be finite".into());
    }
    // Bounds keep rounded transformed offsets, their spread and subsequent
    // signed flattened arithmetic representable, before any worker runs.
    let stride_sum: f64 = c_strides(ti_shape).iter().map(|&s| s as f64).sum();
    let stationary_bound: f64 = max_offsets
        .iter()
        .zip(c_strides(ti_shape).iter())
        .map(|(&offset, &stride)| offset * stride as f64)
        .sum();
    if stationary_bound > i64::MAX as f64 / 4.0 {
        return Err("MPS flattened lag arithmetic overflow".into());
    }
    for matrix in matrices.outer_iter() {
        for row in matrix.rows() {
            let bound: f64 = row
                .iter()
                .zip(max_offsets.iter())
                .map(|(&a, &b)| a.abs() * b)
                .sum();
            if !bound.is_finite() || bound * stride_sum > i64::MAX as f64 / 4.0 {
                return Err("MPS transformed lag arithmetic overflow".into());
            }
        }
    }
    Ok(())
}

/// Validate the *contents* (not just the shapes) that the engines will index
/// or that must be finite, returning a controlled error instead of letting a
/// later out-of-bounds access can panic. NaN is the legitimate missing-value
/// marker and is allowed; only
/// infinities are rejected in the TI data.
fn validate_engine_inputs(
    path: ArrayView2<'_, i64>,
    sim_shape: ArrayView1<'_, i64>,
    u_start: ArrayView1<'_, f64>,
    u_fallback: ArrayView2<'_, f64>,
    ti: ArrayView2<'_, f64>,
    zone_ti: ArrayView2<'_, f64>,
) -> Result<(), String> {
    for coords in path.rows() {
        for axis in 0..sim_shape.len() {
            if coords[axis] < 0 || coords[axis] >= sim_shape[axis] {
                return Err("MPS path coordinate out of simulation-grid bounds".to_owned());
            }
        }
    }
    if u_start
        .iter()
        .chain(u_fallback.iter())
        .any(|&u| !(0.0..1.0).contains(&u))
    {
        return Err("MPS random uniforms must lie in [0, 1)".to_owned());
    }
    if ti.iter().chain(zone_ti.iter()).any(|&v| v.is_infinite()) {
        return Err("MPS training image contains a non-finite (infinite) value".to_owned());
    }
    Ok(())
}

/// Validated view and missing-data metadata for one training image.
pub(super) struct Domain<'a> {
    pub(super) ti: ArrayView2<'a, f64>,
    pub(super) shape: ArrayView1<'a, i64>,
    pub(super) d_max: ArrayView1<'a, f64>,
    pub(super) finite_all: Vec<usize>,
    pub(super) ti_has_nan: bool,
    pub(super) has_nan: Array1<u8>,
}

/// Domain 0 is the primary TI. The remaining domains borrow slices of the
/// packed zone buffers. Validate every slice before computing missingness.
#[allow(clippy::too_many_arguments)]
fn build_domains<'a>(
    ti: ArrayView2<'a, f64>,
    ti_shape: ArrayView1<'a, i64>,
    d_max: ArrayView1<'a, f64>,
    zone_ti: ArrayView2<'a, f64>,
    zone_offsets: ArrayView1<'_, i64>,
    zone_shapes: ArrayView2<'a, i64>,
    zone_d_max: ArrayView2<'a, f64>,
    variable_count: usize,
) -> Result<Vec<Domain<'a>>, String> {
    if zone_offsets.is_empty()
        || zone_offsets[0] != 0
        || zone_offsets
            .iter()
            .any(|&x| x < 0 || x as usize > zone_ti.ncols())
        || zone_offsets[zone_offsets.len() - 1] as usize != zone_ti.ncols()
        || zone_d_max.iter().any(|x| !x.is_finite() || *x <= 0.0)
    {
        return Err("invalid MPS zone offsets or ranges".into());
    }
    let n_zones = zone_offsets.len().saturating_sub(1);
    if zone_shapes.dim() != (n_zones, ti_shape.len())
        || zone_d_max.dim() != (n_zones, variable_count)
        || (n_zones > 0 && zone_ti.nrows() != variable_count)
    {
        return Err("inconsistent MPS zone array shapes".to_owned());
    }
    let mut views = Vec::with_capacity(n_zones + 1);
    views.push((ti, ti_shape, d_max));
    for zone in 0..n_zones {
        let lo = zone_offsets[zone] as usize;
        let hi = zone_offsets[zone + 1] as usize;
        let shape = zone_shapes.index_axis_move(Axis(0), zone);
        if hi < lo || hi > zone_ti.ncols() || (hi - lo) != checked_shape_size(shape)? {
            return Err("inconsistent MPS zone TI offsets/shape".to_owned());
        }
        views.push((
            zone_ti.slice_move(s![.., lo..hi]),
            shape,
            zone_d_max.index_axis_move(Axis(0), zone),
        ));
    }
    views
        .into_iter()
        .map(|(ti, shape, d_max)| {
            let ti_has_nan = ti.iter().any(|value| value.is_nan());
            let finite_all: Vec<usize> = (0..ti.ncols())
                .filter(|&flat| (0..variable_count).all(|v| !ti[(v, flat)].is_nan()))
                .collect();
            if ti_has_nan && finite_all.is_empty() {
                return Err("training image has no jointly defined cell".to_owned());
            }
            let has_nan = Array1::from_iter(
                (0..variable_count)
                    .map(|v| u8::from((0..ti.ncols()).any(|flat| ti[(v, flat)].is_nan()))),
            );
            Ok(Domain {
                ti,
                shape,
                d_max,
                finite_all,
                ti_has_nan,
                has_nan,
            })
        })
        .collect()
}

pub(super) struct PassInputs<'a> {
    pub(super) ti: ArrayView2<'a, f64>,
    pub(super) ti_shape: ArrayView1<'a, i64>,
    pub(super) fields: ArrayView2<'a, f64>,
    pub(super) conditioned: ArrayView2<'a, u8>,
    pub(super) sim_shape: ArrayView1<'a, i64>,
    pub(super) path: ArrayView2<'a, i64>,
    pub(super) lag_matrices: ArrayView3<'a, f64>,
    pub(super) u_start: ArrayView1<'a, f64>,
    pub(super) u_fallback: ArrayView2<'a, f64>,
    pub(super) offsets: ArrayView2<'a, i64>,
    pub(super) n_neighbors: ArrayView1<'a, i64>,
    pub(super) max_radius: ArrayView1<'a, f64>,
    pub(super) variable_weights: ArrayView1<'a, f64>,
    pub(super) metric_kinds: ArrayView1<'a, i64>,
    pub(super) has_nan: ArrayView1<'a, u8>,
    pub(super) d_max: ArrayView1<'a, f64>,
    pub(super) p_norm: ArrayView1<'a, f64>,
    pub(super) penalty_flat: ArrayView1<'a, f64>,
    pub(super) penalty_offsets: ArrayView1<'a, i64>,
    pub(super) penalty_ncat: ArrayView1<'a, i64>,
    pub(super) threshold: f64,
    pub(super) scan_fraction: f64,
    pub(super) random_scan: bool,
    pub(super) distance_power: ArrayView1<'a, f64>,
    pub(super) cond_weight: ArrayView1<'a, f64>,
    pub(super) partial_boundary: bool,
    pub(super) zone_ti: ArrayView2<'a, f64>,
    pub(super) zone_offsets: ArrayView1<'a, i64>,
    pub(super) zone_shapes: ArrayView2<'a, i64>,
    pub(super) zone_d_max: ArrayView2<'a, f64>,
    pub(super) node_domain: ArrayView1<'a, i64>,
    pub(super) active_mask: Option<ArrayView1<'a, u8>>,
}

impl<'a> PassInputs<'a> {
    pub(super) fn prepare(&self, mode: PassMode) -> Result<Vec<Domain<'a>>, String> {
        let Self {
            ti,
            ti_shape,
            fields,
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
            distance_power,
            cond_weight,
            zone_ti,
            zone_offsets,
            zone_shapes,
            zone_d_max,
            node_domain,
            active_mask,
            ..
        } = *self;
        let variable_count = ti.nrows();
        let ti_size = checked_shape_size(ti_shape)?;
        let sg_size = checked_shape_size(sim_shape)?;
        if variable_count == 0
            || ti.ncols() != ti_size
            || fields.dim() != (variable_count, sg_size)
            || conditioned.dim() != fields.dim()
            || path.ncols() != sim_shape.len()
            || (!lag_matrices.is_empty()
                && lag_matrices.dim() != (path.nrows(), sim_shape.len(), sim_shape.len()))
            || u_start.len() != path.nrows()
            || u_fallback.dim() != (path.nrows(), sim_shape.len())
            || offsets.ncols() != sim_shape.len()
            || n_neighbors.len() != variable_count
            || max_radius.len() != variable_count
            || variable_weights.len() != variable_count
            || metric_kinds.len() != variable_count
            || has_nan.len() != variable_count
            || d_max.len() != variable_count
            || p_norm.len() != variable_count
            || distance_power.len() != variable_count
            || cond_weight.len() != variable_count
            || penalty_offsets.len() != variable_count
            || penalty_ncat.len() != variable_count
            || node_domain.len() != path.nrows()
        {
            return Err(match mode {
                PassMode::Simulation => "inconsistent MPS simulation-engine array shapes",
                PassMode::Cleanup => "inconsistent MPS cleanup-engine array shapes",
            }
            .to_owned());
        }
        validate_engine_inputs(path, sim_shape, u_start, u_fallback, ti, zone_ti)?;
        validate_engine_configuration(
            ti_shape,
            sim_shape,
            fields,
            conditioned,
            path,
            offsets,
            lag_matrices,
            n_neighbors,
            max_radius,
            variable_weights,
            metric_kinds,
            d_max,
            p_norm,
            penalty_flat,
            penalty_offsets,
            penalty_ncat,
            distance_power,
            cond_weight,
            threshold,
            scan_fraction,
            mode.is_cleanup(),
            active_mask,
        )?;

        // Domain 0 is the primary TI. Every path node supplies a domain ID.
        let n_zones = zone_offsets.len().saturating_sub(1);
        if node_domain.iter().any(|&d| d < 0 || d as usize > n_zones) {
            return Err("inconsistent MPS zone array shapes".to_owned());
        }
        build_domains(
            ti,
            ti_shape,
            d_max,
            zone_ti,
            zone_offsets,
            zone_shapes,
            zone_d_max,
            variable_count,
        )
    }
}
