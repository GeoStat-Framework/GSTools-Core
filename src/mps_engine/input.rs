use super::schedule::{OffsetTable, PositionMap};
use super::{c_strides, PassMode};
use crate::mps::{contiguous_slice, Metric, MpsError};
use ndarray::{s, ArrayView1, ArrayView2, ArrayView3, Axis};
use std::borrow::Cow;

/// Number of cells of a grid. Every accepted shape has a cell count, and so
/// every extent, that fits `i64`, which the signed lag arithmetic relies on.
fn checked_shape_size(shape: ArrayView1<'_, usize>) -> Result<usize, MpsError> {
    if shape.is_empty() || shape.iter().any(|&s| s == 0) {
        return Err("MPS dimensions must be nonempty and positive".into());
    }
    shape.iter().try_fold(1_usize, |size, &extent| {
        size.checked_mul(extent)
            .filter(|&n| i64::try_from(n).is_ok())
            .ok_or_else(|| "MPS shape product overflow".into())
    })
}

/// Validate configuration and return the visit position of every scheduled cell.
fn validate_engine_configuration(
    inputs: &PassInputs<'_>,
    fields: ArrayView2<'_, f64>,
    mode: PassMode,
    path_flat: &[usize],
) -> Result<PositionMap, MpsError> {
    let PassInputs {
        training:
            TrainingImages {
                shape: ti_shape,
                ranges,
                ..
            },
        grid:
            Grid {
                shape: sim_shape,
                conditioned,
                active_mask,
            },
        path: PathInputs { lag_matrices, .. },
        variables: Variables { configs, penalty },
        search:
            SearchParams {
                threshold,
                scan_fraction,
                ..
            },
        offsets,
    } = *inputs;
    let cleanup = mode.is_cleanup();
    if ti_shape.len() != sim_shape.len() {
        return Err("MPS TI and simulation dimensionality must agree".into());
    }
    if configs.iter().any(|config| config.n_neighbors == 0) {
        return Err("MPS neighbor counts must be positive".into());
    }
    if configs.iter().any(|config| {
        config
            .max_radius
            .is_some_and(|r| !r.is_finite() || r <= 0.0)
    }) {
        return Err("MPS radii must be positive finite values or None (unlimited)".into());
    }
    crate::mps::validate_weights(configs.iter().map(|config| config.weight))?;
    for (config, &range) in configs.iter().zip(ranges.iter()) {
        let exponent = match config.metric {
            Metric::Lp { p } | Metric::Variation { p } => p,
            _ => 1.0,
        };
        if !range.is_finite() || range <= 0.0 || !exponent.is_finite() || exponent <= 0.0 {
            return Err("MPS ranges and exponents must be finite and positive".into());
        }
        if let Metric::CategoricalPenalty { offset, ncat } = config.metric {
            crate::mps::validate_penalty(penalty, offset, ncat)?;
        }
    }
    if configs.iter().any(|config| {
        !config.distance_power.is_finite()
            || config.distance_power < 0.0
            || !config.cond_weight.is_finite()
            || config.cond_weight < 0.0
    }) || !threshold.is_finite()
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
        if path_flat.iter().any(|&flat| mask[flat] == 0) {
            return Err("MPS path must not visit inactive cells".into());
        }
    }
    // One pass over the cells. Each check keeps its first failure in
    // (variable, cell) order, and the errors are reported in a fixed order.
    let positions = PositionMap::new(path_flat, fields.ncols());
    let mut field_error = None;
    let mut hard_error = false;
    let mut unscheduled = None;
    for ((variable, flat), &value) in fields.indexed_iter() {
        let hard = conditioned[(variable, flat)];
        let active = active_mask.is_none_or(|mask| mask[flat] != 0);
        if field_error.is_none() {
            if !active && (!value.is_nan() || hard != 0) {
                field_error = Some("MPS inactive fields must be NaN and cannot be conditioned");
            } else if value.is_infinite() || (cleanup && active && !value.is_finite()) {
                field_error = Some("MPS initial fields contain invalid nonfinite values");
            }
        }
        hard_error |= hard > 1 || (hard != 0 && !value.is_finite());
        if !cleanup
            && unscheduled.is_none()
            && value.is_nan()
            && active
            && positions
                .as_ref()
                .is_some_and(|map| map.get(flat).is_none())
        {
            unscheduled = Some(variable);
        }
    }
    if let Some(message) = field_error {
        return Err(message.into());
    }
    if hard_error {
        return Err("MPS hard mask must be boolean and hard values finite".into());
    }
    let positions = positions.ok_or("MPS path must not contain duplicate nodes")?;
    if let Some(variable) = unscheduled {
        return Err(format!(
            "MPS undefined initial value for variable {variable} is absent from the path"
        )
        .into());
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
    if lag_matrices.is_some_and(|matrices| matrices.iter().any(|v| !v.is_finite())) {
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
    for matrix in lag_matrices
        .iter()
        .flat_map(|matrices| matrices.outer_iter())
    {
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
    Ok(positions)
}

/// Validate path coordinates and uniforms, then flatten the path once.
fn validate_path(inputs: &PassInputs<'_>, grid_strides: &[usize]) -> Result<Vec<usize>, MpsError> {
    let PathInputs {
        coords: path,
        u_start,
        u_fallback,
        ..
    } = inputs.path;
    let sim_shape = inputs.grid.shape;
    let out_of_bounds = || MpsError::from("MPS path coordinate out of simulation-grid bounds");
    let path_flat = path
        .rows()
        .into_iter()
        .map(|coords| {
            coords
                .iter()
                .zip(sim_shape.iter())
                .zip(grid_strides)
                .try_fold(0_usize, |flat, ((&coordinate, &extent), &stride)| {
                    let coordinate = usize::try_from(coordinate).ok().filter(|&c| c < extent)?;
                    flat.checked_add(coordinate.checked_mul(stride)?)
                })
                .ok_or_else(out_of_bounds)
        })
        .collect::<Result<Vec<_>, _>>()?;
    if u_start
        .iter()
        .chain(u_fallback.iter())
        .any(|&u| !(0.0..1.0).contains(&u))
    {
        return Err("MPS random uniforms must lie in [0, 1)".into());
    }
    Ok(path_flat)
}

/// Validated view and missing-data metadata for one training image.
pub(super) struct Domain<'a> {
    pub(super) strides: Vec<i64>,
    pub(super) size: usize,
    pub(super) ti: ArrayView2<'a, f64>,
    pub(super) shape: ArrayView1<'a, usize>,
    pub(super) d_max: ArrayView1<'a, f64>,
    /// Jointly defined cells in ascending flat order; `None` for a complete TI.
    pub(super) joint_valid: Option<Vec<usize>>,
    /// Whether each variable's row contains a missing value.
    pub(super) has_nan: Vec<bool>,
}

/// Domain 0 is the primary TI. The remaining domains borrow slices of the
/// packed zone buffers. Validate every slice, then read each domain once in
/// logical row-major order to reject infinities and record missing values.
fn build_domains<'a>(training: TrainingImages<'a>) -> Result<Vec<Domain<'a>>, MpsError> {
    let TrainingImages {
        rows: ti,
        shape: ti_shape,
        ranges: d_max,
        zones,
    } = training;
    let variable_count = ti.nrows();
    let mut views = vec![(ti, ti_shape, d_max)];
    if let Some(ZoneInputs {
        rows: zone_ti,
        offsets: zone_offsets,
        shapes: zone_shapes,
        ranges: zone_d_max,
    }) = zones
    {
        let offsets = zone_offsets
            .iter()
            .map(|&x| {
                usize::try_from(x)
                    .ok()
                    .filter(|&index| index <= zone_ti.ncols())
            })
            .collect::<Option<Vec<_>>>();
        let Some(offsets) = offsets.filter(|offsets| {
            offsets.first() == Some(&0)
                && offsets.last() == Some(&zone_ti.ncols())
                && zone_d_max.iter().all(|x| x.is_finite() && *x > 0.0)
        }) else {
            return Err("invalid MPS zone offsets or ranges".into());
        };
        let n_zones = zone_offsets.len().saturating_sub(1);
        if zone_shapes.dim() != (n_zones, ti_shape.len())
            || zone_d_max.dim() != (n_zones, variable_count)
            || zone_ti.nrows() != variable_count
        {
            return Err("inconsistent MPS zone array shapes".into());
        }
        for zone in 0..n_zones {
            let (lo, hi) = (offsets[zone], offsets[zone + 1]);
            let shape = zone_shapes.index_axis_move(Axis(0), zone);
            if hi < lo || hi > zone_ti.ncols() || (hi - lo) != checked_shape_size(shape)? {
                return Err("inconsistent MPS zone TI offsets/shape".into());
            }
            views.push((
                zone_ti.slice_move(s![.., lo..hi]),
                shape,
                zone_d_max.index_axis_move(Axis(0), zone),
            ));
        }
    }
    views
        .into_iter()
        .map(|(ti, shape, d_max)| {
            let size = ti.ncols();
            let mut has_nan = vec![false; variable_count];
            let mut missing: Option<Vec<bool>> = None;
            for (row, row_has_nan) in ti.rows().into_iter().zip(has_nan.iter_mut()) {
                for (flat, &value) in row.iter().enumerate() {
                    if value.is_nan() {
                        *row_has_nan = true;
                        missing.get_or_insert_with(|| vec![false; size])[flat] = true;
                    } else if value.is_infinite() {
                        return Err(
                            "MPS training image contains a non-finite (infinite) value".into()
                        );
                    }
                }
            }
            let joint_valid =
                missing.map(|missing| (0..size).filter(|&flat| !missing[flat]).collect::<Vec<_>>());
            if joint_valid.as_ref().is_some_and(Vec::is_empty) {
                return Err("training image has no jointly defined cell".into());
            }
            let strides = c_strides(shape)
                .into_iter()
                .map(i64::try_from)
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| "MPS shape product overflow")?;
            Ok(Domain {
                strides,
                size,
                ti,
                shape,
                d_max,
                joint_valid,
                has_nan,
            })
        })
        .collect()
}

/// Packed training images and ranges for domains 1 and above.
#[derive(Clone, Copy)]
pub struct ZoneInputs<'a> {
    /// TI rows in variable order, with zone columns concatenated.
    pub rows: ArrayView2<'a, f64>,
    /// Cumulative column offsets, starting at zero and covering all columns.
    pub offsets: ArrayView1<'a, i64>,
    /// One positive C-order grid shape per zone.
    pub shapes: ArrayView2<'a, usize>,
    /// One row of normalization ranges per zone.
    pub ranges: ArrayView2<'a, f64>,
}

/// Primary training image (domain zero) and optional additional domains.
#[derive(Clone, Copy)]
pub struct TrainingImages<'a> {
    /// Training image as one flattened C-order row per variable.
    pub rows: ArrayView2<'a, f64>,
    /// Positive training-grid dimensions.
    pub shape: ArrayView1<'a, usize>,
    /// Per-variable normalization range in the primary domain.
    pub ranges: ArrayView1<'a, f64>,
    /// Additional packed training images, if supplied.
    pub zones: Option<ZoneInputs<'a>>,
}

/// Simulation-grid inputs for one pass.
#[derive(Clone, Copy)]
pub struct Grid<'a> {
    /// Positive grid dimensions in coordinate order.
    pub shape: ArrayView1<'a, usize>,
    /// Hard-conditioning mask, one C-order row per variable like the fields.
    pub conditioned: ArrayView2<'a, u8>,
    /// Optional flat active-cell mask, with bytes restricted to zero and one.
    pub active_mask: Option<ArrayView1<'a, u8>>,
}

/// Nodes and their preassigned random draws and geometry.
#[derive(Clone, Copy)]
pub struct PathInputs<'a> {
    /// Unique visited grid coordinates, in visit order.
    pub coords: ArrayView2<'a, i64>,
    /// One scan-start uniform per visit.
    pub u_start: ArrayView1<'a, f64>,
    /// One fallback uniform per visit and axis.
    pub u_fallback: ArrayView2<'a, f64>,
    /// Domain index per visit, zero for the primary training image.
    pub domain: ArrayView1<'a, i64>,
    /// Optional SG-to-TI transforms with shape (visits, dim, dim).
    pub lag_matrices: Option<ArrayView3<'a, f64>>,
}

/// Variable settings in the same row order as the grid and training images.
#[derive(Clone, Copy)]
pub struct Variables<'a> {
    /// One descriptor per variable.
    pub configs: &'a [VariableConfig],
    /// Packed row-major penalty matrices referenced by categorical metrics.
    pub penalty: ArrayView1<'a, f64>,
}

/// Search and scheduling controls for one pass.
#[derive(Clone, Copy)]
pub struct SearchParams {
    /// Zero for best-candidate search with exact-match early exit.
    pub threshold: f64,
    /// Fraction of a domain searched before the window caps the budget.
    pub scan_fraction: f64,
    /// Use a seeded random candidate prefix.
    pub random_scan: bool,
    /// Start with the partial window policy.
    pub partial_boundary: bool,
    /// Requested number of workers, subject to the small-path cutoff. `None`
    /// uses the size of the current Rayon pool, as the other Core functions do.
    pub num_threads: Option<usize>,
}

/// One variable's scoring and neighbourhood settings.
#[derive(Clone)]
pub struct VariableConfig {
    /// Positive maximum number of neighbours.
    pub n_neighbors: usize,
    /// Positive search radius in grid units, or unlimited.
    pub max_radius: Option<f64>,
    /// Weight in the combined event distance.
    pub weight: f64,
    /// Distance metric. Normalization ranges come from the selected domain.
    pub metric: Metric,
    /// Spatial event-weight exponent.
    pub distance_power: f64,
    /// Weight multiplier for hard conditioning data.
    pub cond_weight: f64,
}

pub(super) struct PreparedPass<'a> {
    pub(super) grid_strides: Vec<usize>,
    /// C-order grid index of each visit.
    pub(super) path_flat: Vec<usize>,
    /// Visit position of each scheduled grid cell.
    pub(super) positions: PositionMap,
    /// Training domain of each visit.
    pub(super) path_domain: Vec<usize>,
    pub(super) domains: Vec<Domain<'a>>,
    pub(super) variables: &'a [VariableConfig],
    pub(super) penalty: Cow<'a, [f64]>,
    pub(super) grid: Grid<'a>,
    pub(super) path: PathInputs<'a>,
    pub(super) search: SearchParams,
    pub(super) offsets: OffsetTable<'a>,
}

/// Borrowed inputs to a simulation or cleanup pass.
pub struct PassInputs<'a> {
    /// Training images and their per-domain ranges.
    pub training: TrainingImages<'a>,
    /// Simulation grid and fields.
    pub grid: Grid<'a>,
    /// Preassigned path and random inputs.
    pub path: PathInputs<'a>,
    /// Nonzero SG offsets in canonical distance order.
    pub offsets: ArrayView2<'a, i64>,
    /// Per-variable settings and penalties.
    pub variables: Variables<'a>,
    /// Search and scheduler configuration.
    pub search: SearchParams,
}

impl<'a> PassInputs<'a> {
    /// Validate the inputs together with the fields the pass will update.
    pub(super) fn prepare(
        &self,
        fields: ArrayView2<'_, f64>,
        mode: PassMode,
    ) -> Result<PreparedPass<'a>, MpsError> {
        let TrainingImages {
            rows: ti,
            shape: ti_shape,
            ranges,
            zones,
        } = self.training;
        let Grid {
            shape: sim_shape,
            conditioned,
            ..
        } = self.grid;
        let PathInputs {
            coords,
            u_start,
            u_fallback,
            domain,
            lag_matrices,
        } = self.path;
        let variable_count = ti.nrows();
        let ti_size = checked_shape_size(ti_shape)?;
        let sg_size = checked_shape_size(sim_shape)?;
        if variable_count == 0
            || ti.ncols() != ti_size
            || fields.dim() != (variable_count, sg_size)
            || conditioned.dim() != fields.dim()
            || coords.ncols() != sim_shape.len()
            || lag_matrices.is_some_and(|matrices| {
                matrices.dim() != (coords.nrows(), sim_shape.len(), sim_shape.len())
            })
            || u_start.len() != coords.nrows()
            || u_fallback.dim() != (coords.nrows(), sim_shape.len())
            || self.offsets.ncols() != sim_shape.len()
            || self.variables.configs.len() != variable_count
            || ranges.len() != variable_count
            || domain.len() != coords.nrows()
        {
            return Err(match mode {
                PassMode::Simulation => "inconsistent MPS simulation-engine array shapes",
                PassMode::Cleanup => "inconsistent MPS cleanup-engine array shapes",
            }
            .into());
        }
        let grid_strides = c_strides(sim_shape);
        let path_flat = validate_path(self, &grid_strides)?;
        let domains = build_domains(self.training)?;
        let positions = validate_engine_configuration(self, fields, mode, &path_flat)?;
        let n_zones = zones.map_or(0, |zones| zones.offsets.len().saturating_sub(1));
        let path_domain = domain
            .iter()
            .map(|&d| usize::try_from(d).ok().filter(|&index| index <= n_zones))
            .collect::<Option<Vec<_>>>()
            .ok_or("inconsistent MPS zone array shapes")?;
        Ok(PreparedPass {
            grid_strides,
            path_flat,
            positions,
            path_domain,
            domains,
            variables: self.variables.configs,
            penalty: contiguous_slice(self.variables.penalty),
            grid: self.grid,
            path: self.path,
            search: self.search,
            offsets: OffsetTable::new(self.offsets),
        })
    }
}
