//! Python adapters for the Direct Sampling native interface.

use crate::mps::Metric;
use crate::mps_engine::{
    cleanup_pass_engine, simulate_engine, Grid, PassInputs, PathInputs, SearchParams,
    TrainingImages, VariableConfig, Variables, ZoneInputs,
};
use ndarray::{Array1, Array2};
use numpy::{
    PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyReadwriteArray2,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Strict fallbacks, levels, largest level, workers and collapsed lags.
type MpsSimulationPyOutput = (usize, usize, usize, usize, usize);

/// Strict fallbacks, collapsed lags and workers.
type MpsCleanupPyOutput = (usize, usize, usize);

/// Revision of the MPS native interface: grouped engine inputs with in-place
/// fields. GSTools checks it before calling the engine.
#[pyfunction(name = "mps_api_version")]
pub(crate) fn mps_api_version_py() -> u32 {
    1
}

#[derive(FromPyObject)]
pub(crate) struct PyZone<'py> {
    #[pyo3(item)]
    rows: PyReadonlyArray2<'py, f64>,
    #[pyo3(item)]
    offsets: PyReadonlyArray1<'py, i64>,
    #[pyo3(item)]
    shapes: PyReadonlyArray2<'py, i64>,
    #[pyo3(item)]
    ranges: PyReadonlyArray2<'py, f64>,
}

#[derive(FromPyObject)]
pub(crate) struct PyTraining<'py> {
    #[pyo3(item)]
    rows: PyReadonlyArray2<'py, f64>,
    #[pyo3(item)]
    shape: PyReadonlyArray1<'py, i64>,
    #[pyo3(item)]
    ranges: PyReadonlyArray1<'py, f64>,
    #[pyo3(item)]
    zones: Option<PyZone<'py>>,
}

#[derive(FromPyObject)]
pub(crate) struct PyGrid<'py> {
    #[pyo3(item)]
    shape: PyReadonlyArray1<'py, i64>,
    #[pyo3(item)]
    fields: Bound<'py, PyArray2<f64>>,
    #[pyo3(item)]
    conditioned: PyReadonlyArray2<'py, u8>,
    #[pyo3(item)]
    active_mask: Option<PyReadonlyArray1<'py, u8>>,
}

#[derive(FromPyObject)]
pub(crate) struct PyPath<'py> {
    #[pyo3(item)]
    coords: PyReadonlyArray2<'py, i64>,
    #[pyo3(item)]
    u_start: PyReadonlyArray1<'py, f64>,
    #[pyo3(item)]
    u_fallback: PyReadonlyArray2<'py, f64>,
    #[pyo3(item)]
    domain: PyReadonlyArray1<'py, i64>,
    #[pyo3(item)]
    lag_matrices: Option<PyReadonlyArray3<'py, f64>>,
}

#[derive(FromPyObject)]
pub(crate) struct PyMetric {
    #[pyo3(item)]
    kind: String,
    #[pyo3(item, default)]
    p: Option<f64>,
    #[pyo3(item, default)]
    offset: Option<i64>,
    #[pyo3(item, default)]
    ncat: Option<i64>,
}

#[derive(FromPyObject)]
pub(crate) struct PyVariable {
    #[pyo3(item)]
    n_neighbors: i64,
    #[pyo3(item)]
    max_radius: Option<f64>,
    #[pyo3(item)]
    weight: f64,
    #[pyo3(item)]
    metric: PyMetric,
    #[pyo3(item)]
    distance_power: f64,
    #[pyo3(item)]
    cond_weight: f64,
}

#[derive(FromPyObject)]
pub(crate) struct PyVariables<'py> {
    #[pyo3(item)]
    configs: Vec<PyVariable>,
    #[pyo3(item)]
    penalty: PyReadonlyArray1<'py, f64>,
}

#[derive(FromPyObject)]
pub(crate) struct PySearch {
    #[pyo3(item)]
    threshold: f64,
    #[pyo3(item)]
    scan_fraction: f64,
    #[pyo3(item)]
    random_scan: bool,
    #[pyo3(item)]
    partial_boundary: bool,
    #[pyo3(item)]
    num_threads: Option<usize>,
}

impl PyMetric {
    fn into_metric(self) -> PyResult<Metric> {
        Ok(match (self.kind.as_str(), self.p, self.offset, self.ncat) {
            ("categorical", None, None, None) => Metric::Categorical,
            ("lp", Some(p), None, None) => Metric::Lp { p },
            ("variation", Some(p), None, None) => Metric::Variation { p },
            ("categorical_penalty", None, Some(offset), Some(ncat)) => {
                if offset < 0 || ncat < 0 {
                    return Err(PyValueError::new_err(
                        "MPS penalty descriptors must be nonnegative",
                    ));
                }
                let index = |value| {
                    usize::try_from(value)
                        .map_err(|_| PyValueError::new_err("MPS penalty size overflow"))
                };
                Metric::CategoricalPenalty {
                    offset: index(offset)?,
                    ncat: index(ncat)?,
                }
            }
            _ => return Err(PyValueError::new_err("MPS invalid metric kind or fields")),
        })
    }
}

impl PyVariable {
    fn into_config(self) -> PyResult<VariableConfig> {
        let n_neighbors = u64::try_from(self.n_neighbors)
            .map_err(|_| PyValueError::new_err("MPS neighbor counts must be positive"))?;
        let metric = self.metric.into_metric()?;
        Ok(VariableConfig {
            // On a 32-bit host, a larger count still means taking every
            // feasible neighbour. The stencil cannot exceed usize::MAX.
            n_neighbors: usize::try_from(n_neighbors).unwrap_or(usize::MAX),
            max_radius: self.max_radius,
            weight: self.weight,
            metric,
            distance_power: self.distance_power,
            cond_weight: self.cond_weight,
        })
    }
}

/// Inputs converted at the boundary: `usize` shapes and variable settings.
struct Converted {
    ti: Array1<usize>,
    grid: Array1<usize>,
    zones: Option<Array2<usize>>,
    configs: Vec<VariableConfig>,
    search: SearchParams,
}

impl Converted {
    /// A negative extent becomes zero, which validation rejects with the same
    /// error as any other non-positive extent.
    fn new(
        training: &PyTraining<'_>,
        grid_shape: &PyReadonlyArray1<'_, i64>,
        configs: Vec<PyVariable>,
        search: PySearch,
    ) -> PyResult<Self> {
        let extent = |&value: &i64| usize::try_from(value).unwrap_or(0);
        Ok(Self {
            ti: training.shape.as_array().map(extent),
            grid: grid_shape.as_array().map(extent),
            zones: training
                .zones
                .as_ref()
                .map(|zone| zone.shapes.as_array().map(extent)),
            configs: configs
                .into_iter()
                .map(PyVariable::into_config)
                .collect::<PyResult<_>>()?,
            search: SearchParams {
                threshold: search.threshold,
                scan_fraction: search.scan_fraction,
                random_scan: search.random_scan,
                partial_boundary: search.partial_boundary,
                num_threads: search.num_threads,
            },
        })
    }
}

/// Borrow the engine's field buffer for writing.
///
/// A read-only or already borrowed array is a Python error, not a panic.
fn writable<'py>(fields: &Bound<'py, PyArray2<f64>>) -> PyResult<PyReadwriteArray2<'py, f64>> {
    fields.try_readwrite().map_err(|error| {
        PyValueError::new_err(format!(
            "MPS grid fields must be a writable float64 array: {error}"
        ))
    })
}

/// Borrow the NumPy inputs of one engine call.
///
/// The engine runs while attached to the interpreter and reads these views
/// directly, as the other Core functions do. No other thread may use these
/// arrays during the call. The engine writes only to `grid["fields"]`.
fn pass_inputs<'a>(
    converted: &'a Converted,
    training: &'a PyTraining<'_>,
    conditioned: &'a PyReadonlyArray2<'_, u8>,
    active_mask: Option<&'a PyReadonlyArray1<'_, u8>>,
    path: &'a PyPath<'_>,
    offsets: &'a PyReadonlyArray2<'_, i64>,
    penalty: &'a PyReadonlyArray1<'_, f64>,
) -> PassInputs<'a> {
    PassInputs {
        training: TrainingImages {
            rows: training.rows.as_array(),
            shape: converted.ti.view(),
            ranges: training.ranges.as_array(),
            zones: training.zones.as_ref().zip(converted.zones.as_ref()).map(
                |(zone, zone_shapes)| ZoneInputs {
                    rows: zone.rows.as_array(),
                    offsets: zone.offsets.as_array(),
                    shapes: zone_shapes.view(),
                    ranges: zone.ranges.as_array(),
                },
            ),
        },
        grid: Grid {
            shape: converted.grid.view(),
            conditioned: conditioned.as_array(),
            active_mask: active_mask.map(|mask| mask.as_array()),
        },
        path: PathInputs {
            coords: path.coords.as_array(),
            u_start: path.u_start.as_array(),
            u_fallback: path.u_fallback.as_array(),
            domain: path.domain.as_array(),
            lag_matrices: path
                .lag_matrices
                .as_ref()
                .map(|matrices| matrices.as_array()),
        },
        offsets: offsets.as_array(),
        variables: Variables {
            configs: &converted.configs,
            penalty: penalty.as_array(),
        },
        search: converted.search,
    }
}

/// Run one Direct Sampling simulation in place and return its diagnostics.
///
/// `grid["fields"]` must be a writable float64 array of shape
/// `(n_variables, sg_size)`. The engine borrows the training images and updates
/// the fields in place. No other thread may use any of the arrays until the
/// call returns. Invalid inputs are rejected before any write. A nonfinite
/// result raises an error and may leave the fields partly updated.
#[pyfunction(name = "mps_simulate")]
pub(crate) fn mps_simulate_py(
    training: PyTraining<'_>,
    grid: PyGrid<'_>,
    path: PyPath<'_>,
    offsets: PyReadonlyArray2<'_, i64>,
    variables: PyVariables<'_>,
    search: PySearch,
) -> PyResult<MpsSimulationPyOutput> {
    let PyGrid {
        shape,
        fields,
        conditioned,
        active_mask,
    } = grid;
    let mut fields = writable(&fields)?;
    let converted = Converted::new(&training, &shape, variables.configs, search)?;
    let inputs = pass_inputs(
        &converted,
        &training,
        &conditioned,
        active_mask.as_ref(),
        &path,
        &offsets,
        &variables.penalty,
    );
    let output = simulate_engine(&inputs, fields.as_array_mut())?;
    Ok((
        output.strict_fallback_count,
        output.level_count,
        output.max_ready_width,
        output.used_threads,
        output.collapsed_lag_count,
    ))
}

/// Run one Gauss–Seidel cleanup pass in place and return its diagnostics.
///
/// `grid["fields"]` is the complete field, refreshed in place, with the
/// same requirements and error behavior as `mps_simulate`. No other thread
/// may use any of the arrays until the call returns.
#[pyfunction(name = "mps_cleanup_pass")]
pub(crate) fn mps_cleanup_pass_py(
    training: PyTraining<'_>,
    grid: PyGrid<'_>,
    path: PyPath<'_>,
    offsets: PyReadonlyArray2<'_, i64>,
    variables: PyVariables<'_>,
    search: PySearch,
) -> PyResult<MpsCleanupPyOutput> {
    let PyGrid {
        shape,
        fields,
        conditioned,
        active_mask,
    } = grid;
    let mut fields = writable(&fields)?;
    let converted = Converted::new(&training, &shape, variables.configs, search)?;
    let inputs = pass_inputs(
        &converted,
        &training,
        &conditioned,
        active_mask.as_ref(),
        &path,
        &offsets,
        &variables.penalty,
    );
    let output = cleanup_pass_engine(&inputs, fields.as_array_mut())?;
    Ok((
        output.strict_fallback_count,
        output.collapsed_lag_count,
        output.used_threads,
    ))
}
