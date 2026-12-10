//! Python adapters for the Direct Sampling native interface.

use crate::mps::{dist_block, BlockInputs, Metric};
use crate::mps_engine::{
    cleanup_pass_engine, simulate_engine, Grid, PassInputs, PathInputs, SearchParams,
    TrainingImages, VariableConfig, Variables, ZoneInputs,
};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type MpsSimulationPyOutput<'py> = (Bound<'py, PyArray2<f64>>, usize, usize, usize, usize, usize);

type MpsCleanupPyOutput<'py> = (Bound<'py, PyArray2<f64>>, usize, usize, usize);

/// MPS callable interface revision for the grouped engine and block distances.
#[pyfunction(name = "mps_api_version")]
pub(crate) fn mps_api_version_py() -> u32 {
    8
}

#[derive(FromPyObject)]
pub(crate) struct PyEvent<'py> {
    #[pyo3(item)]
    values: PyReadonlyArray1<'py, f64>,
    #[pyo3(item)]
    lags: PyReadonlyArray1<'py, i64>,
    #[pyo3(item)]
    weights: PyReadonlyArray1<'py, f64>,
}

/// Distances of one event at a block of flat TI candidate centres.
///
/// `event` holds the values, flat lags and weights. `metric` is a categorical,
/// Lp or variation descriptor as used by the engine. `d_max` is the positive
/// range required by continuous metrics.
#[pyfunction(name = "mps_dist_block")]
#[pyo3(signature = (event, ti, bases, metric, masked=false, d_max=None))]
pub(crate) fn mps_dist_block_py<'py>(
    py: Python<'py>,
    event: PyEvent<'py>,
    ti: PyReadonlyArray1<'py, f64>,
    bases: PyReadonlyArray1<'py, i64>,
    metric: PyMetric,
    masked: bool,
    d_max: Option<f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let distances = dist_block(&BlockInputs {
        values: event.values.as_array(),
        ti: ti.as_array(),
        bases: bases.as_array(),
        lags: event.lags.as_array(),
        weights: event.weights.as_array(),
        metric: metric.into_metric()?,
        masked,
        range: d_max.unwrap_or(f64::NAN),
    })?;
    Ok(distances.into_pyarray(py))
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
    fields: PyReadonlyArray2<'py, f64>,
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
    num_threads: usize,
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

/// Borrow the NumPy inputs of one engine call.
///
/// The engine runs while attached to the interpreter and reads these views
/// directly, as the other Core functions do. Callers must not mutate the
/// input arrays from other native threads during the call. The engine
/// writes only to its own output fields.
fn pass_inputs<'a>(
    training: &'a PyTraining<'_>,
    grid: &'a PyGrid<'_>,
    path: &'a PyPath<'_>,
    offsets: &'a PyReadonlyArray2<'_, i64>,
    configs: &'a [VariableConfig],
    penalty: &'a PyReadonlyArray1<'_, f64>,
    search: &PySearch,
) -> PassInputs<'a> {
    PassInputs {
        training: TrainingImages {
            rows: training.rows.as_array(),
            shape: training.shape.as_array(),
            ranges: training.ranges.as_array(),
            zones: training.zones.as_ref().map(|zone| ZoneInputs {
                rows: zone.rows.as_array(),
                offsets: zone.offsets.as_array(),
                shapes: zone.shapes.as_array(),
                ranges: zone.ranges.as_array(),
            }),
        },
        grid: Grid {
            shape: grid.shape.as_array(),
            fields: grid.fields.as_array(),
            conditioned: grid.conditioned.as_array(),
            active_mask: grid.active_mask.as_ref().map(|mask| mask.as_array()),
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
            configs,
            penalty: penalty.as_array(),
        },
        search: SearchParams {
            threshold: search.threshold,
            scan_fraction: search.scan_fraction,
            random_scan: search.random_scan,
            partial_boundary: search.partial_boundary,
            num_threads: search.num_threads,
        },
    }
}

fn variable_configs(configs: Vec<PyVariable>) -> PyResult<Vec<VariableConfig>> {
    configs.into_iter().map(PyVariable::into_config).collect()
}

/// Run one Direct Sampling simulation and return the field with its diagnostics.
///
/// The NumPy inputs are read in place, so no other thread may modify them
/// until the call returns. The result is a new array.
#[pyfunction(name = "mps_simulate")]
pub(crate) fn mps_simulate_py<'py>(
    py: Python<'py>,
    training: PyTraining<'py>,
    grid: PyGrid<'py>,
    path: PyPath<'py>,
    offsets: PyReadonlyArray2<'py, i64>,
    variables: PyVariables<'py>,
    search: PySearch,
) -> PyResult<MpsSimulationPyOutput<'py>> {
    let configs = variable_configs(variables.configs)?;
    let inputs = pass_inputs(
        &training,
        &grid,
        &path,
        &offsets,
        &configs,
        &variables.penalty,
        &search,
    );
    let output = simulate_engine(&inputs)?;
    Ok((
        output.fields.into_pyarray(py),
        output.strict_fallback_count,
        output.level_count,
        output.max_ready_width,
        output.used_threads,
        output.collapsed_lag_count,
    ))
}

/// Run one Gauss–Seidel cleanup pass and return the field with its diagnostics.
///
/// The NumPy inputs are read in place, so no other thread may modify them
/// until the call returns. The result is a new array.
#[pyfunction(name = "mps_cleanup_pass")]
pub(crate) fn mps_cleanup_pass_py<'py>(
    py: Python<'py>,
    training: PyTraining<'py>,
    grid: PyGrid<'py>,
    path: PyPath<'py>,
    offsets: PyReadonlyArray2<'py, i64>,
    variables: PyVariables<'py>,
    search: PySearch,
) -> PyResult<MpsCleanupPyOutput<'py>> {
    let configs = variable_configs(variables.configs)?;
    let inputs = pass_inputs(
        &training,
        &grid,
        &path,
        &offsets,
        &configs,
        &variables.penalty,
        &search,
    );
    let output = cleanup_pass_engine(&inputs)?;
    Ok((
        output.fields.into_pyarray(py),
        output.strict_fallback_count,
        output.collapsed_lag_count,
        output.used_threads,
    ))
}
