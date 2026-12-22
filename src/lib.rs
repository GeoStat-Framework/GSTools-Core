//! GSTools-Core
//!
//! `gstools_core` is a Rust implementation of the core algorithms of [GSTools].
//! It provides the native backend for GSTools.
//!
//! This crate includes
//! - [randomization methods](field) for the random field generation
//! - the [matrix operations](krige) of the kriging methods
//! - local (moving-neighborhood) kriging of one or many fields at once, with
//!   the Gaussian, Exponential and Spherical covariance models
//! - the [variogram estimation](variogram)
//! - [Direct Sampling simulation and cleanup](mps_engine) for multiple-point statistics
//!
//! [GSTools]: https://github.com/GeoStat-Framework/GSTools

#![warn(missing_docs)]

use pyo3::prelude::pymodule;

pub(crate) mod covmodel;
pub mod field;
pub mod krige;
pub mod mps;
mod mps_bindings;
pub mod mps_engine;
mod short_vec;
pub mod variogram;

#[pymodule]
mod gstools_core {
    use crate::covmodel::{CovModel, ModelError};
    use crate::field::{summator, summator_fourier, summator_incompr};
    use crate::krige::{calc_field_krige_local, LocalKrigeStats};
    use crate::krige::{calculator_field_krige, calculator_field_krige_and_variance};
    #[pymodule_export]
    use crate::mps_bindings::{mps_api_version_py, mps_cleanup_pass_py, mps_simulate_py};
    use crate::variogram::{
        variogram_directional, variogram_ma_structured, variogram_structured,
        variogram_unstructured,
    };
    use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    #[pymodule_init]
    fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add("__version__", env!("CARGO_PKG_VERSION"))?;
        Ok(())
    }

    /// Covariance model for local kriging (`calc_field_krige_local`).
    ///
    /// Created with one constructor per model, e.g.
    /// `CovModel.gaussian(var=1.0, len_rescaled=10.0, nugget=0.0)`.
    /// `len_rescaled` is the length scale divided by the rescale factor
    /// (gstools' `CovModel.len_rescaled`). Invalid parameters raise a
    /// `ValueError`.
    #[pyclass(name = "CovModel", frozen)]
    struct PyCovModel(CovModel);

    fn model_error(e: ModelError) -> PyErr {
        PyValueError::new_err(e.to_string())
    }

    #[pymethods]
    impl PyCovModel {
        /// Gaussian model, `cor(h) = exp(-h^2)`.
        #[staticmethod]
        #[pyo3(signature = (var, len_rescaled, nugget))]
        fn gaussian(var: f64, len_rescaled: f64, nugget: f64) -> PyResult<Self> {
            CovModel::gaussian(var, len_rescaled, nugget)
                .map(Self)
                .map_err(model_error)
        }

        /// Exponential model, `cor(h) = exp(-h)`.
        #[staticmethod]
        #[pyo3(signature = (var, len_rescaled, nugget))]
        fn exponential(var: f64, len_rescaled: f64, nugget: f64) -> PyResult<Self> {
            CovModel::exponential(var, len_rescaled, nugget)
                .map(Self)
                .map_err(model_error)
        }

        /// Spherical model, `cor(h) = 1 - 1.5 h + 0.5 h^3` for `h < 1`, else 0.
        #[staticmethod]
        #[pyo3(signature = (var, len_rescaled, nugget))]
        fn spherical(var: f64, len_rescaled: f64, nugget: f64) -> PyResult<Self> {
            CovModel::spherical(var, len_rescaled, nugget)
                .map(Self)
                .map_err(model_error)
        }
    }

    #[pyfunction(name = "summate")]
    fn summate_py<'py>(
        py: Python<'py>,
        cov_samples: PyReadonlyArray2<f64>,
        z1: PyReadonlyArray1<f64>,
        z2: PyReadonlyArray1<f64>,
        pos: PyReadonlyArray2<f64>,
        num_threads: Option<usize>,
    ) -> Bound<'py, PyArray1<f64>> {
        let cov_samples = cov_samples.as_array();
        let z1 = z1.as_array();
        let z2 = z2.as_array();
        let pos = pos.as_array();
        summator(cov_samples, z1, z2, pos, num_threads).into_pyarray(py)
    }

    #[pyfunction(name = "summate_incompr")]
    fn summate_incompr_py<'py>(
        py: Python<'py>,
        cov_samples: PyReadonlyArray2<f64>,
        z1: PyReadonlyArray1<f64>,
        z2: PyReadonlyArray1<f64>,
        pos: PyReadonlyArray2<f64>,
        num_threads: Option<usize>,
    ) -> Bound<'py, PyArray2<f64>> {
        let cov_samples = cov_samples.as_array();
        let z1 = z1.as_array();
        let z2 = z2.as_array();
        let pos = pos.as_array();
        summator_incompr(cov_samples, z1, z2, pos, num_threads).into_pyarray(py)
    }

    #[pyfunction(name = "summate_fourier")]
    fn summate_fourier_py<'py>(
        py: Python<'py>,
        spectrum_factor: PyReadonlyArray1<f64>,
        modes: PyReadonlyArray2<f64>,
        z1: PyReadonlyArray1<f64>,
        z2: PyReadonlyArray1<f64>,
        pos: PyReadonlyArray2<f64>,
        num_threads: Option<usize>,
    ) -> Bound<'py, PyArray1<f64>> {
        let spectrum_factor = spectrum_factor.as_array();
        let modes = modes.as_array();
        let z1 = z1.as_array();
        let z2 = z2.as_array();
        let pos = pos.as_array();
        summator_fourier(spectrum_factor, modes, z1, z2, pos, num_threads).into_pyarray(py)
    }

    #[pyfunction(name = "calc_field_krige_and_variance")]
    fn calc_field_krige_and_variance_py<'py>(
        py: Python<'py>,
        krige_mat: PyReadonlyArray2<f64>,
        krig_vecs: PyReadonlyArray2<f64>,
        cond: PyReadonlyArray1<f64>,
        num_threads: Option<usize>,
    ) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>) {
        let krige_mat = krige_mat.as_array();
        let krig_vecs = krig_vecs.as_array();
        let cond = cond.as_array();
        let (field, error) =
            calculator_field_krige_and_variance(krige_mat, krig_vecs, cond, num_threads);
        let field = field.into_pyarray(py);
        let error = error.into_pyarray(py);
        (field, error)
    }

    #[pyfunction(name = "calc_field_krige")]
    fn calc_field_krige_py<'py>(
        py: Python<'py>,
        krige_mat: PyReadonlyArray2<f64>,
        krig_vecs: PyReadonlyArray2<f64>,
        cond: PyReadonlyArray1<f64>,
        num_threads: Option<usize>,
    ) -> Bound<'py, PyArray1<f64>> {
        let krige_mat = krige_mat.as_array();
        let krig_vecs = krig_vecs.as_array();
        let cond = cond.as_array();
        calculator_field_krige(krige_mat, krig_vecs, cond, num_threads).into_pyarray(py)
    }

    /// Local kriging of one or many fields: `cond_val` has the shape
    /// `(n_fields, n_cond)` (GSTools' `(field, point)` layout: one row per
    /// field, NaN = missing in that field; a single field is one row).
    /// Weights are cached per target and neighbor mask. Returns
    /// `(field, error, stats)`, the arrays with shape `(n_fields, n_targets)`.
    /// `error` is `None` if `return_var` is false (then it is not allocated).
    ///
    /// With `max_neighbors`, every field only uses its nearest
    /// `max_neighbors` neighbors with a value (`None`: no limit).
    /// `local_radius` may be infinite.
    ///
    /// A target without neighbors (or fewer than `min_neighbors`) is NaN,
    /// counted in `stats["n_skipped"]`. Fields with `<= unbiased + drift
    /// terms` neighbors, or with a drift at the target that contradicts the
    /// drift at the neighbors (e.g. the same elevation at all neighbors,
    /// another one at the target), are kriged without drift (all drift
    /// terms dropped), counted in `stats["n_without_drift"]`. A target with
    /// a non-finite drift is NaN in all fields kriged with drift, also
    /// counted in `stats["n_skipped"]`.
    #[pyfunction(name = "calc_field_krige_local")]
    #[pyo3(signature = (
        cond_pos, cond_val, target_pos, model, cond_err, drift_cond,
        drift_target, unbiased, exact, local_radius, min_neighbors=1,
        return_var=true, num_threads=None, max_neighbors=None
    ))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn calc_field_krige_local_py<'py>(
        py: Python<'py>,
        cond_pos: PyReadonlyArray2<f64>,
        cond_val: PyReadonlyArray2<f64>,
        target_pos: PyReadonlyArray2<f64>,
        model: &Bound<'py, PyCovModel>,
        cond_err: PyReadonlyArray1<f64>,
        drift_cond: PyReadonlyArray2<f64>,
        drift_target: PyReadonlyArray2<f64>,
        unbiased: bool,
        exact: bool,
        local_radius: f64,
        min_neighbors: usize,
        return_var: bool,
        num_threads: Option<usize>,
        max_neighbors: Option<usize>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f64>>,
        Option<Bound<'py, PyArray2<f64>>>,
        LocalKrigeStats,
    )> {
        let res = calc_field_krige_local(
            cond_pos.as_array(),
            cond_val.as_array(),
            target_pos.as_array(),
            &model.get().0,
            cond_err.as_array(),
            drift_cond.as_array(),
            drift_target.as_array(),
            unbiased,
            exact,
            local_radius,
            min_neighbors,
            max_neighbors,
            return_var,
            num_threads,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((
            res.field.into_pyarray(py),
            res.error.map(|error| error.into_pyarray(py)),
            res.stats,
        ))
    }

    #[pyfunction(name = "variogram_structured")]
    fn variogram_structured_py<'py>(
        py: Python<'py>,
        f: PyReadonlyArray2<f64>,
        estimator_type: Option<char>,
        num_threads: Option<usize>,
    ) -> Bound<'py, PyArray1<f64>> {
        let f = f.as_array();
        let estimator_type = estimator_type.unwrap_or('m');
        variogram_structured(f, estimator_type, num_threads).into_pyarray(py)
    }

    #[pyfunction(name = "variogram_ma_structured")]
    fn variogram_ma_structured_py<'py>(
        py: Python<'py>,
        f: PyReadonlyArray2<f64>,
        mask: PyReadonlyArray2<bool>,
        estimator_type: Option<char>,
        num_threads: Option<usize>,
    ) -> Bound<'py, PyArray1<f64>> {
        let f = f.as_array();
        let mask = mask.as_array();
        let estimator_type = estimator_type.unwrap_or('m');
        variogram_ma_structured(f, mask, estimator_type, num_threads).into_pyarray(py)
    }

    #[pyfunction(name = "variogram_directional")]
    #[allow(clippy::too_many_arguments)]
    fn variogram_directional_py<'py>(
        py: Python<'py>,
        f: PyReadonlyArray2<f64>,
        bin_edges: PyReadonlyArray1<f64>,
        pos: PyReadonlyArray2<f64>,
        direction: PyReadonlyArray2<f64>, //should be normed
        angles_tol: Option<f64>,
        bandwidth: Option<f64>,
        separate_dirs: Option<bool>,
        estimator_type: Option<char>,
        num_threads: Option<usize>,
    ) -> (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<u64>>) {
        let f = f.as_array();
        let bin_edges = bin_edges.as_array();
        let pos = pos.as_array();
        let direction = direction.as_array();
        let angles_tol = angles_tol.unwrap_or(std::f64::consts::PI / 8.0);
        let bandwidth = bandwidth.unwrap_or(-1.0);
        let separate_dirs = separate_dirs.unwrap_or(false);
        let estimator_type = estimator_type.unwrap_or('m');
        let (variogram, counts) = variogram_directional(
            f,
            bin_edges,
            pos,
            direction,
            angles_tol,
            bandwidth,
            separate_dirs,
            estimator_type,
            num_threads,
        );
        let variogram = variogram.into_pyarray(py);
        let counts = counts.into_pyarray(py);

        (variogram, counts)
    }

    #[pyfunction(name = "variogram_unstructured")]
    fn variogram_unstructured_py<'py>(
        py: Python<'py>,
        f: PyReadonlyArray2<f64>,
        bin_edges: PyReadonlyArray1<f64>,
        pos: PyReadonlyArray2<f64>,
        estimator_type: Option<char>,
        distance_type: Option<char>,
        num_threads: Option<usize>,
    ) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<u64>>) {
        let f = f.as_array();
        let bin_edges = bin_edges.as_array();
        let pos = pos.as_array();
        let estimator_type = estimator_type.unwrap_or('m');
        let distance_type = distance_type.unwrap_or('e');
        let (variogram, counts) = variogram_unstructured(
            f,
            bin_edges,
            pos,
            estimator_type,
            distance_type,
            num_threads,
        );
        let variogram = variogram.into_pyarray(py);
        let counts = counts.into_pyarray(py);

        (variogram, counts)
    }
}
