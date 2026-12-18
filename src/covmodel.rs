//! Runtime covariance models.
//!
//! A [`CovModel`] is created with one constructor per model
//! ([`CovModel::gaussian`], [`CovModel::exponential`],
//! [`CovModel::spherical`]), which validates the parameters.
//!
//! Formulas follow gstools' own `CovModel.cor` convention exactly (see
//! `gstools/covmodel/models.py`): `correlation(r) = cor(r / len_rescaled)`,
//! `covariance(r) = var * correlation(r)`. The length scale is passed
//! already rescaled, `len_rescaled = len_scale / rescale` (gstools'
//! `CovModel.len_rescaled`), so a custom rescale factor needs no extra
//! handling here.

use std::fmt;

/// Invalid parameter of a covariance model (holds the rejected value).
// `ModelError::InvalidVar` reads better than `ModelError::Var`
#[allow(clippy::enum_variant_names)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ModelError {
    /// `var` is not finite and `>= 0`
    InvalidVar(f64),
    /// `len_rescaled` is not finite and `> 0`
    InvalidLenRescaled(f64),
    /// `nugget` is not finite and `>= 0`
    InvalidNugget(f64),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidVar(v) => write!(f, "var must be finite and >= 0, got {v}"),
            Self::InvalidLenRescaled(v) => {
                write!(f, "len_rescaled must be finite and > 0, got {v}")
            }
            Self::InvalidNugget(v) => write!(f, "nugget must be finite and >= 0, got {v}"),
        }
    }
}

impl std::error::Error for ModelError {}

/// Distances (isometrized, Euclidean) up to this value count as zero for
/// the nugget at the origin ([`CovModel::cov_nugget`]). Same as gstools,
/// which uses `np.isclose(r, 0)` (default `atol = 1e-8`).
pub(crate) const ZERO_DIST_TOL: f64 = 1e-8;

/// A validated covariance model. Distances are isotropic (positions already
/// isometrized). The fields are private, so a model can only be created by
/// the constructors and its parameters are always valid.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CovModel {
    /// variance (sill without nugget)
    var: f64,
    /// `len_scale / rescale`, the length scale the model function uses
    len_rescaled: f64,
    /// nugget
    nugget: f64,
    /// the model function
    kind: Kind,
}

/// The model function of a [`CovModel`].
#[derive(Debug, Clone, PartialEq)]
enum Kind {
    /// `cor(h) = exp(-h^2)`
    Gaussian,
    /// `cor(h) = exp(-h)`
    Exponential,
    /// `cor(h) = 1 - 1.5 h + 0.5 h^3` for `h < 1`, else 0
    Spherical,
}

impl CovModel {
    /// Gaussian model, `cor(h) = exp(-h^2)`.
    pub(crate) fn gaussian(var: f64, len_rescaled: f64, nugget: f64) -> Result<Self, ModelError> {
        Self::new(var, len_rescaled, nugget, Kind::Gaussian)
    }

    /// Exponential model, `cor(h) = exp(-h)`.
    pub(crate) fn exponential(
        var: f64,
        len_rescaled: f64,
        nugget: f64,
    ) -> Result<Self, ModelError> {
        Self::new(var, len_rescaled, nugget, Kind::Exponential)
    }

    /// Spherical model with compact support,
    /// `cor(h) = 1 - 1.5 h + 0.5 h^3` for `h < 1`, else 0.
    pub(crate) fn spherical(var: f64, len_rescaled: f64, nugget: f64) -> Result<Self, ModelError> {
        Self::new(var, len_rescaled, nugget, Kind::Spherical)
    }

    /// Validate the parameters shared by all models.
    fn new(var: f64, len_rescaled: f64, nugget: f64, kind: Kind) -> Result<Self, ModelError> {
        // written as `!(valid)` so that NaN is rejected as well (every
        // comparison with NaN is false)
        if !(var.is_finite() && var >= 0.0) {
            return Err(ModelError::InvalidVar(var));
        }
        if !(len_rescaled.is_finite() && len_rescaled > 0.0) {
            return Err(ModelError::InvalidLenRescaled(len_rescaled));
        }
        if !(nugget.is_finite() && nugget >= 0.0) {
            return Err(ModelError::InvalidNugget(nugget));
        }
        Ok(Self {
            var,
            len_rescaled,
            nugget,
            kind,
        })
    }

    /// Normalized correlation function, `correlation(0) = 1`.
    pub(crate) fn correlation(&self, r: f64) -> f64 {
        let h = r.abs() / self.len_rescaled;
        match self.kind {
            Kind::Gaussian => (-(h * h)).exp(),
            Kind::Exponential => (-h).exp(),
            Kind::Spherical => {
                // compact support: the polynomial is exactly 0 at h = 1
                let h = h.min(1.0);
                1.0 - 1.5 * h + 0.5 * h * h * h
            }
        }
    }

    /// `covariance(r) = var * correlation(r)`.
    pub(crate) fn covariance(&self, r: f64) -> f64 {
        self.var * self.correlation(r)
    }

    /// Sill: `var + nugget`, i.e. `covariance(0)` including the nugget
    /// (matches gstools' `cov_nugget` at `r = 0`).
    pub(crate) fn sill(&self) -> f64 {
        self.var + self.nugget
    }

    /// `covariance(r)`, except at `r = 0` where the nugget is added back
    /// in (matches gstools' `cov_nugget`: `sill()` at the origin,
    /// `covariance(r)` everywhere else). Used for the "exact" kriging
    /// variant, where a target point coinciding with a conditioning point
    /// must reproduce that point's value exactly. `|r| <= ZERO_DIST_TOL`
    /// counts as the origin, as in gstools.
    pub(crate) fn cov_nugget(&self, r: f64) -> f64 {
        if r.abs() <= ZERO_DIST_TOL {
            self.sill()
        } else {
            self.covariance(r)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build(model: Result<CovModel, ModelError>) -> CovModel {
        model.expect("valid parameters")
    }

    #[test]
    fn correlation_is_one_at_origin() {
        for spec in [
            CovModel::gaussian(2.0, 3.0, 0.1),
            CovModel::exponential(2.0, 3.0, 0.1),
            CovModel::spherical(2.0, 3.0, 0.1),
        ] {
            let model = build(spec);
            assert!((model.correlation(0.0) - 1.0).abs() < 1e-12);
            assert!((model.covariance(0.0) - model.var).abs() < 1e-12);
        }
    }

    #[test]
    fn spherical_matches_reference() {
        // cor(h) = 1 - 1.5 h + 0.5 h^3 for h < 1, else 0; with
        // len_rescaled = 2 the support ends at r = 2.
        let model = build(CovModel::spherical(1.0, 2.0, 0.0));
        let cases = [
            (0.5, 0.6328125),
            (1.0, 0.3125),
            (-1.0, 0.3125),
            (1.8, 0.0145),
            (2.0, 0.0),
            (4.0, 0.0),
            (100.0, 0.0),
        ];
        for (r, expected) in cases {
            let got = model.correlation(r);
            assert!(
                (got - expected).abs() < 1e-12,
                "r={r}: got {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn spherical_covariance_reaches_zero_at_range() {
        let model = build(CovModel::spherical(2.0, 3.0, 0.5));
        assert!((model.covariance(1.5) - 2.0 * 0.3125).abs() < 1e-12);
        assert_eq!(model.covariance(3.0), 0.0);
        assert_eq!(model.covariance(10.0), 0.0);
        assert!((model.cov_nugget(0.0) - 2.5).abs() < 1e-12);
    }

    #[test]
    fn constructors_store_the_parameters() {
        // the length scale is taken as given (rescaled on the Python side)
        for model in [
            CovModel::gaussian(1.5, 4.0, 0.2),
            CovModel::exponential(1.5, 4.0, 0.2),
            CovModel::spherical(1.5, 4.0, 0.2),
        ] {
            let model = build(model);
            assert_eq!(
                (model.var, model.len_rescaled, model.nugget),
                (1.5, 4.0, 0.2)
            );
        }
    }

    #[test]
    fn spherical_rejects_invalid_len_rescaled() {
        let err = CovModel::spherical(1.0, 0.0, 0.0).unwrap_err();
        assert_eq!(err, ModelError::InvalidLenRescaled(0.0));
    }

    #[test]
    fn rejects_nan_and_infinite_parameters() {
        let exponential = CovModel::exponential;
        for bad in [f64::NAN, f64::INFINITY] {
            assert!(matches!(
                exponential(bad, 1.0, 0.0),
                Err(ModelError::InvalidVar(_))
            ));
            assert!(matches!(
                exponential(1.0, bad, 0.0),
                Err(ModelError::InvalidLenRescaled(_))
            ));
            assert!(matches!(
                exponential(1.0, 1.0, bad),
                Err(ModelError::InvalidNugget(_))
            ));
        }
    }

    #[test]
    fn nugget_at_origin_uses_the_gstools_tolerance() {
        // gstools treats |r| <= 1e-8 as the origin (np.isclose(r, 0))
        let model = build(CovModel::exponential(1.0, 2.0, 0.3));
        for r in [0.0, 1e-12, -1e-12, ZERO_DIST_TOL] {
            assert_eq!(model.cov_nugget(r), model.sill());
        }
        let r = 2.0 * ZERO_DIST_TOL;
        assert_eq!(model.cov_nugget(r), model.covariance(r));
        assert!(model.cov_nugget(r) < 1.0);
    }

    #[test]
    fn correlation_decays_with_distance() {
        let model = build(CovModel::gaussian(1.0, 5.0, 0.0));
        assert!(model.correlation(1.0) > model.correlation(5.0));
        assert!(model.correlation(5.0) > model.correlation(20.0));
        assert!(model.correlation(100.0) < 1e-6);
    }

    #[test]
    fn sill_is_var_plus_nugget() {
        let model = build(CovModel::exponential(1.0, 2.0, 0.3));
        assert!((model.sill() - 1.3).abs() < 1e-12);
    }
}
