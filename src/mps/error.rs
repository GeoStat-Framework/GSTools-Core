use std::fmt;

/// Controlled error for invalid Direct Sampling inputs or results.
///
/// Python bindings raise it as `ValueError`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MpsError(String);

impl MpsError {
    /// Human-readable error message.
    pub fn message(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for MpsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for MpsError {}

impl From<&str> for MpsError {
    fn from(message: &str) -> Self {
        Self(message.to_owned())
    }
}

impl From<String> for MpsError {
    fn from(message: String) -> Self {
        Self(message)
    }
}

impl From<MpsError> for pyo3::PyErr {
    fn from(error: MpsError) -> Self {
        pyo3::exceptions::PyValueError::new_err(error.0)
    }
}
