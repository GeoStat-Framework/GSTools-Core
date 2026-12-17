//! Direct Sampling distance kernels and candidate scanner.
//!
//! The [engine](crate::mps_engine) scores each data event against TI
//! candidates by flat-index arithmetic, without materializing a
//! candidate/event matrix. [`dist_block`] exposes the same per-candidate
//! distances for a block of candidate centres and validates its inputs.

mod distance;
mod error;
mod scan;
mod validation;

pub use distance::{dist_block, BlockInputs};
pub(crate) use distance::{EventView, TiRow};
pub use error::MpsError;
pub use scan::Metric;
pub(crate) use scan::{
    contiguous_slice, scan_prepared, PreparedEvent, ScanOrder, ScanScratch, ScanWindow,
};
pub(crate) use validation::{validate_penalty, validate_weights};
