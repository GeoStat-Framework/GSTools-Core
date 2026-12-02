//! MPS (Multiple Point Statistics) kernels for Direct Sampling.
//!
//! Fused gather and distance functions used by the Rust simulation engine and
//! retained Python-callable numerical helpers. Kernels read TI candidates via
//! flat-index arithmetic without allocating a full candidate/event matrix.
//! Python exports validate buffers before entering these trusted loops.
//!
//! The block helpers take one SG event (`de_sim`), a flattened C-order
//! training image (`ti_flat`), candidate centers (`base_flat`), flat event
//! offsets (`lag_flat`), and weights aligned to event positions
//! (`node_weights`). They return one distance per center in input order.
//! Raw Rust callers must supply valid combined indices `base + lag` and
//! matching event/lag/weight lengths. The Python entry points validate inputs.

mod distance;
mod scan;
mod validation;

pub use distance::{
    dist_block_categorical, dist_block_categorical_masked, dist_block_categorical_masked_rayon,
    dist_block_categorical_rayon, dist_block_l1, dist_block_l1_masked, dist_block_l2,
    dist_block_l2_masked, dist_block_lp, dist_block_lp_masked, dist_block_variation,
    dist_block_variation_masked,
};
pub use scan::{scan_node, scan_node_categorical};
pub(crate) use validation::{
    validate_block_inputs, validate_metric_descriptors, validate_scan_geometry,
    validate_scan_inputs, validate_weights,
};
