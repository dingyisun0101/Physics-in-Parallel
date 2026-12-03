//! Exact categorical state, mathematical histograms and local count-preserving replacement.
mod histogram;
mod native;
pub use native::{
    LabelChange, LabelError, NativeCountedLabels, label_counts, replace_label,
    validate_label_counts,
};
