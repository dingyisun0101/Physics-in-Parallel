//! Component-preserving metrics with bounded scaled GPU reductions.
mod kernels;
mod preparation;
pub(crate) use preparation::metric;
#[cfg(feature = "tensor")]
pub(in crate::preparation) use preparation::{axis_metric, normalization};

#[cfg(test)]
mod tests;
