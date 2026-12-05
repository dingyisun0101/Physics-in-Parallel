//! Compact argument mappings keep tensor algebra on its current device.
mod kernels;
mod preparation;
#[cfg(feature = "algorithms")]
pub(crate) use preparation::transpose;
pub(in crate::preparation) use preparation::{broadcast, contraction, reduction, trace};

#[cfg(test)]
mod tests;
