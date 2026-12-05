//! Ordered graph CUDA providers remain owned by mathematical graph structures.
mod kernels;
mod preparation;
pub(in crate::structure::graph) use preparation::prepare;
