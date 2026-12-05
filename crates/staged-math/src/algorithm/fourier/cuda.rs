//! Native CUDA Fourier provider, behind the ordinary transform grammar.
mod kernels;
mod preparation;
pub(in crate::algorithm::fourier) use preparation::prepare;

#[cfg(test)]
mod tests;
