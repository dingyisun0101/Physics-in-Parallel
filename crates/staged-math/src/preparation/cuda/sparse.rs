//! Sparse inputs retain compressed support throughout device actions.
mod kernels;
mod preparation;
pub(in crate::preparation) use preparation::{Csr, prepare};

#[cfg(test)]
mod tests;

pub(in crate::preparation::cuda) use preparation::transfer_cost;
