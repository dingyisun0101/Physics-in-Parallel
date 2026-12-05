//! Exclusive pure chains share one checked device pass and retain their CPU loops.
mod execution;
mod kernels;
mod planning;
pub(in crate::preparation) use planning::FusionPlan;

#[cfg(test)]
mod tests;
