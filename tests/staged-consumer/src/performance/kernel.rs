//! Private CPU primitive lowering, selection and launch ownership.
mod launch;
mod selection;
mod simd;
pub(super) use launch::{TILE, launch_configured};
pub(super) use selection::{Configuration, PreparedKernel};
