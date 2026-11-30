//! Test-owned retained transition with reusable resident storage.
use crate::{Precision, Series, SeriesSpec};
use cubecl::prelude::*;
use staged_compute::{Error, Phase, PrepareContext, PreparedTransition, Result, Transition};

/// Adds one in place, preserving the bound representation and allocation.
pub struct AddOne;

/// Each logical index is read and written by its own unit/grid position.
#[cube(launch)]
fn add_one<F: Float>(values: &mut [F]) {
    if ABSOLUTE_POS < values.len() {
        values[ABSOLUTE_POS] += F::new(1.0_f32);
    }
}

impl Transition<Series> for AddOne {
    fn name(&self) -> &str {
        "advance-series"
    }
    fn prepare(
        &self,
        context: &PrepareContext<'_>,
        metadata: &SeriesSpec,
    ) -> Result<PreparedTransition<Series>> {
        let spec = metadata.clone();
        let gpu_group_size = context
            .gpu_capabilities()
            .map(|capabilities| capabilities.max_workgroup_size.max(1))
            .unwrap_or(1);
        let count = u32::try_from(spec.len).map_err(|_| {
            Error::new(
                Phase::Preparation,
                "fixture length exceeds CubeCL index range",
            )
        })?;
        Ok(PreparedTransition::new(
            move |context, value: &mut Series| {
                let Some(buffer) = &value.buffer else {
                    return Ok(());
                };
                let group_size = if context.target() == staged_compute::ExecutionTarget::Gpu {
                    gpu_group_size
                } else {
                    1
                };
                // Read/write access is deliberately in place. The sole output has
                // len elements of the fixed precision, every index is guarded, and
                // no handle or client escapes the enclosing checked scope.
                unsafe {
                    context.launch(&[], &[buffer], |client, _, outputs| {
                        match spec.precision {
                            Precision::F32 => add_one::launch::<f32>(
                                client,
                                CubeCount::Static(count.div_ceil(group_size), 1, 1),
                                CubeDim::new_1d(group_size),
                                BufferArg::from_raw_parts(outputs[0].clone(), spec.len),
                            ),
                            Precision::F64 => add_one::launch::<f64>(
                                client,
                                CubeCount::Static(count.div_ceil(group_size), 1, 1),
                                CubeDim::new_1d(group_size),
                                BufferArg::from_raw_parts(outputs[0].clone(), spec.len),
                            ),
                        }
                        Ok(())
                    })?;
                }
                Ok(())
            },
        ))
    }
}
