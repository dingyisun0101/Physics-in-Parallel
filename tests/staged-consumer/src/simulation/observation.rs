//! Model-owned typed observables; backend details do not enter user programs.

use crate::{Precision, Series};
use cubecl::prelude::*;
use staged_compute::{KernelContext, Observation, Result, Value};

/// An independent snapshot of every logical series value.
pub struct SeriesValues;

impl Observation<Series> for SeriesValues {
    type Output = Vec<f64>;
    fn observe(
        &self,
        execution: &KernelContext<'_>,
        resident_series: &Series,
    ) -> Result<Self::Output> {
        resident_series.observe(execution)
    }
}

/// An ordered sum evaluated on the backend; only its scalar result is read back.
pub struct SeriesTotal;

/// One unit preserves the mathematical owner's logical accumulation order.
#[cube(launch)]
#[allow(clippy::needless_range_loop)] // CubeCL lowers index ranges into kernel IR.
fn ordered_total<Number: Float>(values: &[Number], total: &mut [Number]) {
    let mut accumulator = Number::new(0.0_f32);
    for element_index in 0..values.len() {
        accumulator += values[element_index];
    }
    total[0] = accumulator;
}

impl Observation<Series> for SeriesTotal {
    type Output = f64;
    fn execution(&self) -> staged_compute::ObservationExecution {
        staged_compute::ObservationExecution::Resident
    }
    fn observe(&self, execution: &KernelContext<'_>, resident_series: &Series) -> Result<f64> {
        let Some(values) = &resident_series.buffer else {
            return Ok(0.0);
        };
        let scalar_bytes = match resident_series.spec.precision {
            Precision::F32 => 4,
            Precision::F64 => 8,
        };
        let total = execution.allocate(scalar_bytes)?;
        // A single unit folds the fixed-size input in order. Output is one scalar
        // of the same bound representation, disjoint from the authoritative input.
        unsafe {
            execution.launch(&[values], &[&total], |client, inputs, outputs| {
                match resident_series.spec.precision {
                    Precision::F32 => ordered_total::launch::<f32>(
                        client,
                        CubeCount::new_single(),
                        CubeDim::new_1d(1),
                        BufferArg::from_raw_parts(inputs[0].clone(), resident_series.spec.len),
                        BufferArg::from_raw_parts(outputs[0].clone(), 1),
                    ),
                    Precision::F64 => ordered_total::launch::<f64>(
                        client,
                        CubeCount::new_single(),
                        CubeDim::new_1d(1),
                        BufferArg::from_raw_parts(inputs[0].clone(), resident_series.spec.len),
                        BufferArg::from_raw_parts(outputs[0].clone(), 1),
                    ),
                }
                Ok(())
            })?;
        }
        let bytes = execution.read(&total)?;
        Ok(match resident_series.spec.precision {
            Precision::F32 => f64::from(f32::from_ne_bytes(bytes.as_slice().try_into().unwrap())),
            Precision::F64 => f64::from_ne_bytes(bytes.as_slice().try_into().unwrap()),
        })
    }
}
