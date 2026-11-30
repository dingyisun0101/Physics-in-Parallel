//! Test-owned arithmetic, precision policy and CubeCL lowering.
//!
//! These are not staged-compute numerical primitives or a new physical model.
//! The reference operation adds exactly one to each supplied element. The fixture
//! supports two representations to exercise late policy binding independently of
//! the future math crate. Small integer reference inputs are exactly representable.

use cubecl::prelude::*;
use staged_compute::{
    Buffer, Error, Host, KernelContext, Operation, Phase, PrepareContext, PreparedOperation,
    Requirements, Result, Value,
};

/// Fixture-owned representation choice; compute itself defines no numeric policy.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "workflow", derive(serde::Deserialize))]
#[cfg_attr(feature = "workflow", serde(rename_all = "lowercase"))]
pub enum Precision {
    /// Native single-precision CubeCL kernel.
    #[default]
    F32,
    /// Native double-precision CubeCL kernel.
    F64,
}

/// Immutable descriptor selected at preparation.
#[derive(Clone, Debug, PartialEq)]
pub struct SeriesSpec {
    /// Element count for this fixture's fixed-size invocation.
    pub(crate) len: usize,
    /// Selected physical representation, fixed for this instance's lifetime.
    pub(crate) precision: Precision,
}

/// Test-owned resident logical series, including a valid empty representation.
pub struct Series {
    /// Resident storage; an empty series requires no allocation.
    pub(crate) buffer: Option<Buffer>,
    /// Immutable descriptor validated by staged-compute after initialization.
    pub(crate) spec: SeriesSpec,
}

impl Value for Series {
    type Metadata = SeriesSpec;
    type Snapshot = Vec<f64>;
    fn metadata(&self) -> SeriesSpec {
        self.spec.clone()
    }
    fn buffers(&self) -> Vec<Buffer> {
        self.buffer.iter().cloned().collect()
    }
    fn observe(&self, context: &KernelContext<'_>) -> Result<Vec<f64>> {
        let Some(buffer) = &self.buffer else {
            return Ok(Vec::new());
        };
        let bytes = context.read(buffer)?;
        Ok(match self.spec.precision {
            Precision::F32 => bytes
                .chunks_exact(4)
                .map(|bytes| f64::from(f32::from_ne_bytes(bytes.try_into().unwrap())))
                .collect(),
            Precision::F64 => bytes
                .chunks_exact(8)
                .map(|bytes| f64::from_ne_bytes(bytes.try_into().unwrap()))
                .collect(),
        })
    }
}

/// Deferred import of supplied host numbers into the representation selected later.
pub struct Upload {
    /// Structural extent declared before numerical filling.
    len: usize,
}

impl Upload {
    /// Describes an import without uploading or converting numbers.
    pub fn new(len: usize) -> Self {
        Self { len }
    }
}

impl Operation<Host<Vec<f64>>> for Upload {
    type Output = Series;
    fn name(&self) -> &str {
        "upload-series"
    }
    fn requirements(&self, requirements: &mut Requirements) -> Result<()> {
        requirements.provide_default(Precision::F32)
    }
    fn prepare(
        &self,
        context: &PrepareContext<'_>,
        _: &(),
    ) -> Result<PreparedOperation<Host<Vec<f64>>, Series>> {
        let spec = SeriesSpec {
            len: self.len,
            precision: *context.binding::<Precision>().unwrap(),
        };
        Ok(PreparedOperation::new(
            spec.clone(),
            move |context, input: &Host<Vec<f64>>| {
                if input.get().len() != spec.len {
                    return Err(Error::new(
                        Phase::Initialization,
                        "source length differs from declared extent",
                    ));
                }
                let buffer = if spec.len == 0 {
                    None
                } else {
                    Some(match spec.precision {
                        Precision::F32 => {
                            let values = input
                                .get()
                                .iter()
                                .map(|value| *value as f32)
                                .collect::<Vec<_>>();
                            context.upload(f32::as_bytes(&values))?
                        }
                        Precision::F64 => context.upload(f64::as_bytes(input.get()))?,
                    })
                };
                Ok(Series {
                    buffer,
                    spec: spec.clone(),
                })
            },
        ))
    }
}

/// Stateless fixture operation whose numerical loop lives entirely in CubeCL.
pub struct Increment;

/// Portable elementwise kernel: one result for each logical input index.
#[cube(launch)]
fn increment<F: Float>(input: &[F], output: &mut [F]) {
    if ABSOLUTE_POS < input.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] + F::new(1.0_f32);
    }
}

impl Operation<Series> for Increment {
    type Output = Series;
    fn name(&self) -> &str {
        "increment-series"
    }
    fn prepare(
        &self,
        _: &PrepareContext<'_>,
        input: &SeriesSpec,
    ) -> Result<PreparedOperation<Series, Series>> {
        let spec = input.clone();
        Ok(PreparedOperation::new(
            spec.clone(),
            move |context, input: &Series| {
                let Some(source) = &input.buffer else {
                    return Ok(Series {
                        buffer: None,
                        spec: spec.clone(),
                    });
                };
                let output = context.allocate(source.byte_len())?;
                let count = u32::try_from(spec.len).map_err(|_| {
                    Error::new(
                        Phase::Preparation,
                        "fixture length exceeds CubeCL index range",
                    )
                })?;
                // One unit traverses the grid. Each argument has len elements of the
                // bound precision, source/output allocations are disjoint, and all
                // accesses are guarded. No handle escapes the scoped callback.
                unsafe {
                    context.launch(&[source], &[&output], |client, inputs, outputs| {
                        match spec.precision {
                            Precision::F32 => increment::launch::<f32>(
                                client,
                                CubeCount::Static(count, 1, 1),
                                CubeDim::new_1d(1),
                                BufferArg::from_raw_parts(inputs[0].clone(), spec.len),
                                BufferArg::from_raw_parts(outputs[0].clone(), spec.len),
                            ),
                            Precision::F64 => increment::launch::<f64>(
                                client,
                                CubeCount::Static(count, 1, 1),
                                CubeDim::new_1d(1),
                                BufferArg::from_raw_parts(inputs[0].clone(), spec.len),
                                BufferArg::from_raw_parts(outputs[0].clone(), spec.len),
                            ),
                        }
                        Ok(())
                    })?;
                }
                Ok(Series {
                    buffer: Some(output),
                    spec: spec.clone(),
                })
            },
        ))
    }
}
