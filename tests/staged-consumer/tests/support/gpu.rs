//! Shared test-owned portable implementations and controlled cost inputs.
use staged_compute::{
    ExecutionContext, ExecutionMode, ExecutionProfile, Host, ImplementationEstimate, Operation,
    PrepareContext, PreparedOperation, PreparedTransition, Requirements, Result, ScalarFormat,
    Transition, Value,
};
use staged_consumer::{AddOne, Precision, Series, SeriesSpec, Upload};
use std::time::Duration;

pub(super) fn mixed() -> ExecutionContext {
    ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap()
}

pub(super) fn estimate(precision: Precision, bytes: usize, prefer_gpu: bool) -> ExecutionProfile {
    let (cpu, gpu) = if prefer_gpu {
        (Duration::from_millis(1), Duration::from_nanos(1))
    } else {
        (Duration::from_nanos(1), Duration::from_millis(1))
    };
    ExecutionProfile::Portable(ImplementationEstimate {
        cpu,
        gpu,
        gpu_memory_bytes: bytes,
        formats: vec![match precision {
            Precision::F32 => ScalarFormat::Float32,
            Precision::F64 => ScalarFormat::Float64,
        }],
        provenance: "controlled placement-contract test; not a benchmark".into(),
    })
}

pub(super) struct QualifiedUpload {
    pub(super) len: usize,
    pub(super) profile: ExecutionProfile,
}
impl Operation<Host<Vec<f64>>> for QualifiedUpload {
    type Output = Series;
    fn name(&self) -> &str {
        "qualified-upload"
    }
    fn requirements(&self, requirements: &mut Requirements) -> Result<()> {
        Upload::new(self.len).requirements(requirements)
    }
    fn prepare(
        &self,
        context: &PrepareContext<'_>,
        input: &(),
    ) -> Result<PreparedOperation<Host<Vec<f64>>, Series>> {
        Ok(Upload::new(self.len)
            .prepare(context, input)?
            .with_execution(self.profile.clone()))
    }
}
pub(super) struct QualifiedStep {
    pub(super) profile: ExecutionProfile,
    pub(super) edit_first: Option<Vec<u8>>,
}
impl Transition<Series> for QualifiedStep {
    fn name(&self) -> &str {
        "qualified-step"
    }
    fn prepare(
        &self,
        context: &PrepareContext<'_>,
        metadata: &SeriesSpec,
    ) -> Result<PreparedTransition<Series>> {
        let advance = AddOne.prepare(context, metadata)?;
        let edit = self.edit_first.clone();
        Ok(PreparedTransition::new(move |scope, series: &mut Series| {
            if let Some(bytes) = &edit {
                scope.write_range(&series.buffers()[0], 0, bytes)?;
            }
            advance.execute(scope, series)
        })
        .with_execution(self.profile.clone()))
    }
}
