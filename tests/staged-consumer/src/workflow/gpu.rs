//! Arithmetic GPU qualification registration. Cost estimates are controlled test
//! inputs for admission/placement acceptance, not production performance models.
use crate::{AddOne, Precision, Series, SeriesSpec, SeriesTotal, SeriesValues, Upload};
use scientific_workflow::{
    ComputeRequirement, InitializationContext, UnitResult,
    simulation::{Measurement, RunningSimulation, Simulation},
    state::{StateSchemaProvider, StateTime},
};
use serde::Deserialize;
use staged_compute::{
    Bindings, Definition, ExecutionProfile, ExecutionTarget, Host, ImplementationEstimate, Input,
    Operation, PrepareContext, PreparedOperation, PreparedTransition, Requirements, Result,
    ScalarFormat, StatefulInstance, Transition,
};
use std::time::Duration;

fn profile(bytes: usize) -> ExecutionProfile {
    ExecutionProfile::Portable(ImplementationEstimate {
        cpu: Duration::from_millis(1),
        gpu: Duration::from_nanos(1),
        gpu_memory_bytes: bytes,
        formats: vec![ScalarFormat::Float32],
        provenance: "controlled Workflow CUDA qualification; not measured costs".into(),
    })
}
struct QualifiedUpload {
    len: usize,
}
impl Operation<Host<Vec<f64>>> for QualifiedUpload {
    type Output = Series;
    fn name(&self) -> &str {
        "workflow-gpu-upload-fixture"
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
            .with_execution(profile(self.len * 4)))
    }
}
struct QualifiedAdvance {
    bytes: usize,
}
impl Transition<Series> for QualifiedAdvance {
    fn name(&self) -> &str {
        "workflow-gpu-advance-fixture"
    }
    fn prepare(
        &self,
        context: &PrepareContext<'_>,
        metadata: &SeriesSpec,
    ) -> Result<PreparedTransition<Series>> {
        Ok(AddOne
            .prepare(context, metadata)?
            .with_execution(profile(self.bytes)))
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    initial_conditions: Vec<f64>,
}
struct GpuSeries {
    initial_conditions: Vec<f64>,
}
struct RunningGpuSeries {
    state: StatefulInstance<Series>,
}

#[scientific_workflow::simulation("staged-gpu-qualification")]
impl Simulation for GpuSeries {
    type Parameters = Parameters;
    type Running = RunningGpuSeries;
    const COMPUTE: ComputeRequirement = ComputeRequirement::BackendManaged;
    fn observation_schema() -> StateSchemaProvider {
        StateSchemaProvider::new(
            "staged-consumer.gpu-qualification.v1",
            br#"{"fields":[{"name":"values"},{"name":"total"}]}"#,
        )
    }
    fn define(parameters: Parameters) -> UnitResult<Self> {
        u32::try_from(parameters.initial_conditions.len())?;
        Ok(Self {
            initial_conditions: parameters.initial_conditions,
        })
    }
    fn start(self, initialization: &InitializationContext) -> UnitResult<RunningGpuSeries> {
        let context = super::unit::execution_context(initialization)?;
        let len = self.initial_conditions.len();
        let definition = Definition::input(Input::owned(Host::new(self.initial_conditions)))
            .then(QualifiedUpload { len })
            .with_transition(QualifiedAdvance { bytes: len * 4 });
        let state = definition.initialize_with(&context, Bindings::new().with(Precision::F32))?;
        if state.placement_report().target != ExecutionTarget::Gpu {
            return Err("GPU qualification fixture did not select a GPU".into());
        }
        Ok(RunningGpuSeries { state })
    }
}
impl RunningSimulation for RunningGpuSeries {
    fn time(&self) -> StateTime {
        StateTime::from_iteration(self.state.completed_steps())
    }
    fn advance(&mut self) -> UnitResult {
        Ok(self.state.execute()?)
    }
    fn observe(&self, observable: &str) -> UnitResult<Measurement> {
        match observable {
            "values" => Ok(Measurement::new(self.state.observe_with(SeriesValues)?)),
            "total" => Ok(Measurement::new(self.state.observe_with(SeriesTotal)?)),
            _ => Err(format!("unknown qualification observable `{observable}`").into()),
        }
    }
}
