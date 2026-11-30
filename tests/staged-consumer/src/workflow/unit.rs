//! One model registration; generic Workflow machinery owns run and recording policy.

use scientific_workflow::{
    BackendEnvironment, BackendOptions, ComputeRequirement, CpuAllocation, GpuAllocation,
    InitializationContext, UnitResult,
    simulation::{Measurement, RunningSimulation, Simulation},
    state::{StateSchemaProvider, StateTime},
};
use serde::Deserialize;
use staged_compute::{CpuResources, ExecutionContext, ExecutionMode, ResourceLease};
use std::{path::Path, sync::Arc};

use crate::{Precision, RunningSeriesSimulation, SeriesSimulation, SeriesTotal, SeriesValues};

/// Retains Workflow's admission through the final backend resource owner.
struct WorkflowAdmission {
    _cpu_allocation: CpuAllocation,
    _gpu_allocation: Option<GpuAllocation>,
}
impl ResourceLease for WorkflowAdmission {}

/// Scientific parameters only; run targets and observation cadence live in study.json.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SeriesParameters {
    initial_conditions: Vec<f64>,
    #[serde(default)]
    precision: Precision,
    #[serde(default)]
    fail_at: Option<u64>,
}

/// Deferred application definition; numerical initialization belongs to start.
struct SeriesExperiment {
    simulation: SeriesSimulation,
    precision: Precision,
    fail_at: Option<u64>,
}

#[scientific_workflow::simulation("staged-series")]
impl Simulation for SeriesExperiment {
    type Parameters = SeriesParameters;
    type Running = RunningSeriesExperiment;
    const COMPUTE: ComputeRequirement = ComputeRequirement::BackendManaged;

    fn observation_schema() -> StateSchemaProvider {
        StateSchemaProvider::new(
            "staged-consumer.series-observations.v1",
            br#"{"fields":[{"name":"values"},{"name":"total"}]}"#,
        )
    }

    fn define(parameters: SeriesParameters) -> UnitResult<Self> {
        Ok(Self {
            simulation: SeriesSimulation::define(parameters.initial_conditions)?,
            precision: parameters.precision,
            fail_at: parameters.fail_at,
        })
    }

    fn start(self, initialization: &InitializationContext) -> UnitResult<Self::Running> {
        let execution_context = execution_context(initialization)?;
        Ok(RunningSeriesExperiment {
            running_simulation: self
                .simulation
                .start_with_precision(&execution_context, self.precision)?,
            fail_at: self.fail_at,
        })
    }
}

/// Composes our API with Workflow's opaque admission, without shared dependencies.
pub(super) fn execution_context(
    initialization: &InitializationContext,
) -> UnitResult<ExecutionContext> {
    let cpu_allocation = initialization
        .cpu_allocation()
        .ok_or("backend CPU admission is missing")?
        .clone();
    let gpu_allocation = initialization.gpu_allocation().cloned();
    let options = gpu_allocation
        .as_ref()
        .map(|allocation| allocation.options().clone())
        .unwrap_or_default();
    let mut configuration = ExecutionContext::builder()
        .cpu_resources(CpuResources::exclusive(cpu_allocation.capacity())?)
        .resource_lease(Arc::new(WorkflowAdmission {
            _cpu_allocation: cpu_allocation,
            _gpu_allocation: gpu_allocation,
        }));
    if let BackendOptions::Mixed {
        gpu_device,
        gpu_memory_limit_bytes,
        require_gpu,
    } = options
    {
        configuration = configuration.mode(ExecutionMode::Mixed);
        if let Some(identity) = gpu_device {
            configuration = configuration.gpu_device(identity.parse()?);
        }
        if let Some(limit) = gpu_memory_limit_bytes {
            configuration = configuration.gpu_memory_limit_bytes(limit.get());
        }
        if require_gpu {
            configuration = configuration.require_gpu();
        }
    }
    let context = configuration.build()?;
    let report = context.report();
    let mut devices = vec!["cpu".into()];
    if let Some(gpu) = report.gpu {
        devices.push(gpu.to_string());
    }
    initialization.record_backend_environment(BackendEnvironment {
        implementation: format!("staged-compute {}", staged_compute::VERSION),
        devices,
        fallback: report
            .gpu_diagnostic
            .map(|diagnostic| format!("{diagnostic:?}")),
    })?;
    Ok(context)
}

/// Maps stable configured names to the same typed observables used directly.
struct RunningSeriesExperiment {
    running_simulation: RunningSeriesSimulation,
    fail_at: Option<u64>,
}

impl RunningSimulation for RunningSeriesExperiment {
    fn time(&self) -> StateTime {
        StateTime::from_iteration(self.running_simulation.iteration())
    }

    fn advance(&mut self) -> UnitResult {
        self.running_simulation.advance()?;
        if self.fail_at == Some(self.running_simulation.iteration()) {
            return Err("requested fixture failure after a completed transition".into());
        }
        Ok(())
    }

    fn observe(&self, observable: &str) -> UnitResult<Measurement> {
        match observable {
            "values" => Ok(Measurement::new(
                self.running_simulation.observe(SeriesValues)?,
            )),
            "total" => Ok(Measurement::new(
                self.running_simulation.observe(SeriesTotal)?,
            )),
            _ => Err(format!("unknown series observable `{observable}`").into()),
        }
    }
}

/// Runs the linked engine and its standard check/start/client commands.
pub fn run_workflow() -> UnitResult {
    scientific_workflow::run(Path::new("."))?;
    Ok(())
}
