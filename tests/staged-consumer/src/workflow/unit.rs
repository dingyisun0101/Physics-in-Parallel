//! A retained arithmetic fixture; Workflow records independent host snapshots.

use scientific_workflow::{CpuAllocation, prelude::*, state::StateSchemaProvider};
use serde::Deserialize;
use staged_compute::{
    Bindings, Context, CpuResources, Definition, Host, Input, ResourceLease, StatefulInstance,
};
use std::{path::Path, sync::Arc};

use crate::{AddOne, Precision, Series, Upload};

/// The adapter owns the foreign token; neither crate depends on the other.
struct WorkflowAdmission {
    _allocation: CpuAllocation,
}
impl ResourceLease for WorkflowAdmission {}

/// Fixture configuration, separate from the compute crate's policy-free core.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Constants {
    /// Supplied values, converted only during initialization.
    initial: Vec<f64>,
    /// Scientific transition target.
    steps: u64,
    /// Select f64 once at preparation; the default fixture policy is f32.
    #[serde(default)]
    double: bool,
    /// Optional intentional application failure after a completed kernel.
    #[serde(default)]
    /// Optional application failure boundary.
    fail_at: Option<u64>,
}

/// Owns resident arithmetic state and the canonical recorded host state.
struct SeriesUnit {
    /// Backend-owned retained values, with their admitted resource lifetime.
    resident: StatefulInstance<Series>,
    /// Stable host observation exposed to Workflow at coordinated boundaries.
    state: SystemState,
    /// Final scientific iteration.
    target: u64,
    /// Optional application failure boundary.
    fail_at: Option<u64>,
}

#[scientific_workflow::execution_unit("staged-series")]
impl ExecutionUnit for SeriesUnit {
    type Constants = Constants;
    const COMPUTE: ComputeRequirement = ComputeRequirement::ExclusiveCpu;

    fn standard_state_schema() -> Option<StateSchemaProvider> {
        Some(StateSchemaProvider::new(
            "staged-consumer.series.v1",
            br#"{"fields":[{"name":"values"}]}"#,
        ))
    }

    fn initialize(
        constants: Constants,
        schema: &SystemStateSchema,
        facts: &InitializationContext,
    ) -> UnitResult<Self> {
        let allocation = facts
            .cpu_allocation()
            .ok_or("exclusive CPU admission is missing")?
            .clone();
        let resources = CpuResources::exclusive(allocation.capacity())?;
        let context = Context::cpu_with_resources(
            resources,
            Some(Arc::new(WorkflowAdmission {
                _allocation: allocation,
            })),
        )?;
        let len = constants.initial.len();
        let definition = Definition::input(Input::owned(Host::new(constants.initial)))
            .then(Upload::new(len))
            .with_transition(AddOne);
        let precision = if constants.double {
            Precision::F64
        } else {
            Precision::F32
        };
        let resident = definition.initialize_with(&context, Bindings::new().with(precision))?;
        let mut state = schema.create_empty_state(StateTime::from_iteration(0));
        state.initialize_payload("values", resident.observe()?)?;
        Ok(Self {
            resident,
            state,
            target: constants.steps,
            fail_at: constants.fail_at,
        })
    }

    fn member_count(&self) -> usize {
        1
    }

    fn member(&self, index: usize) -> Option<MemberView<'_>> {
        (index == 0).then(|| {
            MemberView::new(
                "series",
                &self.state,
                (self.state.time().iteration() == self.target)
                    .then_some(MemberCompletion::without_reason()),
                Some(self.target),
            )
        })
    }

    fn step(&mut self) -> UnitResult {
        // Two retained kernel transitions per observation boundary. Intermediate
        // resident values stay on the backend; the application chooses this cadence.
        for _ in 0..2 {
            if self.state.time().iteration() == self.target {
                break;
            }
            self.resident.execute()?;
            self.state.advance_time(None)?;
            if self.fail_at == Some(self.state.time().iteration()) {
                return Err("requested fixture failure after a completed kernel".into());
            }
        }
        *self.state.payload_mut::<Vec<f64>>("values")? = self.resident.observe()?;
        Ok(())
    }
}

/// Runs the model-linked Workflow engine, including its standard CLI commands.
pub fn run_workflow() -> UnitResult {
    scientific_workflow::run(Path::new("."))?;
    Ok(())
}
