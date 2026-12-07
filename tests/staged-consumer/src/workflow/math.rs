//! A Workflow model uses only mathematical definitions and the existing admission adapter.
use crate::Precision;
use scientific_workflow::{
    ComputeRequirement, InitializationContext, UnitResult,
    simulation::{Measurement, RunningSimulation, Simulation},
    state::{StateSchemaProvider, StateTime},
};
use serde::Deserialize;
use staged_math::{
    MathematicalOperations, ThisObject,
    execution::{StatefulObjectCollectionState, UpdatePlan},
    initialization::{self, Initializer},
    tensor::{Axis, Tensor},
};

/// Exact decimal descriptions stay unresolved until the admitted environment starts the model.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    entries: usize,
    initial_value: String,
    increment: String,
    #[serde(default)]
    precision: Precision,
}
/// Independent numerical definition; Workflow owns stopping, recording and files.
struct Experiment {
    values: Tensor,
    computation: UpdatePlan,
    precision: Precision,
}
#[scientific_workflow::simulation("staged-math-series")]
impl Simulation for Experiment {
    type Parameters = Parameters;
    type Running = RunningExperiment;
    const COMPUTE: ComputeRequirement = ComputeRequirement::BackendManaged;
    fn observation_schema() -> StateSchemaProvider {
        StateSchemaProvider::new(
            "staged-math.series-observations.v1",
            br#"{"fields":[{"name":"values"}]}"#,
        )
    }
    fn define(parameters: Parameters) -> UnitResult<Self> {
        let mut values =
            Tensor::declare([Axis::with_length(parameters.entries)?.with_name("entry")?])?;
        values.with_initializer(initialization::constant(Initializer::from_real_decimal(
            parameters.initial_value,
        )?))?;
        values = match parameters.precision {
            Precision::F32 => values.with_representation::<f32>()?,
            Precision::F64 => values.with_representation::<f64>()?,
        };
        let mut increment = Tensor::declare(values.axes().to_vec())?;
        increment.with_initializer(initialization::constant(Initializer::from_real_decimal(
            parameters.increment,
        )?))?;
        let update = (&mut values)
            .tensor_addition(&increment)
            .write_result_to(ThisObject)?;
        let computation = UpdatePlan::ordered((update,));
        Ok(Self {
            values,
            computation,
            precision: parameters.precision,
        })
    }
    fn start(self, initialization: &InitializationContext) -> UnitResult<Self::Running> {
        let context = super::unit::execution_context(initialization)?;
        let state = self.computation.prepare(&context)?.instantiate()?;
        let expected = match self.precision {
            Precision::F32 => std::any::type_name::<f32>(),
            Precision::F64 => std::any::type_name::<f64>(),
        };
        if state.representation_of(&self.values)? != expected {
            return Err("mathematical series did not retain its prepared precision".into());
        }
        Ok(RunningExperiment {
            values: self.values,
            state,
            precision: self.precision,
        })
    }
}
/// Authoritative numerical values stay inside the retained state; no host mirror is maintained.
struct RunningExperiment {
    values: Tensor,
    state: StatefulObjectCollectionState,
    precision: Precision,
}
impl RunningSimulation for RunningExperiment {
    fn time(&self) -> StateTime {
        StateTime::from_iteration(self.state.completed_steps())
    }
    fn advance(&mut self) -> UnitResult {
        self.state.execute()?;
        Ok(())
    }
    fn observe(&self, observable: &str) -> UnitResult<Measurement> {
        if observable != "values" {
            return Err(format!("unknown mathematical series observable {observable:?}").into());
        }
        let values = self.state.observe(&self.values)?;
        Ok(match self.precision {
            Precision::F32 => Measurement::new(values.native_values::<f32>()?.to_vec()),
            Precision::F64 => Measurement::new(values.native_values::<f64>()?.to_vec()),
        })
    }
}
