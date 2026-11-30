//! Independently usable model facade over the expert compute extension contracts.

mod observation;
#[cfg(test)]
mod tests;

pub use observation::{SeriesTotal, SeriesValues};

use crate::{AddOne, Precision, Series, Upload};
use staged_compute::{
    Bindings, Definition, Error, ExecutionContext, Host, Input, Observation, Phase, PreparedState,
    Result, StatefulInstance,
};

/// Deferred fixture model: every iteration adds one to each initial value.
/// No physical law is introduced by this arithmetic qualification model.
#[derive(Clone)]
pub struct SeriesSimulation {
    initial_conditions: Vec<f64>,
}

impl SeriesSimulation {
    /// Describes the model without binding precision or filling backend storage.
    pub fn define(initial_conditions: Vec<f64>) -> Result<Self> {
        u32::try_from(initial_conditions.len()).map_err(|_| {
            Error::new(
                Phase::Preparation,
                "series extent exceeds the supported index range",
            )
        })?;
        Ok(Self { initial_conditions })
    }

    /// Starts an independent run using the mathematical owner's f32 default.
    pub fn start(&self, execution_context: &ExecutionContext) -> Result<RunningSeriesSimulation> {
        self.start_with_precision(execution_context, Precision::default())
    }

    /// Selects precision once, at the final launch boundary.
    pub fn start_with_precision(
        &self,
        execution_context: &ExecutionContext,
        precision: Precision,
    ) -> Result<RunningSeriesSimulation> {
        self.prepare_with_precision(execution_context, precision)?
            .start()
    }

    /// Retains a reusable executable with the default mathematical representation.
    pub fn prepare(
        &self,
        execution_context: &ExecutionContext,
    ) -> Result<PreparedSeriesSimulation> {
        self.prepare_with_precision(execution_context, Precision::default())
    }

    /// Binds a reusable executable once without materializing its initial values.
    pub fn prepare_with_precision(
        &self,
        execution_context: &ExecutionContext,
        precision: Precision,
    ) -> Result<PreparedSeriesSimulation> {
        let initial_conditions =
            Definition::input(Input::owned(Host::new(self.initial_conditions.clone())));
        let simulation_definition = initial_conditions
            .then(Upload::new(self.initial_conditions.len()))
            .with_transition(AddOne);
        Ok(PreparedSeriesSimulation {
            executable: simulation_definition
                .prepare_with(execution_context, Bindings::new().with(precision))?,
        })
    }
}

/// Reusable, representation-bound model with no initialized numerical state.
#[derive(Clone)]
pub struct PreparedSeriesSimulation {
    executable: PreparedState<Series>,
}

impl PreparedSeriesSimulation {
    /// Materializes one independent run without repeating policy resolution.
    pub fn start(&self) -> Result<RunningSeriesSimulation> {
        Ok(RunningSeriesSimulation {
            resident_state: self.executable.initialize()?,
        })
    }
}

/// Independently owned live model; its precision and resource context are fixed.
pub struct RunningSeriesSimulation {
    resident_state: StatefulInstance<Series>,
}

impl RunningSeriesSimulation {
    /// Scientific iteration: this model declares one increment per transition.
    pub fn iteration(&self) -> u64 {
        self.resident_state.completed_steps()
    }

    /// Completes one scientific iteration, retaining numerical state in place.
    pub fn advance(&mut self) -> Result<()> {
        self.resident_state.execute()
    }

    /// Advances to an absolute scientific iteration; backward requests are errors.
    pub fn advance_to_iteration(&mut self, target_iteration: u64) -> Result<()> {
        if target_iteration < self.iteration() {
            return Err(Error::new(
                Phase::Execution,
                "target iteration precedes the current simulation iteration",
            ));
        }
        if self.resident_state.is_failed() {
            return Err(Error::new(
                Phase::Execution,
                "simulation failed; start a new independent run",
            ));
        }
        while self.iteration() < target_iteration {
            self.advance()?;
        }
        Ok(())
    }

    /// Evaluates only the requested typed observable and returns an owned result.
    pub fn observe<Measurement: Observation<Series>>(
        &self,
        measurement: Measurement,
    ) -> Result<Measurement::Output> {
        self.resident_state.observe_with(measurement)
    }

    /// Reports the immutable precision selected when this run was prepared.
    pub fn precision(&self) -> Precision {
        *self
            .resident_state
            .binding::<Precision>()
            .expect("series preparation binds its precision")
    }
}
