//! A complete ordinary-user program; backend integration stays inside the model.
use staged_compute::{ExecutionContext, Result};
use staged_consumer::{SeriesSimulation, SeriesTotal, SeriesValues};

fn main() -> Result<()> {
    let initial_conditions = vec![1.0, 2.0, 3.0];
    let series_simulation = SeriesSimulation::define(initial_conditions)?;
    let execution_context = ExecutionContext::cpu()?;
    let mut running_series_simulation = series_simulation.start(&execution_context)?;
    running_series_simulation.advance_to_iteration(5)?;
    let series_total = running_series_simulation.observe(SeriesTotal)?;
    let final_values = running_series_simulation.observe(SeriesValues)?;
    assert_eq!(series_total, 21.0);
    assert_eq!(final_values, vec![6.0, 7.0, 8.0]);
    Ok(())
}
