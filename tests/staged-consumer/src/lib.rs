//! External consumer fixtures for staged-compute's public contracts.

#[cfg(test)]
mod composition;
mod fixture;
pub use fixture::{Increment, Precision, Series, SeriesSpec, Upload};
mod step;
pub use step::AddOne;
mod simulation;
pub use simulation::{
    PreparedSeriesSimulation, RunningSeriesSimulation, SeriesSimulation, SeriesTotal, SeriesValues,
};
#[cfg(feature = "performance")]
mod performance;
#[cfg(feature = "performance")]
pub use performance::run_performance;
#[cfg(test)]
mod resources;
#[cfg(test)]
mod retained;
#[cfg(feature = "workflow")]
mod workflow;
#[cfg(feature = "workflow")]
pub use workflow::run_workflow;

#[cfg(test)]
mod tests {
    use cubecl::prelude::*;

    #[cube(launch)]
    fn increment(input: &[f32], output: &mut [f32]) {
        if ABSOLUTE_POS < input.len() {
            output[ABSOLUTE_POS] = input[ABSOLUTE_POS] + 1.0;
        }
    }

    #[test]
    fn cubecl_cpu_runtime_executes_a_real_kernel() {
        let client = cubecl::Device::cpu().unwrap().client();
        let input = [0.0_f32, -1.0, 2.0, 15.0];
        let source = client.create_from_slice(f32::as_bytes(&input));
        let output = client.empty(size_of_val(&input));
        // Both buffers contain four f32 elements; one cube covers every index.
        unsafe {
            increment::launch(
                &client,
                CubeCount::new_single(),
                CubeDim::new_1d(4),
                BufferArg::from_raw_parts(source, input.len()),
                BufferArg::from_raw_parts(output.clone(), input.len()),
            );
        }
        let bytes = client.read_one(output).unwrap();
        assert_eq!(f32::from_bytes(&bytes), &[1.0, 0.0, 3.0, 16.0]);
    }

    /// Public lifecycle reaches a real kernel without running loaders during planning.
    #[test]
    fn phase1_public_cpu_path_is_deferred_and_reusable() {
        use staged_compute::{Definition, ExecutionContext, Host, Input};
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        let loads = Arc::new(AtomicUsize::new(0));
        let loader_calls = Arc::clone(&loads);
        let source = Definition::input(Input::deferred((), move |_| {
            loader_calls.fetch_add(1, Ordering::SeqCst);
            Ok(Host::new(vec![0.0_f64, -1.0, 2.0, 15.0]))
        }));
        let definition = source.then(crate::Upload::new(4)).then(crate::Increment);
        let context = ExecutionContext::cpu().unwrap();
        let prepared = definition.prepare(&context).unwrap();
        assert_eq!(loads.load(Ordering::SeqCst), 0);
        assert_eq!(context.resident_bytes(), 0);
        let first = prepared.initialize().unwrap();
        let second = prepared.initialize().unwrap();
        assert_eq!(loads.load(Ordering::SeqCst), 2);
        assert_eq!(first.observe().unwrap(), vec![1.0, 0.0, 3.0, 16.0]);
        assert_eq!(second.observe().unwrap(), first.observe().unwrap());
        drop((first, second, prepared));
        assert_eq!(context.resident_bytes(), 0);
    }

    /// A source/descriptor mismatch cannot return a partially initialized instance.
    #[test]
    fn phase1_initialization_failure_releases_allocations() {
        use staged_compute::{Definition, ExecutionContext, Host, Input, Phase};
        let context = ExecutionContext::cpu().unwrap();
        let definition =
            Definition::input(Input::owned(Host::new(vec![1.0_f64]))).then(crate::Upload::new(2));
        let failure = definition.initialize(&context).err().unwrap();
        assert_eq!(failure.phase(), Phase::Initialization);
        assert_eq!(failure.operation(), Some("upload-series"));
        assert_eq!(context.resident_bytes(), 0);
    }
}
