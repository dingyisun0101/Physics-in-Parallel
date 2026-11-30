//! Hardware inventory and explicit backend verification through our API alone.
use staged_compute::{ComputeEnvironment, ExecutionContext, ExecutionMode, Result};

fn main() -> Result<()> {
    println!("{}", ComputeEnvironment::inspect());
    let configuration = ExecutionContext::builder().mode(ExecutionMode::Mixed);
    let execution_context = if std::env::args().any(|argument| argument == "--require-gpu") {
        configuration.require_gpu().build()?
    } else {
        configuration.build()?
    };
    println!("{:?}", execution_context.report());
    println!("{:?}", execution_context.verify()?);
    assert_eq!(execution_context.resident_bytes(), 0);
    Ok(())
}
