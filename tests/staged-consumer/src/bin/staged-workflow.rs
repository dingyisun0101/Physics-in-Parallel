//! Real model-linked Workflow runner used by CPU integration qualification.

fn main() {
    if let Err(error) = staged_consumer::run_workflow() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
