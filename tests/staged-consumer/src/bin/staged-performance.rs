//! Explicitly invoked release-mode CPU qualification; never runs in cargo test.
fn main() {
    if std::env::args().any(|arg| arg == "--run") {
        staged_consumer::run_performance();
    }
}
