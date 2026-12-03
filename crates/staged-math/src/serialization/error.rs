//! I/O diagnostics retain the failed endpoint or canonical format operation.
pub(super) fn failure(operation: &str, cause: impl std::fmt::Display) -> crate::Error {
    crate::Error::new(crate::ErrorKind::Execution, format!("{operation}: {cause}"))
}
