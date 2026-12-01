use super::Error;
/// A failed consuming operation, retaining its source owner for explicit recovery.
/// Numerical and shape validation preserve the source; backend failures retain compute's invalid-state rules.
pub struct OperationFailure<Source> {
    error: Error,
    source: Source,
}
impl<Source> OperationFailure<Source> {
    /// Keeps the failure and source together without changing either mathematical binding.
    pub(crate) fn new(error: Error, source: Source) -> Self {
        Self { error, source }
    }
    /// Borrows the precise numerical or lifecycle diagnostic.
    pub fn error(&self) -> &Error {
        &self.error
    }
    /// Recovers the consumed source owner; inspect the diagnostic for backend failure status.
    pub fn into_source(self) -> Source {
        self.source
    }
}
impl<Source> std::fmt::Debug for OperationFailure<Source> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OperationFailure")
            .field("error", &self.error)
            .field("source_type", &std::any::type_name::<Source>())
            .finish_non_exhaustive()
    }
}
impl<Source> std::fmt::Display for OperationFailure<Source> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.error.fmt(f)
    }
}
impl<Source> std::error::Error for OperationFailure<Source> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.error)
    }
}
impl<Source> From<OperationFailure<Source>> for Error {
    fn from(failure: OperationFailure<Source>) -> Self {
        failure.error
    }
}

impl<Source> From<Box<OperationFailure<Source>>> for Error {
    fn from(failure: Box<OperationFailure<Source>>) -> Self {
        failure.error
    }
}
