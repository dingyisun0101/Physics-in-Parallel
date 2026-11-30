use std::fmt;

/// Lifecycle boundary at which a failure was detected.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Phase {
    /// Invalid definition or dependency contract.
    Definition,
    /// Unsupported or conflicting binding requirements.
    Preparation,
    /// Failure to materialize initial state.
    Initialization,
    /// Failure during a retained transition.
    Execution,
    /// Failure to produce an independent host snapshot.
    Observation,
    /// An unavailable or unenforceable resource allocation.
    Resource,
    /// A backend initialization or synchronization failure.
    Backend,
}

/// A failure preserving phase, operation context and its underlying cause.
#[derive(Debug)]
pub struct Error {
    /// Owning lifecycle boundary; inspect through [`Self::phase`].
    phase: Phase,
    /// Diagnostic description; never an invented replacement result.
    message: String,
    /// Operation that first supplied useful diagnostic context.
    operation: Option<String>,
    /// Original backend/application error, when supplied.
    cause: Option<Box<dyn std::error::Error + Send + Sync>>,
}

/// Result returned by definition, preparation and execution contracts.
pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// Constructs a failure without an underlying external error.
    pub fn new(phase: Phase, message: impl Into<String>) -> Self {
        Self {
            phase,
            message: message.into(),
            operation: None,
            cause: None,
        }
    }

    /// Retains an original application or backend error as the source.
    pub fn caused_by(phase: Phase, cause: impl std::error::Error + Send + Sync + 'static) -> Self {
        Self {
            phase,
            message: cause.to_string(),
            operation: None,
            cause: Some(Box::new(cause)),
        }
    }

    /// Returns the boundary that detected the failure.
    pub fn phase(&self) -> Phase {
        self.phase
    }

    /// Returns the affected operation, if known.
    pub fn operation(&self) -> Option<&str> {
        self.operation.as_deref()
    }

    /// Adds operation context without replacing an earlier, more specific owner.
    pub fn in_operation(mut self, name: impl Into<String>) -> Self {
        if self.operation.is_none() {
            self.operation = Some(name.into());
        }
        self
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.phase)?;
        if let Some(name) = &self.operation {
            write!(f, " in {name}")?;
        }
        write!(f, ": {}", self.message)
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.cause
            .as_deref()
            .map(|cause| cause as &(dyn std::error::Error + 'static))
    }
}
