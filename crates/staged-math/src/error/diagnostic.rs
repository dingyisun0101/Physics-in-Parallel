/// Category of an invalid mathematical operation or lifecycle request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ErrorKind {
    /// A value or operation is outside its mathematical domain.
    Domain,
    /// The bound representation cannot contain a required result.
    Overflow,
    /// A finite-value requirement was violated.
    NonFinite,
    /// Logical indices, dimensions or selected axes are incompatible.
    Indices,
    /// First-binding or already-bound numerical requirements conflict.
    Representation,
    /// An exact conversion or an algorithm's stated accuracy cannot be guaranteed.
    Inexact,
    /// A requested view or operation has unsafe aliasing.
    Aliasing,
    /// A requested implementation or backend capability is unavailable.
    Unsupported,
    /// The requested algorithm needs an explicit working-storage choice.
    Workspace,
    /// Numerical execution or resource admission failed.
    Execution,
}

/// A failed mathematical operation with a stable category and useful context.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Error {
    /// Machine-readable classification, independent of error text.
    kind: ErrorKind,
    /// Human-readable operation or constraint detail.
    message: String,
}

impl Error {
    /// Creates a categorized error for an owning numerical implementation.
    #[inline(always)]
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
    /// Reports the failure category without parsing its display text.
    pub fn kind(&self) -> ErrorKind {
        self.kind
    }
}
impl std::fmt::Display for Error {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{:?}: {}", self.kind, self.message)
    }
}
impl std::error::Error for Error {}

/// Result of checked construction, mathematical work or execution.
pub type Result<T> = std::result::Result<T, Error>;
