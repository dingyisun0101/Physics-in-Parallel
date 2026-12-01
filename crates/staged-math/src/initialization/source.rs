use crate::{Error, ErrorKind, Result, scalar::Representation};
use std::{any::Any, sync::Arc};

/// Immutable typed input; erasure is resolved once outside numerical loops.
#[derive(Clone)]
pub(crate) struct NativeValues {
    /// Source dtype is a hard binding constraint, never a preferred conversion.
    pub(crate) representation: &'static str,
    /// Known cardinality can be checked without inspecting or decoding entries.
    pub(crate) length: usize,
    /// Original Vec<R>, retaining full-width integers and complex components.
    values: Arc<dyn Any + Send + Sync>,
}

impl std::fmt::Debug for NativeValues {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("NativeValues")
            .field("representation", &self.representation)
            .field("length", &self.length)
            .finish_non_exhaustive()
    }
}

impl NativeValues {
    /// Retains already represented values; no intermediate floating conversion.
    pub(crate) fn new<R: Representation>(values: Vec<R>) -> Self {
        Self {
            representation: std::any::type_name::<R>(),
            length: values.len(),
            values: Arc::new(values),
        }
    }

    /// Shares immutable source input after one binding check, without cloning data.
    pub(crate) fn shared_values<R: Representation>(&self) -> Result<Arc<Vec<R>>> {
        Arc::clone(&self.values).downcast::<Vec<R>>().map_err(|_| {
            Error::new(
                ErrorKind::Representation,
                "typed input would require an implicit cast",
            )
        })
    }
}
