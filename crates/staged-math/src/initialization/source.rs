use crate::{Error, ErrorKind, Result, scalar::Representation};
use std::{
    any::Any,
    sync::{Arc, OnceLock},
};

type ErasedValues = Arc<dyn Any + Send + Sync>;
/// Immutable typed data or raw input whose decoder is deferred until launch.
enum Source {
    Native(ErasedValues),
    Deferred {
        decode: Box<dyn Fn() -> Result<ErasedValues> + Send + Sync>,
        values: OnceLock<Result<ErasedValues>>,
    },
}

/// Immutable typed input; erasure is resolved once outside numerical loops.
#[derive(Clone)]
pub(crate) struct NativeValues {
    /// Source format must match the separately selected object dtype; it never selects that dtype.
    pub(crate) representation: &'static str,
    /// Known cardinality can be checked without inspecting or decoding entries.
    pub(crate) length: usize,
    /// Original Vec<R>, retaining full-width integers and complex components.
    values: Arc<Source>,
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
            values: Arc::new(Source::Native(Arc::new(values))),
        }
    }

    /// Shares immutable source input after one binding check, without cloning data.
    pub(crate) fn shared_values<R: Representation>(&self) -> Result<Arc<Vec<R>>> {
        let values = match self.values.as_ref() {
            Source::Native(values) => values,
            Source::Deferred { decode, values } => {
                values.get_or_init(decode).as_ref().map_err(Clone::clone)?
            }
        };
        Arc::clone(values).downcast::<Vec<R>>().map_err(|_| {
            Error::new(
                ErrorKind::Representation,
                "typed input would require an implicit cast",
            )
        })
    }
    /// Retains immutable encoded input; this callback never runs during preparation.
    pub(crate) fn deferred<R: Representation>(
        length: usize,
        decode: impl Fn() -> Result<Vec<R>> + Send + Sync + 'static,
    ) -> Self {
        Self {
            representation: std::any::type_name::<R>(),
            length,
            values: Arc::new(Source::Deferred {
                decode: Box::new(move || {
                    let values = decode()?;
                    if values.len() != length {
                        return Err(Error::new(
                            ErrorKind::Indices,
                            "decoded source cardinality differs from its declared metadata",
                        ));
                    }
                    Ok(Arc::new(values) as ErasedValues)
                }),
                values: OnceLock::new(),
            }),
        }
    }
}

/// Already selected source width; lazy decoding and downcasting happen only once.
pub(crate) struct BoundSource<R: Representation> {
    source: NativeValues,
    values: OnceLock<Result<Arc<Vec<R>>>>,
}
impl<R: Representation> BoundSource<R> {
    /// Checks metadata without invoking the decoder or filling numerical storage.
    pub(crate) fn new(source: NativeValues) -> Result<Self> {
        if source.representation != std::any::type_name::<R>() {
            return Err(Error::new(
                ErrorKind::Representation,
                format!(
                    "source uses {}; object uses {}; select a matching representation or request an explicit conversion",
                    source.representation,
                    std::any::type_name::<R>()
                ),
            ));
        }
        Ok(Self {
            source,
            values: OnceLock::new(),
        })
    }
    /// Returns immutable input materialized on the first launch, never during prepare.
    pub(crate) fn get(&self) -> Result<&[R]> {
        self.values
            .get_or_init(|| self.source.shared_values::<R>())
            .as_ref()
            .map(|values| values.as_slice())
            .map_err(Clone::clone)
    }
}
