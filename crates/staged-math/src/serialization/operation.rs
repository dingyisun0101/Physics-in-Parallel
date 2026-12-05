//! Preparation retains endpoints and borrows; execution performs I/O exactly once.
use super::{Record, SerializationDestination, SerializationSource};
use crate::Result;

/// Prepared canonical write; it borrows the object until this operation executes or is dropped.
pub struct PreparedSerialization<'a> {
    destination: SerializationDestination<'a>,
    snapshot: Box<dyn FnOnce() -> Result<Record> + Send + 'a>,
}
impl<'a> PreparedSerialization<'a> {
    pub(crate) fn new(
        destination: impl Into<SerializationDestination<'a>>,
        snapshot: impl FnOnce() -> Result<Record> + Send + 'a,
    ) -> Result<Self> {
        let destination = destination.into();
        destination.validate()?;
        Ok(Self {
            destination,
            snapshot: Box::new(snapshot),
        })
    }
    /// Captures coherent values and writes the canonical record; file replacement is atomic.
    pub fn execute(self) -> Result<()> {
        let record = (self.snapshot)()?;
        self.destination.write(&record)
    }
}
/// Prepared canonical read; its result retains encoded numbers rather than filled numerical state.
pub struct PreparedDeserialization<'a, Object> {
    source: SerializationSource<'a>,
    restore: fn(Record) -> Result<Object>,
    conversion: Option<&'static str>,
}
impl<'a, Object> PreparedDeserialization<'a, Object> {
    pub(crate) fn new(
        source: impl Into<SerializationSource<'a>>,
        restore: fn(Record) -> Result<Object>,
    ) -> Result<Self> {
        let source = source.into();
        source.validate()?;
        Ok(Self {
            source,
            restore,
            conversion: None,
        })
    }
    /// Installs one explicit new-owner conversion; later requests cannot replace that choice.
    pub(crate) fn with_conversion<R: crate::scalar::Representation>(
        mut self,
        restore: fn(Record) -> Result<Object>,
    ) -> Result<Self> {
        if let Some(previous) = self.conversion {
            return Err(crate::Error::new(
                crate::ErrorKind::Representation,
                format!(
                    "deserialization already has an explicit conversion to {previous}; choose the target representation once"
                ),
            ));
        }
        self.conversion = Some(std::any::type_name::<R>());
        self.restore = restore;
        Ok(self)
    }
    /// Reads and validates metadata, returning a definition whose numerical filling remains deferred.
    pub fn execute(self) -> Result<Object> {
        (self.restore)(self.source.read()?)
    }
}

impl<Object: crate::execution::MathematicalObject> crate::initialization::InitializerRecipe<Object>
    for PreparedDeserialization<'_, Object>
{
    /// Reads structural metadata while binding a source; numerical decoding still waits for launch.
    fn define(self, axes: &[crate::domain::Axis]) -> Result<Object> {
        let object = self.execute()?;
        crate::domain::compatible_axes(
            axes,
            crate::execution::object::Sealed::capture(&object).axes(),
        )?;
        crate::execution::object::Sealed::initializer_with_axes(object, axes)
    }
}
