/// Requests independently mutable result values.
#[derive(Clone, Copy, Debug)]
pub struct NewObject;

/// Requests updating the mutably borrowed receiver without rebinding it.
#[derive(Clone, Copy, Debug)]
pub struct ThisObject;

/// Explicitly requested mathematical result domain, distinct from machine width.
pub struct CodomainDestination<Destination, D: crate::domain::Domain> {
    /// The only supported result destination here is the zero-sized NewObject capability.
    pub(crate) _destination: std::marker::PhantomData<Destination>,
    /// A mathematical kind with no runtime mode flag.
    domain: std::marker::PhantomData<D>,
}

impl NewObject {
    /// Explicitly permits the domain embedding required by the next operation.
    pub fn codomain<D: crate::domain::Domain>(self) -> CodomainDestination<Self, D> {
        CodomainDestination {
            _destination: std::marker::PhantomData,
            domain: std::marker::PhantomData,
        }
    }
}

/// A single-use operation adapter; consuming it prevents sticky destination modes.
#[must_use = "select a mathematical operation to describe or perform work"]
pub(crate) struct ResultWriter<Source, Destination> {
    /// Borrowed source or source access capability.
    pub(crate) source: Source,
    /// Explicit destination, encoded by its type.
    pub(crate) destination: Destination,
}

/// Selects where exactly one subsequent operation writes its result.
pub(crate) trait WriteResultTo<Destination>: Sized {
    /// Adapter retaining the source and destination's borrowing requirements.
    type Writer;
    /// Selects a destination without performing numerical work.
    fn write_result_to(self, destination: Destination) -> Self::Writer;
}

impl<'a, T: ?Sized, D> WriteResultTo<D> for &'a T {
    type Writer = ResultWriter<&'a T, D>;
    fn write_result_to(self, destination: D) -> Self::Writer {
        ResultWriter {
            source: self,
            destination,
        }
    }
}
impl<'a, T: ?Sized, D> WriteResultTo<D> for &'a mut T {
    type Writer = ResultWriter<&'a mut T, D>;
    fn write_result_to(self, destination: D) -> Self::Writer {
        ResultWriter {
            source: self,
            destination,
        }
    }
}
