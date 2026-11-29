//! Public composition contracts. Implementation and storage types stay private.
use super::{Domain, Field, ModelError, Profile, Representation};
use crate::math::Tensor;

pub(crate) mod sealed {
    pub trait Formulation {}
    pub trait Prepared {}
}

/// A complete numerical definition that can be prepared with any supported profile.
///
/// Return `impl Formulation` from a model factory to keep representation selection
/// at the call site. The compiler keeps the concrete expression types internally.
pub trait Formulation: sealed::Formulation + Clone + Sized {
    /// Prepares CPU execution with f64 reals, i64 integers and u64 counts.
    fn prepare(self) -> Result<impl Prepared<Representation = Representation>, ModelError> {
        self.prepare_with(Representation::F64)
    }
    /// Validates the definition, binds numbers and allocates reusable CPU buffers.
    fn prepare_with<R: Profile>(
        self,
        representation: R,
    ) -> Result<impl Prepared<Representation = R>, ModelError>;
}

/// A prepared CPU computation with reusable storage.
///
/// Use this bound for application-owned drivers and factories. Numeric kernels
/// remain statically dispatched. GPU execution will have a separate residency
/// contract; this CPU interface promises a borrowed host tensor.
pub trait Prepared: sealed::Prepared {
    /// Concrete scalar bindings selected during preparation.
    type Representation: Profile;
    /// Executes complete simultaneous updates. This does not create a thread pool.
    fn advance(&mut self, steps: usize);
    /// Number of completed updates, wrapping at u64::MAX.
    fn steps(&self) -> u64;
    /// Borrows the current CPU values of a field in their prepared representation.
    fn field<D: Domain>(
        &self,
        field: Field<D>,
    ) -> Result<&Tensor<D::Element<Self::Representation>>, ModelError>;
}
