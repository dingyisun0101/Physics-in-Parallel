//! Owned typed CPU state and immutable representation binding.
use super::super::state::{Kind, Source, Spec};
use super::kernel::{Element, Kernels};
use crate::Precision;

/// Monomorphized CPU arrays; all storage is allocated before transitions.
struct Arrays<F> {
    /// First immutable input.
    a: Vec<F>,
    /// Second immutable input.
    b: Vec<F>,
    /// Authoritative output (one element for reduction).
    out: Vec<F>,
    /// Reused separate-chain scratch, matching the fixture's allocation contract.
    scratch: Vec<F>,
    /// ISA selection retained once with the object's representation.
    kernels: Kernels<F>,
}
impl<F: Element> Arrays<F> {
    /// Generates the same deferred recipe directly into typed owned arrays.
    fn generate(spec: Spec) -> Self {
        Self {
            a: (0..spec.len).map(F::generate).collect(),
            b: vec![F::HALF; spec.len],
            out: vec![F::default(); spec.output_len()],
            scratch: vec![F::default(); spec.partials()],
            kernels: Kernels::new(),
        }
    }
    /// Materializes the one requested scalar type, never during an execution call.
    fn new(spec: Spec, source: &Source) -> Self {
        assert_eq!(source.a.len(), spec.len * F::WIDTH);
        assert_eq!(source.b.len(), spec.len * F::WIDTH);
        Self {
            a: source.a.chunks_exact(F::WIDTH).map(F::decode).collect(),
            b: source.b.chunks_exact(F::WIDTH).map(F::decode).collect(),
            out: vec![F::default(); spec.output_len()],
            scratch: vec![F::default(); spec.partials()],
            kernels: Kernels::new(),
        }
    }
    /// Selects the mathematical operation outside all per-element loops.
    fn execute(&mut self, kind: Kind) {
        // SAFETY: Kernels::new selects only instructions supported by this CPU.
        // Owned disjoint Vec fields and helper length checks establish extents.
        unsafe {
            match kind {
                Kind::Add => (self.kernels.add)(&self.a, &self.b, &mut self.out),
                Kind::Chain => (self.kernels.chain)(&self.a, &self.b, &mut self.out),
                Kind::SeparateChain => {
                    (self.kernels.add)(&self.a, &self.b, &mut self.out);
                    (self.kernels.add)(&self.out, &self.b, &mut self.scratch);
                    (self.kernels.add)(&self.scratch, &self.b, &mut self.out);
                }
                Kind::Stencil => (self.kernels.stencil)(&self.a, &mut self.out, 0),
                Kind::Sum => {
                    self.out[0] = self
                        .a
                        .iter()
                        .copied()
                        .fold(F::default(), |sum, value| sum + value)
                }
            }
        }
    }
    /// Completes each mathematical pass in the same admitted CPU pool.
    fn execute_pooled(
        &mut self,
        kind: Kind,
        context: &staged_compute::KernelContext<'_>,
    ) -> staged_compute::Result<()> {
        use super::parallel;
        match kind {
            Kind::Add => {
                parallel::pointwise(context, &self.a, &self.b, &mut self.out, self.kernels.add)
            }
            Kind::Chain => {
                parallel::pointwise(context, &self.a, &self.b, &mut self.out, self.kernels.chain)
            }
            Kind::SeparateChain => {
                parallel::pointwise(context, &self.a, &self.b, &mut self.out, self.kernels.add)?;
                parallel::pointwise(
                    context,
                    &self.out,
                    &self.b,
                    &mut self.scratch,
                    self.kernels.add,
                )?;
                parallel::pointwise(
                    context,
                    &self.scratch,
                    &self.b,
                    &mut self.out,
                    self.kernels.add,
                )
            }
            Kind::Stencil => {
                parallel::stencil(context, &self.a, &mut self.out, self.kernels.stencil)
            }
            // Match PiP's serial logical reduction order, including general inputs.
            Kind::Sum => {
                self.execute(kind);
                Ok(())
            }
        }
    }
    /// Explicit owned observation, without exposing a mutable storage alias.
    fn observe(&self) -> Vec<f64> {
        self.out.iter().copied().map(F::observe).collect()
    }
}

/// One bound scalar representation, dispatched once outside the numerical loop.
enum Storage {
    /// Native single-precision arrays.
    F32(Arrays<f32>),
    /// Native double-precision arrays.
    F64(Arrays<f64>),
}
/// Opaque typed CPU state; representation details remain within this module.
pub(in crate::performance) struct NativeData {
    /// Exactly one materialized scalar representation.
    storage: Storage,
}
impl NativeData {
    /// Fills a generative initializer without packing or transporting bytes.
    pub(in crate::performance) fn generate(spec: Spec) -> Self {
        Self {
            storage: match spec.precision {
                Precision::F32 => Storage::F32(Arrays::generate(spec)),
                Precision::F64 => Storage::F64(Arrays::generate(spec)),
            },
        }
    }
    /// Constructs independent numerical state in the requested representation.
    pub(in crate::performance) fn new(spec: Spec, source: &Source) -> Self {
        Self {
            storage: match spec.precision {
                Precision::F32 => Storage::F32(Arrays::new(spec, source)),
                Precision::F64 => Storage::F64(Arrays::new(spec, source)),
            },
        }
    }
    /// Executes through the fixed scalar/ISA binding.
    pub(in crate::performance) fn execute(&mut self, kind: Kind) {
        match &mut self.storage {
            Storage::F32(data) => data.execute(kind),
            Storage::F64(data) => data.execute(kind),
        }
    }
    /// Dispatches representation once before entering scoped native jobs.
    pub(in crate::performance) fn execute_pooled(
        &mut self,
        kind: Kind,
        context: &staged_compute::KernelContext<'_>,
    ) -> staged_compute::Result<()> {
        match &mut self.storage {
            Storage::F32(data) => data.execute_pooled(kind, context),
            Storage::F64(data) => data.execute_pooled(kind, context),
        }
    }
    /// Copies the authoritative output at the observation boundary.
    pub(in crate::performance) fn observe(&self) -> Vec<f64> {
        match &self.storage {
            Storage::F32(data) => data.observe(),
            Storage::F64(data) => data.observe(),
        }
    }
}
