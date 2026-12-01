use crate::{KernelContext, Result, Value};

/// One explicit edit of an existing value within its owning resource scope.
///
/// Edits preserve immutable metadata. The owning library must validate numerical
/// failures before changing host data; backend failures may invalidate buffers.
/// This is an immediate edit, not a retained transition or a new preparation.
pub trait Edit<T: Value> {
    /// Result returned after the edit and backend completion both succeed.
    type Output;
    /// Applies the edit without allowing scoped backend handles to escape.
    fn edit(self, context: &KernelContext<'_>, value: &mut T) -> Result<Self::Output>;
}
