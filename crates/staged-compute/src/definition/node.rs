use crate::prepare::NodePlan;
use crate::{PrepareContext, Requirements, Result};
use std::{any::Any, sync::Arc};

/// Shared typed data behind the private graph boundary.
pub(crate) type Erased = Arc<dyn Any + Send + Sync>;
/// Pure operation-lowering callback, invoked once after requirement resolution.
type Lower = dyn Fn(&PrepareContext<'_>, &[Erased]) -> Result<NodePlan> + Send + Sync;
/// Requirement declaration callback, invoked before any node is lowered.
type Declare = dyn Fn(&mut Requirements) -> Result<()> + Send + Sync;

/// An immutable DAG node. Edges point only at previously constructed nodes.
pub(crate) struct Node {
    /// Operation owner used in failures.
    pub(crate) name: String,
    /// Ordered dependencies; initialization preserves this order.
    pub(crate) inputs: Vec<Arc<Node>>,
    /// Policy constraints supplied by the operation's owning library.
    pub(crate) declare: Arc<Declare>,
    /// Lowering implementation; cannot inspect unmaterialized numerical values.
    pub(crate) lower: Arc<Lower>,
}

impl Node {
    /// Process-local identity valid while the owning graph retains this node.
    pub(crate) fn identity(node: &Arc<Self>) -> usize {
        Arc::as_ptr(node) as usize
    }
}
