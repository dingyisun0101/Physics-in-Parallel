use crate::{domain::Domain, execution::object::Sealed, preparation::CapturedObject};

/// One owned assignment recipe; construction and dropping never mutate numbers.
#[must_use = "include the update in an UpdatePlan and attach it to a collection"]
#[derive(Clone)]
pub struct Update {
    /// Existing mathematical destination, including its alias mapping.
    pub(crate) destination: CapturedObject,
    /// Deferred values evaluated against the transition's declared read state.
    pub(crate) values: CapturedObject,
}
impl<D: Domain> From<crate::scalar::ScalarUpdate<D>> for Update {
    fn from(update: crate::scalar::ScalarUpdate<D>) -> Self {
        Self {
            destination: update.destination().capture(),
            values: update.values().capture(),
        }
    }
}

/// A flat transition with explicit ordered or simultaneous assignment semantics.
///
/// Ordered assignments read earlier writes in this plan. Simultaneous assignments
/// read the starting state and require pairwise disjoint destination regions.
/// An execution error poisons the state; initialize or restore a new state.
#[must_use = "attach this plan with ObjectCollection::with_transition"]
#[derive(Clone)]
pub struct UpdatePlan {
    pub(crate) simultaneous: bool,
    pub(crate) updates: Vec<Update>,
}
impl UpdatePlan {
    /// Starts a sequence whose later assignments read earlier committed values.
    pub fn ordered() -> Self {
        Self {
            simultaneous: false,
            updates: Vec::new(),
        }
    }
    /// Starts assignments that all read the same initial state; overlap is an error.
    pub fn simultaneous() -> Self {
        Self {
            simultaneous: true,
            updates: Vec::new(),
        }
    }
    /// Appends an owned update, retaining no construction-time mutable borrow.
    pub fn include(mut self, update: impl Into<Update>) -> Self {
        self.updates.push(update.into());
        self
    }
}
