use crate::{execution::object::Sealed, preparation::CapturedObject};

/// One owned assignment recipe; construction and dropping never mutate numbers.
#[must_use = "include this update in an UpdatePlan"]
#[derive(Clone)]
pub struct Update {
    /// Existing mathematical destination, including its alias mapping.
    pub(crate) destination: CapturedObject,
    /// Deferred values evaluated against the transition's declared read state.
    pub(crate) values: CapturedObject,
}
impl From<crate::scalar::ScalarUpdate> for Update {
    fn from(update: crate::scalar::ScalarUpdate) -> Self {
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
/// An execution error poisons the state; instantiate or restore a new state.
#[must_use = "materialize this plan to create its retained run"]
#[derive(Clone)]
pub struct UpdatePlan {
    /// Shared by aliases of this plan; numerical transitions execute only after materialization.
    materialized: super::Materialization<super::StatefulObjectCollectionState>,
    pub(crate) simultaneous: bool,
    pub(crate) updates: Vec<Update>,
    pub(super) retained: Vec<CapturedObject>,
}
impl UpdatePlan {
    /// Groups updates whose later assignments read earlier writes in the same execution.
    pub fn ordered(updates: impl UpdateSequence) -> Self {
        Self {
            materialized: Default::default(),
            simultaneous: false,
            updates: updates.into_updates(),
            retained: Vec::new(),
        }
    }
    /// Groups updates that read the same starting state; overlapping writes are an error.
    pub fn simultaneous(updates: impl UpdateSequence) -> Self {
        Self {
            materialized: Default::default(),
            simultaneous: true,
            updates: updates.into_updates(),
            retained: Vec::new(),
        }
    }
    /// Appends an owned update, retaining no construction-time mutable borrow.
    pub fn include(mut self, update: impl Into<Update>) -> Self {
        self.materialized = Default::default();
        self.updates.push(update.into());
        self
    }
    /// Retains another initialized owner for observation; it changes only through explicit updates.
    pub fn retain<O: super::MathematicalObject + ?Sized>(mut self, object: &O) -> Self {
        self.materialized = Default::default();
        self.retained.push(object.capture());
        self
    }
    /// Captures written owners and transitive reads, then resolves bindings without filling data.
    pub fn prepare(
        &self,
        context: &super::ExecutionContext,
    ) -> crate::Result<super::PreparedStatefulObjectCollection> {
        self.collection().prepare(context)
    }
    /// Binds the complete per-launch source set before selecting kernels or filling state.
    pub fn prepare_from(
        &self,
        sources: super::Initializers,
        context: &super::ExecutionContext,
    ) -> crate::Result<super::PreparedStatefulObjectCollection> {
        self.collection().prepare_from(sources, context)
    }

    /// Owner capture is shared by ordinary and late-source preparation paths.
    pub(super) fn collection(&self) -> super::StatefulObjectCollection {
        let mut roots = Vec::with_capacity(self.updates.len() * 2);
        for update in &self.updates {
            roots.push(update.destination.owner());
            roots.push(update.destination.clone());
        }
        super::StatefulObjectCollection {
            materialized: Default::default(),
            initial: super::ObjectCollection {
                roots,
                materialized: Default::default(),
            },
            transition: self.clone(),
        }
    }
    /// Initializes independent starting state; call `execute` to apply this plan once.
    pub fn instantiate(
        &self,
        context: &super::ExecutionContext,
    ) -> crate::Result<super::StatefulObjectCollectionState> {
        self.prepare(context)?.instantiate()
    }
}

mod sealed {
    pub trait Sequence {}
}

/// Construction-time grouping of heterogeneous updates, with no numerical dispatch.
/// Tuples accept different update kinds directly; arrays and vectors serve generated lists.
pub trait UpdateSequence: sealed::Sequence {
    /// Converts owned update descriptions, without executing or initializing them.
    #[doc(hidden)]
    fn into_updates(self) -> Vec<Update>;
}
impl sealed::Sequence for () {}
impl UpdateSequence for () {
    fn into_updates(self) -> Vec<Update> {
        Vec::new()
    }
}
impl<T: Into<Update>> sealed::Sequence for Vec<T> {}
impl<T: Into<Update>> UpdateSequence for Vec<T> {
    fn into_updates(self) -> Vec<Update> {
        self.into_iter().map(Into::into).collect()
    }
}
impl<T: Into<Update>, const N: usize> sealed::Sequence for [T; N] {}
impl<T: Into<Update>, const N: usize> UpdateSequence for [T; N] {
    fn into_updates(self) -> Vec<Update> {
        self.into_iter().map(Into::into).collect()
    }
}
macro_rules! tuple_sequence {
    ($($element:ident: $position:tt),+) => {
        impl<$($element: Into<Update>),+> sealed::Sequence for ($($element,)+) {}
        impl<$($element: Into<Update>),+> UpdateSequence for ($($element,)+) {
            fn into_updates(self) -> Vec<Update> { vec![$(self.$position.into()),+] }
        }
    };
}
tuple_sequence!(A:0);
tuple_sequence!(A:0,B:1);
tuple_sequence!(A:0,B:1,C:2);
tuple_sequence!(A:0,B:1,C:2,D:3);
tuple_sequence!(A:0,B:1,C:2,D:3,E:4);
tuple_sequence!(A:0,B:1,C:2,D:3,E:4,F:5);
tuple_sequence!(A:0,B:1,C:2,D:3,E:4,F:5,G:6);
tuple_sequence!(A:0,B:1,C:2,D:3,E:4,F:5,G:6,H:7);
tuple_sequence!(A:0,B:1,C:2,D:3,E:4,F:5,G:6,H:7,I:8);
tuple_sequence!(A:0,B:1,C:2,D:3,E:4,F:5,G:6,H:7,I:8,J:9);
tuple_sequence!(A:0,B:1,C:2,D:3,E:4,F:5,G:6,H:7,I:8,J:9,K:10);
tuple_sequence!(A:0,B:1,C:2,D:3,E:4,F:5,G:6,H:7,I:8,J:9,K:10,L:11);
tuple_sequence!(A:0,B:1,C:2,D:3,E:4,F:5,G:6,H:7,I:8,J:9,K:10,L:11,M:12);
tuple_sequence!(A:0,B:1,C:2,D:3,E:4,F:5,G:6,H:7,I:8,J:9,K:10,L:11,M:12,N:13);
tuple_sequence!(A:0,B:1,C:2,D:3,E:4,F:5,G:6,H:7,I:8,J:9,K:10,L:11,M:12,N:13,O:14);
tuple_sequence!(A:0,B:1,C:2,D:3,E:4,F:5,G:6,H:7,I:8,J:9,K:10,L:11,M:12,N:13,O:14,P:15);

impl UpdatePlan {
    /// Initializes this collection/program in place and binds all selected aliases to its owner.
    pub fn materialize(&mut self, context: &super::ExecutionContext) -> crate::Result<()> {
        let roots = {
            let collection = self.collection();
            let mut roots = collection.initial.roots;
            roots.extend(self.retained.iter().cloned());
            roots
        };
        super::materialize_collection(&self.materialized, &roots, || self.instantiate(context))
    }
}

impl UpdatePlan {
    /// Observes one included mathematical object from this materialized collection.
    pub fn observe<O: super::MathematicalObject + ?Sized>(
        &self,
        object: &O,
    ) -> crate::Result<O::Observation> {
        self.materialized.with(|state| state.observe(object))
    }
    /// Reports a selected object's fixed representation without transferring its values.
    pub fn representation_of<O: super::MathematicalObject + ?Sized>(
        &self,
        object: &O,
    ) -> crate::Result<&'static str> {
        self.materialized
            .with(|state| state.representation_of(object))
    }
}

impl UpdatePlan {
    /// Applies one retained transition to this existing numerical run.
    pub fn execute(&mut self) -> crate::Result<()> {
        self.materialized
            .with_mut(super::StatefulObjectCollectionState::execute)
    }
    /// Counts completed transitions of this run; accessing an unmaterialized plan errors.
    pub fn completed_steps(&self) -> crate::Result<u64> {
        self.materialized.with(|state| Ok(state.completed_steps()))
    }
    /// Captures an independent checkpoint without changing live numerical values.
    pub fn checkpoint(
        &self,
        program_revision: impl Into<String>,
    ) -> crate::Result<super::StateCheckpoint> {
        self.materialized
            .with(|state| state.checkpoint(program_revision))
    }
}
