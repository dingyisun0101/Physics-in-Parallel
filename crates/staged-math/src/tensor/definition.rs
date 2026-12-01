use super::{
    Axis, Selection,
    axis::{compatible_axes, validate_axes},
    selection::ResolvedSelection,
};
use crate::{
    NewObject, Result, ResultWriter, ThisObject,
    domain::{Domain, NumericDomain},
    initialization::Initializer,
};
use std::{marker::PhantomData, sync::Arc};

/// Immutable numerical definition; cloning shares identity, not ready mutable state.
#[derive(Clone, Debug)]
pub struct Tensor<D: Domain> {
    /// Mathematical IR is lowered to compute after its constraints are resolved.
    pub(in crate::tensor) node: Arc<TensorNode<D>>,
    /// A hard first-binding constraint; never a cast of supplied numerical input.
    pub(in crate::tensor) representation: Option<&'static str>,
    /// Required throughout the object's lifetime, not inferred from its first fill.
    pub(in crate::tensor) integer_bounds: Option<crate::scalar::IntegerBounds>,
}

/// One mathematical definition node, with no filled numerical values.
#[derive(Debug)]
pub(in crate::tensor) struct TensorNode<D: Domain> {
    /// Logical indices in declared mathematical order.
    pub(in crate::tensor) axes: Arc<[Axis]>,
    /// The mathematical operation or source, not an execution scheduler.
    pub(in crate::tensor) expression: TensorExpression<D>,
}

/// Numerical meaning to lower after first-binding requirements are solved.
#[derive(Debug)]
pub(in crate::tensor) enum TensorExpression<D: Domain> {
    /// Initial values described by a mathematical recipe.
    Initialize(Initializer<D>),
    /// Entrywise addition with validated logical index compatibility.
    Addition(Tensor<D>, Tensor<D>),
    /// Aliased access to selected source elements; no new element storage.
    View(Tensor<D>, ResolvedSelection),
}

/// Exclusive construction access to a view definition, without a ready data borrow.
pub struct TensorViewMut<'a, D: Domain> {
    /// Owned source/mapping identity can move into an update recipe.
    definition: Tensor<D>,
    /// Prevents conflicting ordinary construction borrows while this view is live.
    exclusive: PhantomData<&'a mut Tensor<D>>,
}

/// Owned deferred update; constructing or dropping it never performs mutation.
#[must_use = "attach this update to a computation's transition before initialization"]
#[derive(Debug)]
pub struct TensorUpdate<D: Domain> {
    /// Destination identity, including any view mapping.
    pub(in crate::tensor) destination: Tensor<D>,
    /// New values read according to the enclosing ordered/simultaneous plan.
    pub(in crate::tensor) values: Tensor<D>,
}

impl<D: Domain> Tensor<D> {
    /// Describes initial values and validates indices without filling a buffer.
    pub fn from_initializer(
        axes: impl IntoIterator<Item = Axis>,
        initializer: Initializer<D>,
    ) -> Result<Self> {
        let axes: Arc<[Axis]> = axes.into_iter().collect();
        let length = validate_axes(&axes)?;
        initializer.validate_length(length)?;
        Ok(Self {
            node: Arc::new(TensorNode {
                axes,
                expression: TensorExpression::Initialize(initializer),
            }),
            representation: None,
            integer_bounds: None,
        })
    }
    /// Borrows logical axes without binding a representation or traversing data.
    pub fn axes(&self) -> &[Axis] {
        &self.node.axes
    }
    /// Creates an owned view definition retaining the source identity and labels.
    pub fn view(&self, selection: Selection) -> Result<Self> {
        let selection = selection.resolve(self.axes())?;
        Ok(Self {
            node: Arc::new(TensorNode {
                axes: Arc::clone(&selection.axes),
                expression: TensorExpression::View(self.clone(), selection),
            }),
            representation: None,
            integer_bounds: self.integer_bounds,
        })
    }
    /// Declares exclusive view construction access; returned updates own identities.
    pub fn view_mut(&mut self, selection: Selection) -> Result<TensorViewMut<'_, D>> {
        Ok(TensorViewMut {
            definition: self.view(selection)?,
            exclusive: PhantomData,
        })
    }
    /// Adds a hard first-binding requirement without converting supplied values.
    pub fn with_representation<R: crate::scalar::Representation<Domain = D>>(
        mut self,
    ) -> Result<Self> {
        let name = std::any::type_name::<R>();
        if self.representation.is_some_and(|existing| existing != name) {
            return Err(crate::Error::new(
                crate::ErrorKind::Representation,
                "conflicting first-binding constraints on the same definition",
            ));
        }
        self.representation = Some(name);
        Ok(self)
    }
}

impl Tensor<crate::domain::Integer> {
    /// Declares inclusive lifetime requirements used for minimal integer binding.
    /// Ready writes must preserve these bounds; this is not an unchecked promise.
    pub fn with_integer_bounds(mut self, bounds: crate::scalar::IntegerBounds) -> Result<Self> {
        if self
            .integer_bounds
            .is_some_and(|previous| previous != bounds)
        {
            return Err(crate::Error::new(
                crate::ErrorKind::Domain,
                "conflicting lifetime bounds on the same object",
            ));
        }
        self.integer_bounds = Some(bounds);
        Ok(self)
    }
}

impl<D: Domain> TensorUpdate<D> {
    /// Borrows the destination's logical index signature for diagnostics.
    pub fn destination_axes(&self) -> &[Axis] {
        self.destination.axes()
    }
    /// Borrows the new values' signature without executing the update.
    pub fn value_axes(&self) -> &[Axis] {
        self.values.axes()
    }
}

impl<D: NumericDomain> ResultWriter<&Tensor<D>, NewObject> {
    /// Describes entrywise addition with exact logical index compatibility.
    pub fn tensor_addition(self, right: &Tensor<D>) -> Result<Tensor<D>> {
        compatible_axes(self.source.axes(), right.axes())?;
        Ok(Tensor {
            node: Arc::new(TensorNode {
                axes: Arc::clone(&self.source.node.axes),
                expression: TensorExpression::Addition(self.source.clone(), right.clone()),
            }),
            representation: None,
            integer_bounds: None,
        })
    }
}
impl<D: NumericDomain> ResultWriter<&mut Tensor<D>, ThisObject> {
    /// Describes an owned future update; no borrowed callback is retained.
    pub fn tensor_addition(self, right: &Tensor<D>) -> Result<TensorUpdate<D>> {
        let values = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .tensor_addition(right)?;
        Ok(TensorUpdate {
            destination: self.source.clone(),
            values,
        })
    }
}
impl<D: NumericDomain> ResultWriter<&Tensor<D>, &mut Tensor<D>> {
    /// Describes writing into an existing compatible destination without resizing.
    pub fn tensor_addition(self, right: &Tensor<D>) -> Result<TensorUpdate<D>> {
        compatible_axes(self.source.axes(), self.destination.axes())?;
        let values = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .tensor_addition(right)?;
        Ok(TensorUpdate {
            destination: self.destination.clone(),
            values,
        })
    }
}
impl<D: NumericDomain> ResultWriter<&mut TensorViewMut<'_, D>, ThisObject> {
    /// Produces an owned graph update without extending a borrowed view to static.
    pub fn tensor_addition(self, right: &Tensor<D>) -> Result<TensorUpdate<D>> {
        ResultWriter {
            source: &mut self.source.definition,
            destination: ThisObject,
        }
        .tensor_addition(right)
    }
}
