use crate::{
    NewObject, Result, ResultWriter, ThisObject,
    domain::{Axis, Domain, Integer, NumericDomain, Selection, compatible_axes},
    initialization::Initializer,
    object::ObjectDefinition,
    scalar::{IntegerBounds, Representation, Scalar},
};
use std::marker::PhantomData;

/// Immutable tensor definition; cloning shares identity, not ready mutable state.
#[derive(Clone, Debug)]
pub struct Tensor<D: Domain> {
    /// Common numerical graph is independent of the public container wrapper.
    pub(crate) definition: ObjectDefinition<D>,
}

/// Exclusive construction access; updates retain owned identities, not this borrow.
pub struct TensorViewMut<'a, D: Domain> {
    /// Prevalidated source and region mapping.
    definition: Tensor<D>,
    /// Prevents conflicting construction borrows while the capability is live.
    exclusive: PhantomData<&'a mut Tensor<D>>,
}

/// Owned deferred update; constructing or dropping it never performs mutation.
#[must_use = "attach this update to a computation's transition before initialization"]
#[derive(Debug)]
pub struct TensorUpdate<D: Domain> {
    /// Destination identity, including any view mapping.
    pub(in crate::tensor) destination: Tensor<D>,
    /// New values follow the enclosing ordered/simultaneous plan.
    pub(in crate::tensor) values: Tensor<D>,
}

impl<D: Domain> Tensor<D> {
    /// Validates mathematical indices and describes filling without creating data.
    pub fn from_initializer(
        axes: impl IntoIterator<Item = Axis>,
        initializer: Initializer<D>,
    ) -> Result<Self> {
        Ok(Self {
            definition: initializer.into_definition(axes.into_iter().collect())?,
        })
    }
    /// Borrows logical axes without binding representation or traversing values.
    pub fn axes(&self) -> &[Axis] {
        self.definition.axes()
    }
    /// Describes a view retaining source identity and original logical labels.
    pub fn view(&self, selection: Selection) -> Result<Self> {
        Ok(Self {
            definition: self.definition.view(selection)?,
        })
    }
    /// Borrows exclusive view construction access; returned updates own identities.
    pub fn view_mut(&mut self, selection: Selection) -> Result<TensorViewMut<'_, D>> {
        Ok(TensorViewMut {
            definition: self.view(selection)?,
            exclusive: PhantomData,
        })
    }
    /// Adds a hard first-binding requirement; existing input is never cast.
    pub fn with_representation<R: Representation<Domain = D>>(self) -> Result<Self> {
        Ok(Self {
            definition: self.definition.with_representation::<R>()?,
        })
    }
}
impl Tensor<Integer> {
    /// Declares lifetime requirements used for minimal checked integer binding.
    pub fn with_integer_bounds(self, bounds: IntegerBounds) -> Result<Self> {
        Ok(Self {
            definition: self.definition.with_integer_bounds(bounds)?,
        })
    }
}
impl<D: Domain> TensorUpdate<D> {
    /// Borrows the destination's mathematical index signature.
    pub fn destination_axes(&self) -> &[Axis] {
        self.destination.axes()
    }
    /// Borrows the new values' signature without performing the update.
    pub fn value_axes(&self) -> &[Axis] {
        self.values.axes()
    }
}
impl<D: NumericDomain> ResultWriter<&Tensor<D>, NewObject> {
    /// Describes entrywise addition with exact logical index compatibility.
    pub fn tensor_addition(self, right: &Tensor<D>) -> Result<Tensor<D>> {
        Ok(Tensor {
            definition: self.source.definition.addition(&right.definition)?,
        })
    }
    /// Sums all logical entries into a scalar with unchanged accumulation precision.
    pub fn summation(self) -> Result<Scalar<D>> {
        Ok(Scalar::from_definition(self.source.definition.sum()))
    }
}
impl<D: NumericDomain> ResultWriter<&mut Tensor<D>, ThisObject> {
    /// Describes a future update; no borrowed callback is retained.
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
    /// Describes writing into a compatible destination without resizing it.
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
    /// Owns graph identities without extending a construction borrow to static.
    pub fn tensor_addition(self, right: &Tensor<D>) -> Result<TensorUpdate<D>> {
        ResultWriter {
            source: &mut self.source.definition,
            destination: ThisObject,
        }
        .tensor_addition(right)
    }
}
