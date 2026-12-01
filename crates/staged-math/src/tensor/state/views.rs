//! Selected operations keep their owner borrow and never publish a mutable alias.
use super::{ReadyTensorView, ReadyTensorViewMut, TensorState};
use crate::{Result, domain::Domain};
impl<D: Domain> TensorState<D> {
    /// Builds a temporary private capability, always confined by the public view's borrow.
    fn selected_capability(&self, selection: &crate::domain::ResolvedSelection) -> Result<Self> {
        let instance = self.instance()?;
        let mut metadata = self.metadata.clone();
        metadata.axes = selection.axes.clone();
        let output = metadata.clone();
        Ok(Self::from_instance(
            instance
                .derive(metadata, |_, value| {
                    Ok(crate::preparation::value::ResidentValue {
                        metadata: output,
                        storage: value.storage.selected(&value.metadata.axes, selection),
                    })
                })
                .map_err(crate::preparation::execution_error)?,
        ))
    }
}
impl<D: Domain> ReadyTensorView<'_, D> {
    /// Copies this logical region into an independent owner in the same environment.
    pub fn try_clone(&self) -> Result<TensorState<D>> {
        self.owner.selected_capability(&self.selection)?.try_clone()
    }
    /// Explicitly copies this region into a newly selected representation and domain.
    pub fn try_clone_as<T: crate::scalar::Representation>(&self) -> Result<TensorState<T::Domain>> {
        self.owner
            .selected_capability(&self.selection)?
            .try_clone_as::<T>()
    }
}
impl<D: Domain> ReadyTensorViewMut<'_, D> {
    /// Copies selected values independently while retaining this exclusive region capability.
    pub fn try_clone(&self) -> Result<TensorState<D>> {
        self.owner.selected_capability(&self.selection)?.try_clone()
    }
}
/// Forwards selected arithmetic through private read capabilities and checked commits.
macro_rules! view_method {
    ([$($generic:tt)*] $domain:ty; $method:ident($($argument:ident:$argument_type:ty),*)) => {
        impl<$($generic)*> crate::ResultWriter<&ReadyTensorView<'_,$domain>,crate::NewObject> {
            /// Computes an independent result from this selected logical region.
            pub fn $method(self,$($argument:$argument_type),*) -> Result<TensorState<$domain>> {
                let selected = self.source.owner.selected_capability(&self.source.selection)?;
                crate::ResultWriter { source: &selected, destination: crate::NewObject }.$method($($argument),*)
            }
        }
        impl<$($generic)*> crate::ResultWriter<&mut ReadyTensorViewMut<'_,$domain>,crate::ThisObject> {
            /// Writes only this region after validating the entire result; other entries remain unchanged.
            pub fn $method(self,$($argument:$argument_type),*) -> Result<()> {
                let mut selected = self.source.owner.selected_capability(&self.source.selection)?;
                crate::ResultWriter { source: &mut selected, destination: crate::ThisObject }.$method($($argument),*)
            }
        }
        impl<$($generic)*> crate::ResultWriter<&ReadyTensorView<'_,$domain>,&mut TensorState<$domain>> {
            /// Writes selected-source arithmetic into compatible supplied storage without rebinding it.
            pub fn $method(self,$($argument:$argument_type),*) -> Result<()> {
                let selected = self.source.owner.selected_capability(&self.source.selection)?;
                crate::ResultWriter { source: &selected, destination: self.destination }.$method($($argument),*)
            }
        }
    };
}
view_method!([D:crate::domain::NumericDomain] D; tensor_addition(right:&TensorState<D>));
view_method!([D:crate::domain::NumericDomain] D; tensor_subtraction(right:&TensorState<D>));
view_method!([D:crate::domain::NumericDomain] D; tensor_multiplication(right:&TensorState<D>));
view_method!([D:crate::domain::FieldDomain] D; tensor_division(right:&TensorState<D>));
view_method!([D:crate::domain::NumericDomain] D; scalar_addition(right:&crate::scalar::ScalarState<D>));
view_method!([D:crate::domain::NumericDomain] D; scalar_multiplication(right:&crate::scalar::ScalarState<D>));
view_method!([D:crate::domain::FieldDomain] D; scalar_division(right:&crate::scalar::ScalarState<D>));
view_method!([D:crate::domain::NumericDomain] D; negation());
view_method!([D:crate::domain::NumericDomain] D; conjugation());
view_method!([D:crate::domain::OrderedNumericDomain] D; absolute_value());
view_method!([D:crate::domain::FieldDomain] D; square_root());
view_method!([D:crate::domain::FieldDomain] D; euclidean_normalization());
view_method!([] crate::domain::Integer; floor_division(right:&TensorState<crate::domain::Integer>));
view_method!([] crate::domain::Integer; euclidean_division(right:&TensorState<crate::domain::Integer>));
view_method!([] crate::domain::Integer; euclidean_remainder(right:&TensorState<crate::domain::Integer>));
view_method!([] crate::domain::Boolean; logical_conjunction(right:&TensorState<crate::domain::Boolean>));
view_method!([] crate::domain::Boolean; logical_disjunction(right:&TensorState<crate::domain::Boolean>));
view_method!([] crate::domain::Boolean; logical_negation());
view_method!([] crate::domain::Real; floor());
view_method!([] crate::domain::Real; ceiling());
view_method!([] crate::domain::Real; truncation());
view_method!([] crate::domain::Real; nearest_integer());
