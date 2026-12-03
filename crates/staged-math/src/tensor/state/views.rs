//! Selected operations keep their owner borrow and never publish a mutable alias.
use super::{ReadyTensorView, ReadyTensorViewMut, TensorState};
use crate::Result;
impl TensorState {
    /// Confines a shared view handle to a callback so an alias owner cannot escape.
    fn with_selected<O>(
        &self,
        selection: &crate::domain::ResolvedSelection,
        operation: impl FnOnce(&Self) -> Result<O>,
    ) -> Result<O> {
        let selected = self.selected_capability(selection)?;
        operation(&selected)
    }
    /// Builds a private capability used only by the following borrow-confined callbacks.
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
impl ReadyTensorView<'_> {
    /// Copies this logical region into an independent owner in the same environment.
    pub fn try_clone(&self) -> Result<TensorState> {
        self.owner
            .with_selected(&self.selection, TensorState::try_clone)
    }
    /// Explicitly copies this region into a newly selected representation and domain.
    pub fn try_clone_as<T: crate::scalar::Representation>(&self) -> Result<TensorState> {
        self.owner
            .with_selected(&self.selection, |selected| selected.try_clone_as::<T>())
    }
}
impl ReadyTensorViewMut<'_> {
    /// Exclusive view capability protects this private mutable alias until the callback ends.
    fn with_selected_mut<O>(
        &mut self,
        operation: impl FnOnce(&mut TensorState) -> Result<O>,
    ) -> Result<O> {
        let mut selected = self.owner.selected_capability(&self.selection)?;
        operation(&mut selected)
    }
    /// Copies selected values independently while retaining this exclusive region capability.
    pub fn try_clone(&self) -> Result<TensorState> {
        self.owner
            .with_selected(&self.selection, TensorState::try_clone)
    }
}
/// Forwards selected arithmetic through private read capabilities and checked commits.
macro_rules! view_method {
    ([$($generic:tt)*] $domain:ty; $method:ident($($argument:ident:$argument_type:ty),*)) => {
        impl<$($generic)*> crate::ResultWriter<&ReadyTensorView<'_>,crate::NewObject> {
            /// Computes an independent result from this selected logical region.
            pub fn $method(self,$($argument:$argument_type),*) -> Result<TensorState> {
                self.source.owner.with_selected(&self.source.selection,|selected| crate::ResultWriter { source: selected, destination: crate::NewObject }.$method($($argument),*))
            }
        }
        impl<$($generic)*> crate::ResultWriter<&mut ReadyTensorViewMut<'_>,crate::ThisObject> {
            /// Writes only this region after validating the entire result; other entries remain unchanged.
            pub fn $method(self,$($argument:$argument_type),*) -> Result<()> {
                self.source.with_selected_mut(|selected| crate::ResultWriter { source: selected, destination: crate::ThisObject }.$method($($argument),*))
            }
        }
        impl<$($generic)*> crate::ResultWriter<&ReadyTensorView<'_>,&mut TensorState> {
            /// Writes selected-source arithmetic into compatible supplied storage without rebinding it.
            pub fn $method(self,$($argument:$argument_type),*) -> Result<()> {
                self.source.owner.with_selected(&self.source.selection,|selected| crate::ResultWriter { source: selected, destination: self.destination }.$method($($argument),*))
            }
        }
    };
}
view_method!([] crate::domain::Inferred; tensor_addition(right:&TensorState));
view_method!([] crate::domain::Inferred; tensor_subtraction(right:&TensorState));
view_method!([] crate::domain::Inferred; hadamard_product(right:&TensorState));
view_method!([] crate::domain::Inferred; entrywise_division(right:&TensorState));
view_method!([] crate::domain::Inferred; scalar_addition(right:&crate::scalar::ScalarState));
view_method!([] crate::domain::Inferred; scalar_multiplication(right:&crate::scalar::ScalarState));
view_method!([] crate::domain::Inferred; scalar_division(right:&crate::scalar::ScalarState));
view_method!([] crate::domain::Inferred; negation());
view_method!([] crate::domain::Inferred; conjugation());
view_method!([] crate::domain::Inferred; absolute_value());
view_method!([] crate::domain::Inferred; square_root());
view_method!([] crate::domain::Inferred; euclidean_normalization());
view_method!([] crate::domain::Integer; floor_division(right:&TensorState));
view_method!([] crate::domain::Integer; euclidean_division(right:&TensorState));
view_method!([] crate::domain::Integer; euclidean_remainder(right:&TensorState));
view_method!([] crate::domain::Boolean; logical_conjunction(right:&TensorState));
view_method!([] crate::domain::Boolean; logical_disjunction(right:&TensorState));
view_method!([] crate::domain::Boolean; logical_negation());
view_method!([] crate::domain::Real; floor());
view_method!([] crate::domain::Real; ceiling());
view_method!([] crate::domain::Real; truncation());
view_method!([] crate::domain::Real; nearest_integer());

view_method!([] crate::domain::Inferred;constant_assignment(value:&crate::scalar::ScalarState));
view_method!([] crate::domain::Inferred;axis_scalar_multiplication(component_axis:impl Into<crate::domain::AxisSelector>,scales:&TensorState));
view_method!([] crate::domain::Inferred;squared_magnitude());
