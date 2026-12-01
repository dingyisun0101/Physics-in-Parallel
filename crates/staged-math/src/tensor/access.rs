use super::{Tensor, TensorObservation, TensorState};
use crate::{
    Error, ErrorKind, Result,
    domain::{Axis, Domain, Index, Selection},
    scalar::{Representation, Scalar, ScalarObservation},
};

/// Resolves named mathematical coordinates once, using the same rules as views.
fn element_selection(
    axes: &[Axis],
    indices: impl IntoIterator<Item = (impl AsRef<str>, Index)>,
) -> Result<(Selection, usize)> {
    let mut selection = Selection::new();
    for (axis, index) in indices {
        selection = selection.fix_index(axis.as_ref(), index)?;
    }
    let resolved = selection.resolve(axes)?;
    if !resolved.axes.is_empty() {
        return Err(Error::new(
            ErrorKind::Indices,
            "element access requires exactly one mathematical index for every axis",
        ));
    }
    let ordinal = axes
        .iter()
        .zip(&resolved.positions)
        .fold(0, |ordinal, (axis, position)| {
            ordinal * axis.len() + position.first
        });
    Ok((selection, ordinal))
}
impl TensorObservation {
    /// Reads one observed entry by named mathematical coordinates, without a cast or data copy.
    pub fn native_value_at<R: Representation>(
        &self,
        indices: impl IntoIterator<Item = (impl AsRef<str>, Index)>,
    ) -> Result<R> {
        let (_, ordinal) = element_selection(self.axes(), indices)?;
        self.values.native_value_at::<R>(ordinal)
    }
}
impl<D: Domain> Tensor<D> {
    /// Defines a scalar alias at one complete mathematical coordinate; no values are filled.
    pub fn element_view(
        &self,
        indices: impl IntoIterator<Item = (impl AsRef<str>, Index)>,
    ) -> Result<Scalar<D>> {
        let (selection, _) = element_selection(self.axes(), indices)?;
        Ok(Scalar::from_definition(self.view(selection)?.definition))
    }
}
impl<D: Domain> TensorState<D> {
    /// Observes only one selected entry coherently; backend packing/readback remains internal.
    pub fn observe_element(
        &self,
        indices: impl IntoIterator<Item = (impl AsRef<str>, Index)>,
    ) -> Result<ScalarObservation> {
        let (selection, _) = element_selection(self.axes(), indices)?;
        let selected = self.view(selection)?.observe()?;
        Ok(
            <Scalar<D> as crate::execution::object::Sealed>::from_observation(
                crate::preparation::value::NativeObservation {
                    metadata: selected.metadata,
                    values: selected.values,
                },
            ),
        )
    }
    /// Writes one native entry after checking its fixed representation and lifetime bounds.
    pub fn write_native_element<R: Representation<Domain = D>>(
        &mut self,
        indices: impl IntoIterator<Item = (impl AsRef<str>, Index)>,
        value: R,
    ) -> Result<()> {
        let (selection, _) = element_selection(self.axes(), indices)?;
        self.view_mut(selection)?.write_native_values(&[value])
    }
}

impl<D: Domain> super::Matrix<D> {
    /// Defines a scalar alias at the given mathematical row and column labels.
    pub fn element_view(
        &self,
        row: impl Into<Index>,
        column: impl Into<Index>,
    ) -> Result<Scalar<D>> {
        self.tensor.element_view([
            (self.row_axis().name(), row.into()),
            (self.column_axis().name(), column.into()),
        ])
    }
}
impl super::MatrixObservation {
    /// Reads an observed native value at the given row and column labels without casting.
    pub fn native_value_at<R: Representation>(
        &self,
        row: impl Into<Index>,
        column: impl Into<Index>,
    ) -> Result<R> {
        self.tensor.native_value_at([
            (self.row_axis().name(), row.into()),
            (self.column_axis().name(), column.into()),
        ])
    }
}
impl<D: Domain> super::MatrixState<D> {
    /// Observes one coherent matrix entry by mathematical row/column labels.
    pub fn observe_element(
        &self,
        row: impl Into<Index>,
        column: impl Into<Index>,
    ) -> Result<ScalarObservation> {
        self.tensor.observe_element([
            (self.row_axis().name(), row.into()),
            (self.column_axis().name(), column.into()),
        ])
    }
    /// Writes one entry with the matrix's unchanged representation and index signature.
    pub fn write_native_element<R: Representation<Domain = D>>(
        &mut self,
        row: impl Into<Index>,
        column: impl Into<Index>,
        value: R,
    ) -> Result<()> {
        let indices = [
            (self.row_axis().name().to_owned(), row.into()),
            (self.column_axis().name().to_owned(), column.into()),
        ];
        self.tensor.write_native_element(indices, value)
    }
}

impl<D: Domain> super::Vector<D> {
    /// Defines a scalar alias at one mathematical component label.
    pub fn element_view(&self, component: impl Into<Index>) -> Result<Scalar<D>> {
        self.tensor
            .element_view([(self.component_axis().name(), component.into())])
    }
}
impl super::VectorObservation {
    /// Reads an observed native component without casting.
    pub fn native_value_at<R: Representation>(&self, component: impl Into<Index>) -> Result<R> {
        self.tensor
            .native_value_at([(self.component_axis().name(), component.into())])
    }
}
impl<D: Domain> super::VectorState<D> {
    /// Observes only the requested component, retaining its exact bound precision.
    pub fn observe_element(&self, component: impl Into<Index>) -> Result<ScalarObservation> {
        self.tensor
            .observe_element([(self.component_axis().name(), component.into())])
    }
    /// Writes one native component after checking the owner's fixed binding.
    pub fn write_native_element<R: Representation<Domain = D>>(
        &mut self,
        component: impl Into<Index>,
        value: R,
    ) -> Result<()> {
        let axis = self.component_axis().name().to_owned();
        self.tensor
            .write_native_element([(axis, component.into())], value)
    }
}
