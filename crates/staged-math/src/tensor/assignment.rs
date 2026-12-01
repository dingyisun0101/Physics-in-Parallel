//! Explicit constant assignment and per-vector scalar actions share the destination grammar.
use super::{Tensor, TensorState};
use crate::{
    Error, ErrorKind, NewObject, Result, ResultWriter,
    domain::{Axis, Domain, NumericDomain},
    object::ObjectDefinition,
    preparation::{AxisScalarMultiplication, CapturedObject, ConstantAssignment},
    scalar::{Scalar, ScalarState},
};

impl<D: Domain> ResultWriter<&Tensor<D>, NewObject> {
    /// Defines the same constant at every index, preserving the receiver's representation and storage.
    pub fn constant_assignment(self, value: &Scalar<D>) -> Result<Tensor<D>> {
        Ok(Tensor::from_definition(ObjectDefinition::primitive(
            self.source.axes().to_vec().into(),
            vec![
                CapturedObject::new(self.source.definition.clone()),
                CapturedObject::new(value.definition.clone()),
            ],
            ConstantAssignment,
        )?))
    }
}
impl<D: Domain> ResultWriter<&TensorState<D>, NewObject> {
    /// Creates a constant-valued independent owner; the scalar must have the same fixed representation.
    pub fn constant_assignment(self, value: &ScalarState<D>) -> Result<TensorState<D>> {
        let source = self.source.instance()?;
        let value = value.instance()?;
        Ok(TensorState::from_instance(
            crate::preparation::ready_binary(
                &source,
                &self.source.metadata,
                value,
                &value.metadata(),
                self.source.metadata.clone(),
                ConstantAssignment,
            )?,
        ))
    }
}
/// Scale indices correspond to all remaining arguments in their existing order.
fn scaling_axis(axes: &[Axis], component_axis: &str, scales: &[Axis]) -> Result<usize> {
    let selected = axes
        .iter()
        .position(|axis| axis.name() == component_axis)
        .ok_or_else(|| {
            Error::new(
                ErrorKind::Indices,
                format!("unknown component axis {component_axis:?}"),
            )
        })?;
    let expected = axes
        .iter()
        .enumerate()
        .filter(|(axis, _)| *axis != selected)
        .map(|(_, axis)| axis.clone())
        .collect::<Vec<_>>();
    crate::domain::compatible_axes(&expected, scales)?;
    Ok(selected)
}
impl<D: NumericDomain> ResultWriter<&Tensor<D>, NewObject> {
    /// Multiplies each vector along the named component axis by its corresponding scalar.
    /// The scaling tensor has exactly the remaining ordered index sets; no broadcast array is created.
    pub fn axis_scalar_multiplication(
        self,
        component_axis: &str,
        scales: &Tensor<D>,
    ) -> Result<Tensor<D>> {
        let selected = scaling_axis(self.source.axes(), component_axis, scales.axes())?;
        Ok(Tensor::from_definition(ObjectDefinition::primitive(
            self.source.axes().to_vec().into(),
            vec![
                CapturedObject::new(self.source.definition.clone()),
                CapturedObject::new(scales.definition.clone()),
            ],
            AxisScalarMultiplication(selected),
        )?))
    }
}
impl<D: NumericDomain> ResultWriter<&TensorState<D>, NewObject> {
    /// Executes per-vector scalar multiplication directly from both resident operands.
    pub fn axis_scalar_multiplication(
        self,
        component_axis: &str,
        scales: &TensorState<D>,
    ) -> Result<TensorState<D>> {
        let selected = scaling_axis(self.source.axes(), component_axis, scales.axes())?;
        self.source.derived_with(
            scales,
            self.source.axes().to_vec(),
            AxisScalarMultiplication(selected),
        )
    }
}
