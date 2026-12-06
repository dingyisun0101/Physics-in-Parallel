//! Explicit constant assignment and per-vector scalar actions share the destination grammar.
use super::{Tensor, TensorState};
use crate::{
    NewObject, Result, ResultWriter,
    domain::Axis,
    object::InferredDefinition,
    preparation::{AxisScalarMultiplication, CapturedObject, ConstantAssignment},
    scalar::ScalarState,
};

impl ResultWriter<&Tensor, NewObject> {
    /// Defines the same constant at every index, preserving the receiver's representation and storage.
    pub fn constant_assignment(self, value: impl crate::scalar::ScalarOperand) -> Result<Tensor> {
        let value = crate::scalar::scalar_operand(value)?;
        Ok(Tensor::from_definition(InferredDefinition::primitive(
            self.source.axes().to_vec().into(),
            vec![
                CapturedObject::new(self.source.definition.clone()),
                CapturedObject::new(value.definition.clone()),
            ],
            ConstantAssignment,
        )?))
    }
}
impl ResultWriter<&TensorState, NewObject> {
    /// Creates a constant-valued independent owner; the scalar must have the same fixed representation.
    pub fn constant_assignment(self, value: &ScalarState) -> Result<TensorState> {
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
fn scaling_axis(
    axes: &[Axis],
    component_axis: impl Into<crate::domain::AxisSelector>,
    scales: &[Axis],
) -> Result<usize> {
    let selected = component_axis.into().resolve(axes)?;
    let expected = axes
        .iter()
        .enumerate()
        .filter(|(axis, _)| *axis != selected)
        .map(|(_, axis)| axis.clone())
        .collect::<Vec<_>>();
    crate::domain::compatible_axes(&expected, scales)?;
    Ok(selected)
}
impl ResultWriter<&Tensor, NewObject> {
    /// Multiplies each vector along the named component axis by its corresponding scalar.
    /// The scaling tensor has exactly the remaining ordered index sets; no broadcast array is created.
    pub fn axis_scalar_multiplication(
        self,
        component_axis: impl Into<crate::domain::AxisSelector>,
        scales: &Tensor,
    ) -> Result<Tensor> {
        let selected = scaling_axis(self.source.axes(), component_axis, scales.axes())?;
        Ok(Tensor::from_definition(InferredDefinition::primitive(
            self.source.axes().to_vec().into(),
            vec![
                CapturedObject::new(self.source.definition.clone()),
                CapturedObject::new(scales.definition.clone()),
            ],
            AxisScalarMultiplication(selected),
        )?))
    }
}
impl ResultWriter<&TensorState, NewObject> {
    /// Executes per-vector scalar multiplication directly from both resident operands.
    pub fn axis_scalar_multiplication(
        self,
        component_axis: impl Into<crate::domain::AxisSelector>,
        scales: &TensorState,
    ) -> Result<TensorState> {
        let selected = scaling_axis(self.source.axes(), component_axis, scales.axes())?;
        self.source.derived_with(
            scales,
            self.source.axes().to_vec(),
            AxisScalarMultiplication(selected),
        )
    }
}
