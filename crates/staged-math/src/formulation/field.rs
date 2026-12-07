//! A field retains topology and the tensor's single numerical identity.
mod codomain;
mod definition;
mod operations;
use crate::{
    NewObject, Result, ResultWriter,
    execution::{ExecutionContext, MathematicalObject},
    initialization::InitializerRecipe,
    scalar::{IntegerBounds, Representation},
    structure::CartesianLattice,
    tensor::{PreparedTensor, Tensor, TensorObservation, TensorState, TensorUpdate},
};
use definition::compatible_value_axes;
pub use definition::{Field, FieldState, PreparedField};

mod operand;
pub use operand::FieldOperand;
pub(super) use operand::field_operand;
