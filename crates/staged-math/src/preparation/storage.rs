//! Alias-aware storage selection remains separate from dtype/component-width equations.
use super::{
    collector::require_storage,
    graph::representative,
    instruction::{Instruction, InstructionKind},
};
use crate::{Result, object::Storage};

/// Only allocation aliases equate physical formats. Numerical operands and results may differ.
pub(super) fn resolve(instructions: &mut [Instruction]) -> Result<()> {
    let mut parents = (0..instructions.len()).collect::<Vec<_>>();
    #[cfg(feature = "tensor")]
    for (index, instruction) in instructions.iter().enumerate() {
        let source = match &instruction.kind {
            InstructionKind::View(source, _) => Some(*source),
            InstructionKind::Primitive(operation, inputs)
                if operation.permutation_alias().is_some() =>
            {
                Some(inputs[0])
            }
            _ => None,
        };
        if let Some(source) = source {
            let left = representative(&mut parents, index);
            let right = representative(&mut parents, source);
            parents[left.max(right)] = left.min(right);
        }
    }
    let mut requirements = vec![None; instructions.len()];
    for (index, instruction) in instructions.iter().enumerate() {
        let owner = representative(&mut parents, index);
        require_storage(&mut requirements[owner], instruction.required_storage)?;
    }
    for index in 0..instructions.len() {
        let owner = representative(&mut parents, index);
        let storage = if let Some(required) = requirements[owner] {
            required
        } else if owner != index {
            instructions[owner].storage
        } else {
            match &instructions[index].kind {
                InstructionKind::Addition(left, _) => instructions[*left].storage,
                #[cfg(feature = "tensor")]
                InstructionKind::View(source, _) => instructions[*source].storage,
                InstructionKind::Primitive(operation, inputs) => operation.storage().resolve(
                    &inputs
                        .iter()
                        .map(|input| instructions[*input].storage)
                        .collect::<Vec<_>>(),
                )?,
                _ => Storage::Dense,
            }
        };
        instructions[index].storage = storage;
    }
    Ok(())
}
