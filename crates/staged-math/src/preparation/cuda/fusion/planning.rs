//! Only pure exclusive chains with already available operands may be fused.
use super::execution;
use crate::{
    Result,
    object::{ElementwiseMeaning, PreparedPrimitive, UnaryArithmetic},
    preparation::{
        diagnostic::ObjectDiagnostic,
        instruction::{Instruction, InstructionKind},
        value::{ObjectMetadata, ResidentValue},
    },
};
use staged_compute::KernelContext;
/// One native pointwise meaning; scalar operand slots refer to external inputs.
#[derive(Clone)]
pub(super) struct Stage {
    pub(super) meaning: ElementwiseMeaning,
    pub(super) parameter: Option<usize>,
    pub(super) metadata: ObjectMetadata,
    pub(super) object: usize,
    pub(super) name: &'static str,
}
struct Region {
    last: usize,
    dependencies: Vec<usize>,
    kernel: PreparedPrimitive,
    metadata: ObjectMetadata,
}
/// Prepared regions never cross a retained root, shared result or external source.
pub(in crate::preparation) struct FusionPlan {
    regions: Vec<Option<Region>>,
}
impl FusionPlan {
    pub(in crate::preparation) fn compile(
        instructions: &[Instruction],
        metadata: &[ObjectMetadata],
        roots: &[usize],
    ) -> Result<Self> {
        let mut uses = vec![0usize; instructions.len()];
        for node in instructions {
            for input in node.kind.dependencies().into_iter().flatten() {
                uses[input] += 1;
            }
        }
        let mut covered = vec![false; instructions.len()];
        let mut regions: Vec<Option<Region>> = (0..instructions.len()).map(|_| None).collect();
        for end in (0..instructions.len()).rev() {
            if covered[end]
                || !matches!(metadata[end].representation, "f32" | "f64")
                || metadata[end].storage != crate::object::Storage::Dense
            {
                continue;
            }
            let mut nodes = Vec::new();
            let mut current = end;
            while let Some((_, inputs)) = meaning(&instructions[current]) {
                if metadata[current].representation != metadata[end].representation
                    || metadata[current].axes != metadata[end].axes
                    || metadata[current].storage != crate::object::Storage::Dense
                {
                    break;
                }
                nodes.push(current);
                let previous = inputs[0];
                if current == 0
                    || previous + 1 != current
                    || covered[previous]
                    || roots.contains(&previous)
                    || uses[previous] != 1
                {
                    break;
                }
                current = previous;
            }
            if nodes.len() < 2 {
                continue;
            }
            nodes.reverse();
            let first = nodes[0];
            let (_, first_inputs) = meaning(&instructions[first]).unwrap();
            let mut dependencies = vec![first_inputs[0]];
            let mut stages = Vec::new();
            let mut cpu_kernels = Vec::new();
            let mut valid = true;
            for &node in &nodes {
                let (meaning, inputs) = meaning(&instructions[node]).unwrap();
                let parameter = if inputs.len() == 2 {
                    let source = inputs[1];
                    if source >= first
                        || !metadata[source].axes.is_empty()
                        || metadata[source].representation != metadata[end].representation
                        || metadata[source].storage != crate::object::Storage::Dense
                    {
                        valid = false;
                        break;
                    }
                    Some(
                        if let Some(slot) = dependencies
                            .iter()
                            .enumerate()
                            .skip(1)
                            .find_map(|(slot, &input)| (input == source).then_some(slot))
                        {
                            slot
                        } else {
                            dependencies.push(source);
                            dependencies.len() - 1
                        },
                    )
                } else {
                    None
                };
                let InstructionKind::Primitive(operation, _) = &instructions[node].kind else {
                    unreachable!()
                };
                let input_metadata = inputs
                    .iter()
                    .map(|&source| metadata[source].clone())
                    .collect::<Vec<_>>();
                cpu_kernels.push(operation.lower(&metadata[node], &input_metadata)?);
                stages.push(Stage {
                    meaning,
                    parameter,
                    metadata: metadata[node].clone(),
                    object: instructions[node].object,
                    name: operation.name(),
                });
            }
            if !valid {
                continue;
            }
            let entries = crate::domain::validate_axes(&metadata[end].axes)?;
            if entries
                .checked_mul(stages.len())
                .is_none_or(|n| n > u32::MAX as usize / 16)
            {
                continue;
            }
            let gpu = execution::gpu(&metadata[end], stages.clone());
            let cpu = cpu(stages, cpu_kernels);
            let input_metadata = dependencies
                .iter()
                .map(|&source| metadata[source].clone())
                .collect::<Vec<_>>();
            let kernel = super::super::execution::select(&metadata[end], &input_metadata, gpu, cpu);
            for &node in &nodes {
                covered[node] = true;
            }
            regions[first] = Some(Region {
                last: end,
                dependencies,
                kernel,
                metadata: metadata[end].clone(),
            });
        }
        Ok(Self { regions })
    }
    /// Empty plans avoid allocating execution bookkeeping in ordinary CPU paths.
    pub(in crate::preparation) fn is_empty(&self) -> bool {
        self.regions.iter().all(Option::is_none)
    }
    #[cfg(test)]
    pub(super) fn region_count(&self) -> usize {
        self.regions.iter().filter(|r| r.is_some()).count()
    }
    /// Dynamic selections may expose a formerly private intermediate; such a
    /// selection retains its original individual controllers and live aliases.
    pub(in crate::preparation) fn execute(
        &self,
        first: usize,
        active: &[bool],
        roots: &[usize],
        context: &KernelContext<'_>,
        values: &mut [Option<ResidentValue>],
        bypassed: &mut [bool],
    ) -> staged_compute::Result<bool> {
        let Some(region) = &self.regions[first] else {
            return Ok(false);
        };
        if !(first..=region.last).all(|node| active[node])
            || (first..region.last).any(|node| roots.contains(&node) || values[node].is_some())
        {
            return Ok(false);
        }
        let inputs = region
            .dependencies
            .iter()
            .map(|&source| {
                values[source]
                    .as_ref()
                    .expect("fused external dependency is live")
            })
            .collect::<Vec<_>>();
        let storage = (region.kernel)(context, &inputs)?;
        values[region.last] = Some(ResidentValue {
            metadata: region.metadata.clone(),
            storage,
        });
        bypassed[first..=region.last].fill(true);
        Ok(true)
    }
}
fn meaning(instruction: &Instruction) -> Option<(ElementwiseMeaning, &[usize])> {
    let InstructionKind::Primitive(operation, inputs) = &instruction.kind else {
        return None;
    };
    let meaning = operation.elementwise()?;
    if matches!(
        meaning,
        ElementwiseMeaning::Unary(UnaryArithmetic::LogicalNegation)
    ) {
        return None;
    }
    Some((meaning, inputs))
}
fn cpu(stages: Vec<Stage>, kernels: Vec<PreparedPrimitive>) -> PreparedPrimitive {
    Box::new(move |context, inputs| {
        let mut previous = None::<ResidentValue>;
        for (stage, kernel) in stages.iter().zip(&kernels) {
            let source = previous.as_ref().unwrap_or(inputs[0]);
            let arguments = if let Some(parameter) = stage.parameter {
                vec![source, inputs[parameter]]
            } else {
                vec![source]
            };
            let storage = kernel(context, &arguments).map_err(|error| {
                ObjectDiagnostic::new(stage.object, stage.name).execution_failure(error)
            })?;
            previous = Some(ResidentValue {
                metadata: stage.metadata.clone(),
                storage,
            });
        }
        Ok(previous
            .expect("a fused region has at least two stages")
            .storage)
    })
}
