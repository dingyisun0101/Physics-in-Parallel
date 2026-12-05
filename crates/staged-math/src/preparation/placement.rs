//! Prepared mathematical alternatives are distinct from a host controller's target.
use super::{graph::BoundGraph, instruction::InstructionKind, plan::OperationPlacement};
use crate::Result;
/// Reports shape/type eligibility without filling arrays or selecting a device.
/// Runtime choices additionally use residency, cold setup, memory and complete costs.
pub(super) fn operations(
    graph: &BoundGraph,
    context: &staged_compute::ExecutionContext,
) -> Result<Vec<OperationPlacement>> {
    let Some((instructions, metadata)) = &graph.general else {
        return Ok(Vec::new());
    };
    let mut reports = Vec::with_capacity(instructions.len());
    for (index, instruction) in instructions.iter().enumerate() {
        let operation = match &instruction.kind {
            InstructionKind::Constant(_) => "constant initialization",
            InstructionKind::Native(_) => "native input initialization",
            InstructionKind::Primitive(op, _) => op.name(),
            InstructionKind::Addition(..) => "addition",
            InstructionKind::Broadcast(_) => "constant broadcast",
            #[cfg(feature = "tensor")]
            InstructionKind::Sum(_) => "summation",
            #[cfg(feature = "tensor")]
            InstructionKind::View(..) => "selected view",
        };
        #[cfg(feature = "cuda")]
        let provider = {
            let inputs = instruction
                .kind
                .dependencies()
                .into_iter()
                .flatten()
                .map(|source| metadata[source].clone())
                .collect::<Vec<_>>();
            match &instruction.kind {
                InstructionKind::Primitive(op, _) => op.cuda_lower(&metadata[index], &inputs)?,
                _ => super::general::cuda_builtin(instruction, &metadata[index], &inputs)?,
            }
        };
        #[cfg(feature = "cuda")]
        let (gpu_implementation, gpu_available, reason) = if let Some(provider) = provider {
            if context.report().gpu.is_none() {
                (
                    true,
                    false,
                    "GPU implementation exists; this environment has no admitted GPU".into(),
                )
            } else {
                let unavailable = provider
                    .libraries()
                    .iter()
                    .copied()
                    .filter(|library| {
                        !context
                            .cuda_libraries()
                            .iter()
                            .any(|status| status.library == *library && status.available)
                    })
                    .collect::<Vec<_>>();
                if unavailable.is_empty() {
                    (true,true,"runtime choice uses native representation, physical-owner transfers, residency, setup, working set and observation cost".into())
                } else {
                    (
                        true,
                        false,
                        format!(
                            "optional CUDA numerical runtimes are unavailable: {unavailable:?}"
                        ),
                    )
                }
            }
        } else {
            (false,false,"this shape, storage or mathematical algorithm uses its native CPU implementation; views are metadata aliases".into())
        };
        #[cfg(not(feature = "cuda"))]
        let (gpu_implementation, gpu_available, reason) = {
            let _ = (index, metadata, context);
            (
                false,
                false,
                "CUDA support was not built; native CPU implementation retained".into(),
            )
        };
        reports.push(OperationPlacement {
            object: instruction.object,
            operation,
            gpu_implementation,
            gpu_available,
            reason,
        });
    }
    Ok(reports)
}
