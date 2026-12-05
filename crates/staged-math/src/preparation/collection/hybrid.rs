//! Independent dependency groups retain independent CPU/GPU algorithm selection.
use super::super::{
    general::GeneralPlan, graph::BoundGraph, instruction::InstructionKind, runtime,
};
use crate::Result;
use staged_compute::{ExecutionContext, ExecutionProfile, ExecutionTarget};
use std::{
    collections::{BTreeMap, HashSet},
    sync::Arc,
};

/// Root slots, one typed initializer and its actual compute target.
pub(super) type Loader = (Vec<usize>, runtime::ComponentLoader, ExecutionTarget);
/// Keeps the specialized addition path for every group unaffected by CPU-only primitives.
pub(super) fn loaders(graph: &mut BoundGraph, context: &ExecutionContext) -> Result<Vec<Loader>> {
    if graph.general.is_none() {
        let mut loaders = Vec::new();
        for component in &graph.components {
            let (load, placement) = runtime::component(component, context)?;
            loaders.push((component.slots.clone(), load, placement.target));
            graph.report.placements.push(placement);
        }
        return Ok(loaders);
    }
    let (instructions, _) = graph.general.as_ref().expect("checked general graph");
    let mut parents = (0..instructions.len()).collect::<Vec<_>>();
    for (node, instruction) in instructions.iter().enumerate() {
        for dependency in instruction.kind.dependencies().into_iter().flatten() {
            let a = root(&mut parents, node);
            let b = root(&mut parents, dependency);
            parents[a.max(b)] = a.min(b);
        }
    }
    let groups = (0..instructions.len())
        .map(|node| root(&mut parents, node))
        .collect::<Vec<_>>();
    let cpu = instructions
        .iter()
        .enumerate()
        .filter_map(|(node, instruction)| {
            (matches!(instruction.kind, InstructionKind::Primitive(..))
                || instruction.storage != crate::object::Storage::Dense)
                .then_some(groups[node])
        })
        .collect::<HashSet<_>>();
    let mut cpu_outputs = BTreeMap::<usize, (Vec<usize>, Vec<usize>)>::new();
    for (slot, node) in graph.report.outputs.iter().enumerate() {
        if cpu.contains(&groups[*node]) {
            let (slots, nodes) = cpu_outputs.entry(groups[*node]).or_default();
            slots.push(slot);
            nodes.push(*node);
        }
    }
    let program = Arc::new(GeneralPlan::compile(graph)?);
    graph.report.operations = super::super::placement::operations(graph, context)?;
    let mut loaders = Vec::new();
    for component in &graph.components {
        let first = component.instructions[0].object;
        if cpu.contains(&groups[first]) {
            graph
                .report
                .placements
                .push(context.placement_for(ExecutionProfile::Control));
        } else {
            let (load, placement) = runtime::component(component, context)?;
            loaders.push((first, (component.slots.clone(), load, placement.target)));
            graph.report.placements.push(placement);
        }
    }
    for (first, (slots, nodes)) in cpu_outputs {
        let selected = program.select(nodes, &[]);
        let program = Arc::clone(&program);
        let load: runtime::ComponentLoader =
            Box::new(move |context| selected.evaluate(&program, context, &[]));
        loaders.push((first, (slots, load, ExecutionTarget::Cpu)));
    }
    loaders.sort_by_key(|(first, _)| *first);
    Ok(loaders.into_iter().map(|(_, loader)| loader).collect())
}
/// Canonical original node ordinal; representation-equality components stay separate.
fn root(parents: &mut [usize], mut node: usize) -> usize {
    while parents[node] != node {
        parents[node] = parents[parents[node]];
        node = parents[node];
    }
    node
}
