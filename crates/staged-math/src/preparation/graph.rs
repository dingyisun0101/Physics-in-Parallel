use super::{
    collector::{CapturedObject, Collector, require},
    instruction::{Instruction, InstructionKind},
    plan::{BindingReport, ObjectBinding},
    resolve::{derive_integer_bounds, select_representation},
    value::ObjectMetadata,
};
use crate::{Error, ErrorKind, Result};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

/// One homogeneous equality component, with local instruction addressing.
pub(super) struct BoundComponent {
    pub(super) instructions: Vec<Instruction>,
    pub(super) representation: &'static str,
    /// Local instruction ordinals retained as requested outputs.
    pub(super) roots: Vec<usize>,
    /// Positions in the collection's externally ordered retained roots.
    pub(super) slots: Vec<usize>,
    pub(super) metadata: Vec<ObjectMetadata>,
}
pub(super) struct BoundGraph {
    pub(super) components: Vec<BoundComponent>,
    pub(super) report: BindingReport,
    pub(super) metadata: Vec<ObjectMetadata>,
}

/// Collect all aliases first, then solve equality components independently.
pub(super) fn bind(roots: &[CapturedObject]) -> Result<BoundGraph> {
    if roots.is_empty() {
        return Err(Error::new(
            ErrorKind::Domain,
            "ObjectCollection requires at least one included mathematical object",
        ));
    }
    let mut collector = Collector::default();
    let mut outputs = Vec::new();
    let mut requested = HashSet::new();
    for root in roots {
        let index = root.gather(&mut collector)?;
        if requested.insert(index) {
            outputs.push(index);
        }
    }
    let instructions = &mut collector.instructions;
    derive_integer_bounds(instructions);
    let mut parents: Vec<_> = (0..instructions.len()).collect();
    for (index, instruction) in instructions.iter().enumerate() {
        for dependency in instruction.kind.dependencies().into_iter().flatten() {
            let left = representative(&mut parents, index);
            let right = representative(&mut parents, dependency);
            parents[left.max(right)] = left.min(right);
        }
    }
    let mut components = Vec::<Vec<usize>>::new();
    let mut component_for = vec![0; instructions.len()];
    let mut groups = HashMap::new();
    for (index, assigned_component) in component_for.iter_mut().enumerate() {
        let root = representative(&mut parents, index);
        let next = components.len();
        let group = *groups.entry(root).or_insert_with(|| {
            components.push(Vec::new());
            next
        });
        components[group].push(index);
        *assigned_component = group;
    }
    let mut local = vec![0; instructions.len()];
    let mut requested_by_component = vec![Vec::new(); components.len()];
    for members in &components {
        for (index, global) in members.iter().enumerate() {
            local[*global] = index;
        }
    }
    for (slot, global) in outputs.iter().enumerate() {
        requested_by_component[component_for[*global]].push((slot, *global));
    }
    let mut bound = Vec::new();
    let mut representations = vec![""; instructions.len()];
    for (component, members) in components.iter().enumerate() {
        let mut selected = None;
        let domain = instructions[members[0]].domain;
        let mut lowered = Vec::with_capacity(members.len());
        for global in members {
            let mut instruction = instructions[*global].clone();
            if instruction.domain != domain {
                return Err(Error::new(
                    ErrorKind::Domain,
                    "connected operations have incompatible mathematical domains",
                ));
            }
            require(&mut selected, instruction.required).map_err(|error| {
                Error::new(
                    error.kind(),
                    format!("component {component}, object {global}: {error}"),
                )
            })?;
            instruction.kind.remap(&local);
            lowered.push(instruction);
        }
        let representation = select_representation(&lowered, domain, selected)
            .map_err(|error| Error::new(error.kind(), format!("component {component}: {error}")))?;
        for global in members {
            representations[*global] = representation;
        }
        let mut roots = Vec::new();
        let mut slots = Vec::new();
        let mut metadata = Vec::new();
        for (slot, global) in &requested_by_component[component] {
            roots.push(local[*global]);
            slots.push(*slot);
            metadata.push(object_metadata(&instructions[*global], representation));
        }
        bound.push(BoundComponent {
            instructions: lowered,
            representation,
            roots,
            slots,
            metadata,
        });
    }
    let metadata = outputs
        .iter()
        .map(|root| object_metadata(&instructions[*root], representations[*root]))
        .collect();
    let report = BindingReport {
        objects: instructions
            .iter()
            .enumerate()
            .map(|(object, instruction)| ObjectBinding {
                object,
                component: component_for[object],
                domain: instruction.domain.name(),
                representation: representations[object],
                axes: Arc::clone(&instruction.axes),
                integer_bounds: instruction.integer_bounds,
                intermediate_integer_bounds: instruction.intermediate_integer_bounds,
            })
            .collect(),
        outputs,
        placements: Vec::new(),
    };
    Ok(BoundGraph {
        components: bound,
        report,
        metadata,
    })
}
fn representative(parents: &mut [usize], mut index: usize) -> usize {
    while parents[index] != index {
        parents[index] = parents[parents[index]];
        index = parents[index];
    }
    index
}
fn object_metadata(instruction: &Instruction, representation: &'static str) -> ObjectMetadata {
    ObjectMetadata {
        axes: Arc::clone(&instruction.axes),
        representation,
        integer_bounds: instruction.integer_bounds,
    }
}
impl InstructionKind {
    pub(super) fn dependencies(&self) -> [Option<usize>; 2] {
        match self {
            Self::Addition(left, right) => [Some(*left), Some(*right)],
            Self::Broadcast(source) => [Some(*source), None],
            #[cfg(feature = "tensor")]
            Self::View(source, _) | Self::Sum(source) => [Some(*source), None],
            _ => [None, None],
        }
    }
    fn remap(&mut self, local: &[usize]) {
        match self {
            Self::Addition(left, right) => {
                *left = local[*left];
                *right = local[*right];
            }
            Self::Broadcast(source) => *source = local[*source],
            #[cfg(feature = "tensor")]
            Self::View(source, _) | Self::Sum(source) => *source = local[*source],
            _ => {}
        }
    }
}
