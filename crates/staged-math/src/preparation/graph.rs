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
    /// Definition identity lookup used only during retained program preparation.
    pub(super) indices: HashMap<usize, usize>,
    pub(super) components: Vec<BoundComponent>,
    pub(super) report: BindingReport,
    pub(super) metadata: Vec<ObjectMetadata>,
    /// Global typed DAG for primitives whose data and representation relations differ.
    pub(super) general: Option<(Vec<Instruction>, Vec<ObjectMetadata>)>,
}

/// Collect all aliases first, then solve equality components independently.
pub(super) fn bind(roots: &[CapturedObject]) -> Result<BoundGraph> {
    bind_with_equalities(roots, &[], false)
}
/// Resolves mutation's value/destination equality before any numerical filling.
pub(super) fn bind_with_equalities(
    roots: &[CapturedObject],
    equalities: &[(CapturedObject, CapturedObject)],
    force_general: bool,
) -> Result<BoundGraph> {
    let configuration = crate::object::configuration_snapshot();
    if roots.is_empty() {
        return Err(Error::new(
            ErrorKind::Domain,
            "ObjectCollection requires at least one included mathematical object",
        ));
    }
    let mut collector = Collector::default();
    for root in roots {
        root.install_sources(&mut collector)?;
    }
    for (destination, values) in equalities {
        destination.install_sources(&mut collector)?;
        values.install_sources(&mut collector)?;
    }
    let mut outputs = Vec::new();
    let mut requested = HashSet::new();
    for root in roots {
        let index = root.gather(&mut collector)?;
        if requested.insert(index) {
            outputs.push(index);
        }
    }
    let constraints = equalities
        .iter()
        .map(|(destination, values)| {
            Ok((
                destination.gather(&mut collector)?,
                values.gather(&mut collector)?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    // Instructions own their captured sources; subsequent attachment cannot change this plan.
    drop(configuration);
    let instructions = &mut collector.instructions;
    super::storage::resolve(instructions)?;
    let mut parents: Vec<_> = (0..instructions.len()).collect();
    for (index, instruction) in instructions.iter().enumerate() {
        for dependency in instruction
            .kind
            .binding_dependencies()
            .into_iter()
            .flatten()
        {
            let left = representative(&mut parents, index);
            let right = representative(&mut parents, dependency);
            parents[left.max(right)] = left.min(right);
        }
    }
    for (destination, values) in constraints {
        crate::domain::compatible_axes(
            &instructions[destination].axes,
            &instructions[values].axes,
        )?;
        let left = representative(&mut parents, destination);
        let right = representative(&mut parents, values);
        parents[left.max(right)] = left.min(right);
    }
    let (domain_components, domain_component_for) = partition(&mut parents);
    super::domain_resolution::solve(instructions, &domain_components, &domain_component_for)?;
    // Canonical inclusion cannot cast an already bound same-domain object. Only
    // after domains resolve can we distinguish equal dtype from component-width
    // preservation or a newly introduced field representation.
    for (index, instruction) in instructions.iter().enumerate() {
        if let InstructionKind::Primitive(operation, inputs) = &instruction.kind
            && let crate::object::BindingRelation::DomainInclusion(operand)
            | crate::object::BindingRelation::Magnitude(operand) = operation.binding()
        {
            let source = *inputs.get(operand).ok_or_else(|| {
                Error::new(
                    ErrorKind::Domain,
                    "domain inclusion names a missing operand",
                )
            })?;
            if instruction.domain == instructions[source].domain {
                let left = representative(&mut parents, index);
                let right = representative(&mut parents, source);
                parents[left.max(right)] = left.min(right);
            }
        }
    }
    let (components, component_for) = partition(&mut parents);
    derive_integer_bounds(instructions);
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
    // Component-width relationships link Real and Complex precision without
    // pretending those mathematical domains have identical representations.
    let mut precision_parents: Vec<_> = (0..components.len()).collect();
    for (index, instruction) in instructions.iter().enumerate() {
        if let InstructionKind::Primitive(operation, inputs) = &instruction.kind {
            let sources = match operation.binding() {
                crate::object::BindingRelation::DomainInclusion(operand)
                    if instruction.domain == crate::domain::DomainKind::Complex
                        && inputs.get(operand).is_some_and(|source| {
                            instructions[*source].domain == crate::domain::DomainKind::Real
                        }) =>
                {
                    std::slice::from_ref(&inputs[operand])
                }
                crate::object::BindingRelation::FieldOperandComponentWidth(operand)
                | crate::object::BindingRelation::Magnitude(operand)
                    if inputs.get(operand).is_some_and(|source| {
                        matches!(
                            instructions[*source].domain,
                            crate::domain::DomainKind::Real | crate::domain::DomainKind::Complex
                        )
                    }) =>
                {
                    std::slice::from_ref(&inputs[operand])
                }
                crate::object::BindingRelation::ComponentWidths => inputs.as_slice(),
                #[cfg(feature = "transforms")]
                crate::object::BindingRelation::ComponentWidthsPreferResult(_) => inputs.as_slice(),
                #[cfg(feature = "algorithms")]
                crate::object::BindingRelation::ComponentWidthsPrefix(count) => {
                    &inputs[..count.min(inputs.len())]
                }
                #[cfg(feature = "algorithms")]
                crate::object::BindingRelation::FieldResultComponentWidthsPrefix(count)
                    if matches!(
                        instruction.domain,
                        crate::domain::DomainKind::Real | crate::domain::DomainKind::Complex
                    ) =>
                {
                    &inputs[..count.min(inputs.len())]
                }
                _ => continue,
            };
            for &source in sources {
                if !matches!(
                    instruction.domain,
                    super::resolve::DomainKind::Real | super::resolve::DomainKind::Complex
                ) || !matches!(
                    instructions[source].domain,
                    super::resolve::DomainKind::Real | super::resolve::DomainKind::Complex
                ) {
                    return Err(Error::new(
                        ErrorKind::Domain,
                        "component-width relationship requires real or complex mathematical domains",
                    ));
                }
                let left = representative(&mut precision_parents, component_for[index]);
                let right = representative(&mut precision_parents, component_for[source]);
                precision_parents[left.max(right)] = left.min(right);
            }
        }
    }
    let mut precision_groups = HashMap::<usize, Vec<usize>>::new();
    for component in 0..components.len() {
        let root = representative(&mut precision_parents, component);
        precision_groups.entry(root).or_default().push(component);
    }
    for peers in precision_groups.into_values() {
        let double = peers.iter().any(|peer| {
            matches!(bound[*peer].representation, "f64")
                || bound[*peer].representation
                    == std::any::type_name::<crate::scalar::ComplexValue<f64>>()
        });
        if double {
            for peer in peers {
                if components[peer].iter().any(|global| {
                    instructions[*global].required.is_some_and(|name| {
                        name == "f32"
                            || name == std::any::type_name::<crate::scalar::ComplexValue<f32>>()
                    })
                }) {
                    return Err(Error::new(
                        ErrorKind::Representation,
                        "connected real/complex component widths conflict; request an explicit conversion",
                    ));
                }
                let representation = match instructions[components[peer][0]].domain {
                    super::resolve::DomainKind::Real => "f64",
                    super::resolve::DomainKind::Complex => {
                        std::any::type_name::<crate::scalar::ComplexValue<f64>>()
                    }
                    _ => continue,
                };
                bound[peer].representation = representation;
                for metadata in &mut bound[peer].metadata {
                    metadata.representation = representation;
                }
                for global in &components[peer] {
                    representations[*global] = representation;
                }
            }
        }
    }
    let general = (force_general
        || instructions
            .iter()
            .any(|instruction| instruction.storage != crate::object::Storage::Dense)
        || instructions
            .iter()
            .any(|instruction| matches!(instruction.kind, InstructionKind::Primitive(_, _))))
    .then(|| {
        (
            instructions.clone(),
            instructions
                .iter()
                .enumerate()
                .map(|(index, instruction)| object_metadata(instruction, representations[index]))
                .collect(),
        )
    });
    let metadata = outputs
        .iter()
        .map(|root| object_metadata(&instructions[*root], representations[*root]))
        .collect();
    let working_storage = instructions
        .iter()
        .enumerate()
        .map(|(index, instruction)| match &instruction.kind {
            InstructionKind::Primitive(operation, inputs) => operation.working_storage(
                &object_metadata(instruction, representations[index]),
                &inputs
                    .iter()
                    .map(|&input| object_metadata(&instructions[input], representations[input]))
                    .collect::<Vec<_>>(),
            ),
            _ => Ok(None),
        })
        .collect::<Result<Vec<_>>>()?;
    let report = BindingReport {
        objects: instructions
            .iter()
            .enumerate()
            .map(|(object, instruction)| ObjectBinding {
                object,
                component: component_for[object],
                domain: instruction.domain.name(),
                representation: representations[object],
                storage: instruction.storage.name(),
                axes: Arc::clone(&instruction.axes),
                integer_bounds: instruction.integer_bounds,
                intermediate_integer_bounds: instruction.intermediate_integer_bounds,
                working_storage: working_storage[object].clone(),
            })
            .collect(),
        outputs,
        placements: Vec::new(),
        operations: Vec::new(),
    };
    Ok(BoundGraph {
        indices: collector.seen,
        components: bound,
        report,
        metadata,
        general,
    })
}
pub(super) fn representative(parents: &mut [usize], mut index: usize) -> usize {
    while parents[index] != index {
        parents[index] = parents[parents[index]];
        index = parents[index];
    }
    index
}
/// Stable topological groups shared by mathematical and representation equality.
fn partition(parents: &mut [usize]) -> (Vec<Vec<usize>>, Vec<usize>) {
    let mut groups = HashMap::new();
    let mut components = Vec::<Vec<usize>>::new();
    let mut component_for = vec![0; parents.len()];
    for (index, assigned_component) in component_for.iter_mut().enumerate() {
        let root = representative(parents, index);
        let next = components.len();
        let group = *groups.entry(root).or_insert_with(|| {
            components.push(Vec::new());
            next
        });
        components[group].push(index);
        *assigned_component = group;
    }
    (components, component_for)
}
fn object_metadata(instruction: &Instruction, representation: &'static str) -> ObjectMetadata {
    ObjectMetadata {
        storage: instruction.storage,
        axes: Arc::clone(&instruction.axes),
        representation,
        integer_bounds: instruction.integer_bounds,
    }
}
impl InstructionKind {
    pub(super) fn dependencies(&self) -> Vec<Option<usize>> {
        match self {
            Self::Addition(left, right) => vec![Some(*left), Some(*right)],
            Self::Broadcast(source) => vec![Some(*source)],
            Self::Primitive(_, inputs) => inputs.iter().map(|input| Some(*input)).collect(),
            #[cfg(feature = "tensor")]
            Self::View(source, _) | Self::Sum(source) => vec![Some(*source)],
            _ => Vec::new(),
        }
    }
    /// Casting and codomain dependencies do not equate whole representations.
    fn binding_dependencies(&self) -> Vec<Option<usize>> {
        match self {
            Self::Primitive(operation, _inputs) => match operation.binding() {
                crate::object::BindingRelation::SameRepresentation => self.dependencies(),
                #[cfg(feature = "structures")]
                crate::object::BindingRelation::InputRepresentation(operand) => {
                    vec![_inputs.get(operand).copied()]
                }
                _ => Vec::new(),
            },
            _ => self.dependencies(),
        }
    }
    fn remap(&mut self, local: &[usize]) {
        match self {
            Self::Addition(left, right) => {
                *left = local[*left];
                *right = local[*right];
            }
            Self::Broadcast(source) => *source = local[*source],
            Self::Primitive(_, inputs) => {
                for input in inputs {
                    *input = local[*input];
                }
            }
            #[cfg(feature = "tensor")]
            Self::View(source, _) | Self::Sum(source) => *source = local[*source],
            _ => {}
        }
    }
}
