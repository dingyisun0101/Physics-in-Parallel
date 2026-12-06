//! Joint binding and execution of explicit updates over one exclusively owned state.
#[cfg(feature = "tensor")]
use super::instruction::InstructionKind;
use super::{
    collection::{CollectionBindings, ResidentObjects},
    collector::CapturedObject,
    general::{GeneralPlan, GeneralSelection, failure},
    graph,
    layout::Layout,
    value::{ObjectMetadata, ResidentValue},
};
use crate::{Error, ErrorKind, Result, execution::UpdatePlan, object::Primitive};
use staged_compute::{
    Definition, Input, KernelContext, PreparedState, PreparedTransition, Transition,
};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

/// One original owner and a regular alias's exact rectangular coordinate region.
struct Region {
    owner: usize,
    layout: Layout,
    parent: Option<usize>,
}
/// Bound lifetime constraint over a possibly overlapping retained alias.
struct BoundCheck {
    bounds: crate::scalar::IntegerBounds,
    region: Layout,
}
/// One future assignment; its read subgraph and output-copy kernel are already specialized.
struct Assignment {
    selection: GeneralSelection,
    copy: crate::object::PreparedPrimitive,
    destination: ObjectMetadata,
    layout: Layout,
    checks: Vec<BoundCheck>,
}
/// Shared immutable program; it owns no mutable numerical state or worker pool.
pub(super) struct RetainedProgram {
    pub(super) plan: GeneralPlan,
    initial: GeneralSelection,
    assignments: Vec<Assignment>,
    pub(super) metadata: Vec<ObjectMetadata>,
    simultaneous: bool,
    /// Reconstructs aliases from supplied canonical owners, pruning every original initializer.
    pub(super) restoration: GeneralSelection,
    /// Canonical snapshot owners are rebuilt from their saved source, never current operators.
    #[cfg(feature = "algorithms")]
    pub(super) snapshots: Vec<(usize, usize)>,
}
/// Reusable compute preparation plus the public included-object lookup contract.
pub(crate) struct PreparedRetained {
    pub(super) compute: PreparedState<ResidentObjects>,
    pub(crate) bindings: Arc<CollectionBindings>,
    /// Live owner positions in the state, in stable retained-root order.
    pub(crate) owner_slots: Arc<[usize]>,
    pub(super) program: Arc<RetainedProgram>,
}
impl PreparedRetained {
    pub(crate) fn instantiate(&self) -> Result<staged_compute::StatefulInstance<ResidentObjects>> {
        self.compute.initialize().map_err(super::execution_error)
    }
}

/// Validates region membership, bindings and simultaneous exclusion before any filling.
pub(crate) fn prepare_retained(
    roots: &[CapturedObject],
    updates: &UpdatePlan,
    context: &staged_compute::ExecutionContext,
) -> Result<PreparedRetained> {
    if updates.updates.is_empty() {
        return Err(Error::new(
            ErrorKind::Domain,
            "a retained transition requires at least one explicit update",
        ));
    }
    let equalities = updates
        .updates
        .iter()
        .map(|update| (update.destination.clone(), update.values.clone()))
        .collect::<Vec<_>>();
    let mut graph = graph::bind_with_equalities(roots, &equalities, true)?;
    let (instructions, metadata) = graph
        .general
        .as_ref()
        .expect("retained graphs use the general compiler");
    let mut regions: Vec<Region> = Vec::with_capacity(instructions.len());
    for (node, instruction) in instructions.iter().enumerate() {
        #[cfg(feature = "tensor")]
        let alias = match &instruction.kind {
            InstructionKind::View(source, selection) => Some(Region {
                owner: regions[*source].owner,
                layout: regions[*source]
                    .layout
                    .selected(&metadata[*source].axes, selection),
                parent: Some(*source),
            }),
            InstructionKind::Primitive(operation, inputs) => {
                operation.permutation_alias().map(|order| Region {
                    owner: regions[inputs[0]].owner,
                    layout: regions[inputs[0]].layout.permuted(order),
                    parent: Some(inputs[0]),
                })
            }
            _ => None,
        };
        let region = Region {
            owner: node,
            layout: Layout::dense(&instruction.axes),
            parent: None,
        };
        #[cfg(feature = "tensor")]
        let region = alias.unwrap_or(region);
        regions.push(region);
    }
    let mut retained = Vec::new();
    let mut slots = HashMap::new();
    let mut identities = Vec::new();
    for root in roots {
        if let std::collections::hash_map::Entry::Vacant(entry) = slots.entry(root.identity.key) {
            entry.insert(retained.len());
            retained.push(graph.indices[&root.identity.key]);
            identities.push(root.identity.clone());
        }
    }
    let included = retained.clone();
    let mut constrained = HashSet::new();
    for root in &included {
        let owner = regions[*root].owner;
        if !retained.contains(&owner) {
            retained.push(owner);
        }
        add_lineage(*root, &regions, &mut constrained);
    }
    #[cfg(feature = "algorithms")]
    let snapshots = instructions
        .iter()
        .enumerate()
        .filter_map(|(node, instruction)| {
            if let InstructionKind::Primitive(operation, _) = &instruction.kind
                && operation.is_run_snapshot()
            {
                let slot = retained
                    .iter()
                    .position(|retained| *retained == node)
                    .unwrap_or_else(|| {
                        retained.push(node);
                        retained.len() - 1
                    });
                Some((slot, node))
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    let live: Vec<_> = retained
        .iter()
        .enumerate()
        .map(|(slot, node)| (*node, slot))
        .collect();
    let plan = GeneralPlan::compile(&graph)?;
    graph.report.operations = super::placement::operations(&graph, context)?;
    let initial = plan.select(retained.clone(), &[]);
    let owner_slots: Arc<[usize]> = retained
        .iter()
        .enumerate()
        .filter_map(|(slot, node)| (regions[*node].owner == *node).then_some(slot))
        .collect::<Vec<_>>()
        .into();
    let owner_inputs = owner_slots
        .iter()
        .enumerate()
        .map(|(slot, position)| (retained[*position], slot))
        .collect::<Vec<_>>();
    let restoration = plan.select(retained.clone(), &owner_inputs);
    let mut assignments = Vec::new();
    let mut destinations = Vec::new();
    for update in &updates.updates {
        let destination = graph.indices[&update.destination.identity.key];
        let values = graph.indices[&update.values.identity.key];
        let region = &regions[destination];
        if !included.iter().any(|root| {
            regions[*root].owner == region.owner && regions[*root].layout.contains(&region.layout)
        }) {
            return Err(Error::new(
                ErrorKind::Aliasing,
                "update destination is outside every explicitly included state object; include the owner or a containing region",
            ));
        }
        if updates.simultaneous
            && destinations.iter().any(|earlier: &usize| {
                regions[*earlier].owner == region.owner
                    && regions[*earlier].layout.overlaps(&region.layout)
            })
        {
            return Err(Error::new(
                ErrorKind::Aliasing,
                "simultaneous update destinations overlap; use disjoint regions or an explicitly ordered plan",
            ));
        }
        destinations.push(destination);
        let mut constraints = constrained.clone();
        add_lineage(destination, &regions, &mut constraints);
        let checks = constraints
            .into_iter()
            .filter(|node| {
                let constraint = &regions[*node];
                constraint.owner == region.owner && constraint.layout.overlaps(&region.layout)
            })
            .filter_map(|node| {
                metadata[node].integer_bounds.map(|bounds| BoundCheck {
                    bounds,
                    region: regions[node].layout.clone(),
                })
            })
            .collect();
        assignments.push(Assignment {
            selection: plan.select(vec![destination, values], &live),
            copy: super::CopyPrimitive
                .prepare(&metadata[values], std::slice::from_ref(&metadata[values]))?,
            destination: metadata[destination].clone(),
            layout: region.layout.clone(),
            checks,
        });
    }
    let state_metadata = retained
        .iter()
        .map(|node| metadata[*node].clone())
        .collect::<Vec<_>>();
    graph.report.outputs = included;
    graph.report.placements = graph
        .components
        .iter()
        .map(|_| context.placement_for(staged_compute::ExecutionProfile::Control))
        .collect();
    let bindings = Arc::new(CollectionBindings {
        report: graph.report,
        metadata: state_metadata.clone(),
        slots,
        _identities: identities,
    });
    let program = Arc::new(RetainedProgram {
        plan,
        initial,
        assignments,
        metadata: state_metadata.clone(),
        simultaneous: updates.simultaneous,
        restoration,
        #[cfg(feature = "algorithms")]
        snapshots,
    });
    let initial_program = Arc::clone(&program);
    let input = Input::deferred(state_metadata, move |context| {
        Ok(ResidentObjects {
            values: initial_program
                .initial
                .evaluate(&initial_program.plan, context, &[])?,
        })
    });
    let compute = Definition::input(input)
        .with_transition(RetainedTransition(Arc::clone(&program)))
        .prepare(context)
        .map_err(super::execution_error)?;
    Ok(PreparedRetained {
        compute,
        bindings,
        owner_slots,
        program,
    })
}
/// Includes only alias ancestors; numerical expression inputs are independent values.
fn add_lineage(mut node: usize, regions: &[Region], output: &mut HashSet<usize>) {
    loop {
        output.insert(node);
        if let Some(parent) = regions[node].parent {
            node = parent;
        } else {
            break;
        }
    }
}

/// Compute-facing transition factory; math has already resolved its contracts.
struct RetainedTransition(Arc<RetainedProgram>);
impl Transition<ResidentObjects> for RetainedTransition {
    fn name(&self) -> &str {
        if self.0.simultaneous {
            "simultaneous mathematical updates"
        } else {
            "ordered mathematical updates"
        }
    }
    fn prepare(
        &self,
        _: &staged_compute::PrepareContext<'_>,
        metadata: &Vec<ObjectMetadata>,
    ) -> staged_compute::Result<PreparedTransition<ResidentObjects>> {
        if *metadata != self.0.metadata {
            return Err(staged_compute::Error::new(
                staged_compute::Phase::Preparation,
                "retained initialization metadata differs from its transition",
            ));
        }
        let program = Arc::clone(&self.0);
        Ok(PreparedTransition::new(
            move |context, state: &mut ResidentObjects| {
                if program.simultaneous {
                    let frozen = program
                        .assignments
                        .iter()
                        .map(|assignment| {
                            assignment.evaluate(&program.plan, context, &state.values)
                        })
                        .collect::<staged_compute::Result<Vec<_>>>()?;
                    for (assignment, (destination, values)) in
                        program.assignments.iter().zip(frozen)
                    {
                        assignment.commit(context, &destination, &values)?;
                    }
                } else {
                    for assignment in &program.assignments {
                        let (destination, values) =
                            assignment.evaluate(&program.plan, context, &state.values)?;
                        assignment.commit(context, &destination, &values)?;
                    }
                }
                Ok(())
            },
        ))
    }
}
impl Assignment {
    /// Freezes a complete new value before any write, including a direct alias RHS.
    fn evaluate(
        &self,
        plan: &GeneralPlan,
        context: &KernelContext<'_>,
        live: &[ResidentValue],
    ) -> staged_compute::Result<(ResidentValue, ResidentValue)> {
        let mut outputs = self.selection.evaluate(plan, context, live)?;
        let values = outputs.pop().expect("prepared assignment has a value");
        let destination = outputs
            .pop()
            .expect("prepared assignment has a destination");
        let storage = (self.copy)(context, &[&values])?;
        let values = ResidentValue {
            metadata: values.metadata,
            storage,
        };
        check_bounds(context, &values, &self.layout, &self.checks)?;
        Ok((destination, values))
    }
    #[cfg(feature = "cpu")]
    fn commit(
        &self,
        context: &KernelContext<'_>,
        destination: &ResidentValue,
        values: &ResidentValue,
    ) -> staged_compute::Result<()> {
        values
            .storage
            .copy_into(context, &destination.storage, &self.destination)
    }
    #[cfg(not(feature = "cpu"))]
    fn commit(
        &self,
        _: &KernelContext<'_>,
        _: &ResidentValue,
        _: &ResidentValue,
    ) -> staged_compute::Result<()> {
        let _ = &self.destination;
        Err(staged_compute::Error::new(
            staged_compute::Phase::Execution,
            "retained numerical writes require an enabled CPU backend",
        ))
    }
}
/// Checks every permanent overlapping alias constraint, without a conversion hub.
fn check_bounds(
    context: &KernelContext<'_>,
    value: &ResidentValue,
    layout: &Layout,
    checks: &[BoundCheck],
) -> staged_compute::Result<()> {
    if checks.is_empty() {
        return Ok(());
    }
    fn typed<R: super::element::Element>(
        context: &KernelContext<'_>,
        value: &ResidentValue,
        layout: &Layout,
        checks: &[BoundCheck],
    ) -> staged_compute::Result<()> {
        let values = value.storage.read::<R>(context)?;
        for check in checks {
            for entry in 0..values.len() {
                if layout.entry_is_within(entry, &check.region)
                    && !values.get(entry).satisfies(&check.bounds)
                {
                    return Err(failure(Error::new(
                        ErrorKind::Domain,
                        format!(
                            "update violates a retained alias's integer lifetime bounds at logical ordinal {}",
                            entry + 1
                        ),
                    )));
                }
            }
        }
        Ok(())
    }
    macro_rules! dispatch { ($($kind:ty),*) => { $(if value.metadata.representation == std::any::type_name::<$kind>() { return typed::<$kind>(context,value,layout,checks); })* }; }
    dispatch!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
    Err(failure(Error::new(
        ErrorKind::Domain,
        "integer alias constraint has a noninteger representation",
    )))
}
