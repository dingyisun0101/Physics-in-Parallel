//! Finite mathematical-domain constraints, solved before any dtype or value loop.
use super::instruction::{Instruction, InstructionKind};
use crate::{
    Error, ErrorKind, Result,
    domain::{DomainKind, DomainSet},
    object::BindingRelation,
};
use std::collections::VecDeque;

/// A supplied magnitude admits Integer→Integer and every numeric domain→Real.
#[derive(Clone, Copy)]
struct MagnitudeRelation {
    /// Equality component containing the numerical source.
    source: usize,
    /// Equality component containing the supplied destination.
    result: usize,
    /// Global instruction identity used in contextual errors.
    object: usize,
}
impl MagnitudeRelation {
    fn permits(source: DomainKind, result: DomainKind) -> bool {
        matches!(
            (source, result),
            (DomainKind::Integer, DomainKind::Integer | DomainKind::Real)
                | (DomainKind::Real | DomainKind::Complex, DomainKind::Real)
        )
    }
}

/// Resolves alias facts and destination-dependent operations without silent casts.
pub(super) fn solve(
    instructions: &mut [Instruction],
    components: &[Vec<usize>],
    component_for: &[usize],
) -> Result<()> {
    let mut domains = Vec::with_capacity(components.len());
    for (component, members) in components.iter().enumerate() {
        let mut allowed = DomainSet::ALL;
        for &global in members {
            let instruction = &instructions[global];
            allowed = allowed
                .intersection(instruction.domains)
                .and_then(|allowed| allowed.intersection(instruction.domain.admissible()))
                .and_then(|allowed| {
                    if let Some(required) = instruction.required {
                        allowed.intersection(
                            super::resolve::representation_domain(required)?.admissible(),
                        )
                    } else {
                        Ok(allowed)
                    }
                })
                .map_err(|error| {
                    Error::new(
                        error.kind(),
                        format!("component {component}, object {global}: {error}"),
                    )
                })?;
        }
        domains.push(allowed);
    }
    let mut relations = Vec::new();
    #[cfg(feature = "transforms")]
    let mut preferences = Vec::new();
    let mut adjacent = vec![Vec::new(); components.len()];
    for (object, instruction) in instructions.iter().enumerate() {
        #[cfg(feature = "transforms")]
        if let InstructionKind::Primitive(operation, _) = &instruction.kind
            && let BindingRelation::ComponentWidthsPreferResult(domain) = operation.binding()
        {
            preferences.push((component_for[object], domain));
        }
        if let InstructionKind::Primitive(operation, inputs) = &instruction.kind
            && let BindingRelation::Magnitude(operand) = operation.binding()
        {
            let source = inputs.get(operand).ok_or_else(|| {
                Error::new(ErrorKind::Domain, "magnitude names a missing operand")
            })?;
            let relation = MagnitudeRelation {
                source: component_for[*source],
                result: component_for[object],
                object,
            };
            adjacent[relation.source].push(relations.len());
            adjacent[relation.result].push(relations.len());
            relations.push(relation);
        }
    }
    let mut queue: VecDeque<_> = (0..relations.len()).collect();
    let mut queued = vec![true; relations.len()];
    propagate(
        &mut domains,
        &relations,
        &adjacent,
        &mut queue,
        &mut queued,
        false,
    )?;
    // Only after hard constraints have converged, preserve an Integer source's
    // domain when a polymorphic supplied destination has no contrary requirement.
    for (index, pending) in queued.iter_mut().enumerate() {
        queue.push_back(index);
        *pending = true;
    }
    propagate(
        &mut domains,
        &relations,
        &adjacent,
        &mut queue,
        &mut queued,
        true,
    )?;
    // Intrinsic operation defaults apply after alias and destination facts.
    // They do not authorize a cast or override an explicit mathematical requirement.
    #[cfg(feature = "transforms")]
    for (component, preferred) in preferences {
        if domains[component].contains(preferred) {
            domains[component] = preferred.admissible();
            for &edge in &adjacent[component] {
                if !queued[edge] {
                    queued[edge] = true;
                    queue.push_back(edge);
                }
            }
            propagate(
                &mut domains,
                &relations,
                &adjacent,
                &mut queue,
                &mut queued,
                true,
            )?;
        }
    }
    for component in 0..domains.len() {
        domains[component] = domains[component].resolve().admissible();
        for &edge in &adjacent[component] {
            if !queued[edge] {
                queued[edge] = true;
                queue.push_back(edge);
            }
        }
        propagate(
            &mut domains,
            &relations,
            &adjacent,
            &mut queue,
            &mut queued,
            true,
        )?;
    }
    for (component, members) in components.iter().enumerate() {
        for &global in members {
            instructions[global].domain = domains[component].resolve();
        }
    }
    Ok(())
}

/// Each event removes at least one of four possibilities, so work is graph-linear.
fn propagate(
    domains: &mut [DomainSet],
    relations: &[MagnitudeRelation],
    adjacent: &[Vec<usize>],
    queue: &mut VecDeque<usize>,
    queued: &mut [bool],
    preserve_integer: bool,
) -> Result<()> {
    while let Some(index) = queue.pop_front() {
        queued[index] = false;
        let relation = relations[index];
        let source = domains[relation.source];
        let result = domains[relation.result];
        let narrowed_source = source.retain(|candidate| {
            if relation.source == relation.result {
                MagnitudeRelation::permits(candidate, candidate)
            } else {
                result.any(|target| MagnitudeRelation::permits(candidate, target))
            }
        });
        let narrowed_result = result.retain(|candidate| {
            if relation.source == relation.result {
                MagnitudeRelation::permits(candidate, candidate)
            } else {
                source.any(|input| MagnitudeRelation::permits(input, candidate))
            }
        });
        let (narrowed_source, mut narrowed_result) = narrowed_source.and_then(|source| narrowed_result.map(|result| (source, result))).map_err(|error| {
            Error::new(error.kind(), format!("object {}: supplied magnitude requires Integer→Integer or numeric→Real: {error}", relation.object))
        })?;
        if preserve_integer
            && narrowed_source.singleton() == Some(DomainKind::Integer)
            && narrowed_result.contains(DomainKind::Integer)
        {
            narrowed_result = DomainKind::Integer.admissible();
        }
        for (component, narrowed) in [
            (relation.source, narrowed_source),
            (relation.result, narrowed_result),
        ] {
            if domains[component] != narrowed {
                domains[component] = domains[component].intersection(narrowed)?;
                for &edge in &adjacent[component] {
                    if !queued[edge] {
                        queued[edge] = true;
                        queue.push_back(edge);
                    }
                }
            }
        }
    }
    Ok(())
}
