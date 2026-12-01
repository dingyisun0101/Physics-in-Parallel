use super::{
    element::Element,
    instruction::{Instruction, InstructionKind},
    layout::Layout,
};
use crate::{Result, scalar::IntegerBounds};
use std::sync::{Arc, OnceLock};

/// One statically specialized instruction with all names and strides resolved.
pub(super) struct CompiledInstruction<R: Element> {
    /// Stable global ordinal used by error diagnostics across components.
    pub(super) object: usize,
    /// Logical labels retained for failure diagnostics, never traversed on success.
    pub(super) axes: Arc<[crate::domain::Axis]>,
    /// Native address mapping prepared independently of numerical contents.
    pub(super) layout: Arc<Layout>,
    /// Numerical meaning with matching source representations already checked.
    pub(super) kind: CompiledKind<R>,
    /// Lifetime requirement checked during filling, not an unchecked assertion.
    pub(super) integer_bounds: Option<IntegerBounds>,
}

/// Immutable typed program; preparation fixes R for every launch of this plan.
pub(super) struct Program<R: Element> {
    /// Dependencies precede their consumers and are evaluated only once.
    pub(super) instructions: Vec<CompiledInstruction<R>>,
    /// Precomputed last-use releases need no per-launch reference-count work list.
    pub(super) release_after: Vec<Vec<usize>>,
    /// Requested results are retained even when they have later consumers.
    pub(super) roots: Vec<usize>,
}

/// Backend-independent typed meanings; no runtime representation tag enters a loop.
pub(super) enum CompiledKind<R: Element> {
    /// Lexical input is parsed directly into R only on first initialization.
    Constant {
        token: Arc<str>,
        value: OnceLock<Result<R>>,
    },
    /// Immutable typed source and its cached validation/range facts.
    Native {
        values: crate::initialization::BoundSource<R>,
        facts: OnceLock<Result<Option<R::Bounds>>>,
    },
    /// Exactly ordered native elementwise addition.
    Addition(usize, usize),
    /// Repeats a single scalar value into an independent destination.
    Broadcast(usize),
    /// Full reduction with fixed accumulation representation.
    #[cfg(feature = "tensor")]
    Sum(usize),
    /// Metadata-only alias of one preceding allocation.
    #[cfg(feature = "tensor")]
    View(usize),
}

impl<R: Element> CompiledKind<R> {
    /// Counts repeated operands separately, including addition of an object to itself.
    pub(super) fn dependencies(&self) -> [Option<usize>; 2] {
        match self {
            Self::Addition(left, right) => [Some(*left), Some(*right)],
            #[cfg(feature = "tensor")]
            Self::View(source) | Self::Sum(source) => [Some(*source), None],
            Self::Broadcast(source) => [Some(*source), None],
            _ => [None, None],
        }
    }
}

impl<R: Element> Program<R> {
    /// Specializes metadata and shares only immutable input; never fills arrays.
    pub(super) fn compile(instructions: &[Instruction]) -> Result<Self> {
        Self::compile_roots(instructions, &[instructions.len() - 1])
    }
    pub(super) fn compile_roots(instructions: &[Instruction], roots: &[usize]) -> Result<Self> {
        let mut retained = vec![false; instructions.len()];
        for root in roots {
            let retained = retained.get_mut(*root).ok_or_else(|| {
                crate::Error::new(
                    crate::ErrorKind::Execution,
                    "requested output is outside the compiled mathematical program",
                )
            })?;
            *retained = true;
        }
        let mut compiled: Vec<CompiledInstruction<R>> = Vec::with_capacity(instructions.len());
        let mut last_use = vec![None; instructions.len()];
        for (index, instruction) in instructions.iter().enumerate() {
            let layout = match &instruction.kind {
                #[cfg(feature = "tensor")]
                InstructionKind::View(source, selection) => Arc::new(
                    compiled[*source]
                        .layout
                        .selected(&instructions[*source].axes, selection),
                ),
                _ => Arc::new(Layout::dense(&instruction.axes)),
            };
            let kind = match &instruction.kind {
                InstructionKind::Constant(token) => CompiledKind::Constant {
                    token: Arc::from(
                        token
                            .chars()
                            .filter(|character| {
                                !character.is_ascii_whitespace() && *character != '_'
                            })
                            .collect::<String>(),
                    ),
                    value: OnceLock::new(),
                },
                InstructionKind::Native(source) => CompiledKind::Native {
                    values: crate::initialization::BoundSource::new(source.clone())?,
                    facts: OnceLock::new(),
                },
                InstructionKind::Primitive(_, _) => {
                    return Err(crate::Error::new(
                        crate::ErrorKind::Execution,
                        "mathematical primitive requires the heterogeneous compiler",
                    ));
                }
                InstructionKind::Addition(left, right) => CompiledKind::Addition(*left, *right),
                InstructionKind::Broadcast(source) => {
                    if !instructions[*source].axes.is_empty() {
                        return Err(crate::Error::new(
                            crate::ErrorKind::Indices,
                            "constant initialization requires a scalar source",
                        ));
                    }
                    CompiledKind::Broadcast(*source)
                }
                #[cfg(feature = "tensor")]
                InstructionKind::Sum(source) => CompiledKind::Sum(*source),
                #[cfg(feature = "tensor")]
                InstructionKind::View(source, _) => CompiledKind::View(*source),
            };
            for dependency in kind.dependencies().into_iter().flatten() {
                last_use[dependency] = Some(index);
            }
            compiled.push(CompiledInstruction {
                object: instruction.object,
                axes: Arc::clone(&instruction.axes),
                layout,
                kind,
                integer_bounds: instruction.integer_bounds,
            });
        }
        let mut release_after = vec![Vec::new(); instructions.len()];
        for (source, last) in last_use.into_iter().enumerate() {
            if let Some(last) = last
                && !retained[source]
            {
                release_after[last].push(source);
            }
        }
        Ok(Self {
            instructions: compiled,
            release_after,
            roots: roots.to_vec(),
        })
    }
}
