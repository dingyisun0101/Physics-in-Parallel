use super::{
    element::Element,
    layout::Layout,
    plan::{Instruction, InstructionKind},
};
use crate::{Result, scalar::IntegerBounds};
use std::sync::{Arc, OnceLock};

/// One statically specialized instruction with all names and strides resolved.
pub(super) struct CompiledInstruction<R: Element> {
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
        values: Arc<Vec<R>>,
        facts: OnceLock<Result<Option<R::Bounds>>>,
    },
    /// Exactly ordered native elementwise addition.
    Addition(usize, usize),
    /// Metadata-only alias of one preceding allocation.
    View(usize),
}

impl<R: Element> CompiledKind<R> {
    /// Counts repeated operands separately, including addition of an object to itself.
    pub(super) fn dependencies(&self) -> [Option<usize>; 2] {
        match self {
            Self::Addition(left, right) => [Some(*left), Some(*right)],
            Self::View(source) => [Some(*source), None],
            _ => [None, None],
        }
    }
}

impl<R: Element> Program<R> {
    /// Specializes metadata and shares only immutable input; never fills arrays.
    pub(super) fn compile(instructions: &[Instruction]) -> Result<Self> {
        let mut compiled: Vec<CompiledInstruction<R>> = Vec::with_capacity(instructions.len());
        let mut last_use = vec![None; instructions.len()];
        for (index, instruction) in instructions.iter().enumerate() {
            let mut layout = Arc::new(Layout::dense(&instruction.axes));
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
                    values: source.shared_values::<R>()?,
                    facts: OnceLock::new(),
                },
                InstructionKind::Addition(left, right) => CompiledKind::Addition(*left, *right),
                InstructionKind::View(source, selection) => {
                    layout = Arc::new(
                        compiled[*source]
                            .layout
                            .selected(&instructions[*source].axes, selection),
                    );
                    CompiledKind::View(*source)
                }
            };
            for dependency in kind.dependencies().into_iter().flatten() {
                last_use[dependency] = Some(index);
            }
            compiled.push(CompiledInstruction {
                layout,
                kind,
                integer_bounds: instruction.integer_bounds,
            });
        }
        let mut release_after = vec![Vec::new(); instructions.len()];
        for (source, last) in last_use.into_iter().enumerate() {
            if let Some(last) = last {
                release_after[last].push(source);
            }
        }
        Ok(Self {
            instructions: compiled,
            release_after,
        })
    }
}
