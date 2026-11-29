//! Mathematical field definitions and simultaneous prepared CPU updates.

use core::fmt;
use core::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::math::tensor::rank_n::errors::checked_num_elements;
use crate::math::{Backend, Scalar, ScalarCastError, Tensor, TensorError};

use super::Number;
use super::expression::{Evaluate, Field, IntoExpression, Node, PreparedNode};
use super::representation::{ComplexDomain, Count, Domain, Integer, Profile, Real, Representation};

static NEXT_MODEL: AtomicU64 = AtomicU64::new(1);
static NEXT_FIELD: AtomicU64 = AtomicU64::new(1);

/// Construction, binding, or observation failure before a numerical update.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelError {
    /// A field handle belongs to another mathematical model.
    ForeignField,
    /// A field handle does not exist in this prepared state.
    UnknownField,
    /// Field names must be nonempty and unique across domains.
    InvalidName(String),
    /// Simultaneous updates may write each field at most once.
    DuplicateWrite,
    /// Field expressions require identical logical shapes.
    ExpressionShape {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    /// An input has a different mathematical domain, e.g. a fractional count.
    InvalidDomain(&'static str),
    /// Shape, value-count or indexing validation failed.
    Tensor(TensorError),
    /// A setup number cannot be represented by the selected profile.
    Cast(ScalarCastError),
}

impl From<TensorError> for ModelError {
    fn from(value: TensorError) -> Self {
        Self::Tensor(value)
    }
}
impl From<ScalarCastError> for ModelError {
    fn from(value: ScalarCastError) -> Self {
        Self::Cast(value)
    }
}
impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ForeignField => f.write_str("field belongs to another model"),
            Self::UnknownField => f.write_str("unknown model field"),
            Self::InvalidName(name) => {
                write!(f, "field name must be nonempty and unique: {name:?}")
            }
            Self::DuplicateWrite => f.write_str("simultaneous update writes a field twice"),
            Self::ExpressionShape { expected, actual } => {
                write!(f, "expression shape {actual:?} does not match {expected:?}")
            }
            Self::InvalidDomain(domain) => {
                write!(f, "number does not belong to mathematical domain {domain}")
            }
            Self::Tensor(error) => error.fmt(f),
            Self::Cast(error) => error.fmt(f),
        }
    }
}
impl std::error::Error for ModelError {}

/// Domain-independent field construction metadata, never used in element loops.
#[derive(Clone, Debug)]
pub(crate) struct Definition {
    identity: u64,
    kind: u8,
    index: usize,
    name: String,
    shape: Vec<usize>,
    values: Vec<Number>,
}

/// A sequence without numerical updates, useful for immutable prepared inputs.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoUpdates;

/// A statically composed assignment sequence, inferred from `Model::evolve`.
#[derive(Clone, Debug)]
pub struct Updates<P, D, E> {
    previous: P,
    target: Field<D>,
    expression: E,
}

/// Mathematical fields and statically expressed simultaneous updates.
#[derive(Clone, Debug)]
pub struct Model<P = NoUpdates> {
    id: u64,
    definitions: Vec<Definition>,
    counts: [usize; 4],
    program: P,
}

impl Default for Model {
    fn default() -> Self {
        Self::new()
    }
}
impl Model {
    /// Starts a mathematical model, without selecting machine representations.
    pub fn new() -> Self {
        Self {
            id: NEXT_MODEL.fetch_add(1, Ordering::Relaxed),
            definitions: Vec::new(),
            counts: [0; 4],
            program: NoUpdates,
        }
    }
}

impl<P> Model<P> {
    /// Defines a real field; input values bind to the selected real representation.
    pub fn field<N: Into<Number>>(
        &mut self,
        name: impl Into<String>,
        shape: &[usize],
        values: impl IntoIterator<Item = N>,
    ) -> Result<Field, ModelError> {
        self.define::<Real, N>(name.into(), shape, values)
    }
    /// Defines a mathematical signed integer field, without selecting a width.
    pub fn integers<N: Into<Number>>(
        &mut self,
        name: impl Into<String>,
        shape: &[usize],
        values: impl IntoIterator<Item = N>,
    ) -> Result<Field<Integer>, ModelError> {
        self.define::<Integer, N>(name.into(), shape, values)
    }
    /// Defines mathematical nonnegative counts, without selecting a width.
    pub fn counts<N: Into<Number>>(
        &mut self,
        name: impl Into<String>,
        shape: &[usize],
        values: impl IntoIterator<Item = N>,
    ) -> Result<Field<Count>, ModelError> {
        self.define::<Count, N>(name.into(), shape, values)
    }

    /// Defines a mathematical complex field with components selected at preparation.
    pub fn complex<N: Into<Number>>(
        &mut self,
        name: impl Into<String>,
        shape: &[usize],
        values: impl IntoIterator<Item = N>,
    ) -> Result<Field<ComplexDomain>, ModelError> {
        self.define::<ComplexDomain, N>(name.into(), shape, values)
    }

    fn define<D: Tag, N: Into<Number>>(
        &mut self,
        name: String,
        shape: &[usize],
        values: impl IntoIterator<Item = N>,
    ) -> Result<Field<D>, ModelError> {
        if name.is_empty() || self.definitions.iter().any(|field| field.name == name) {
            return Err(ModelError::InvalidName(name));
        }
        let expected = checked_num_elements(shape)?;
        let values: Vec<Number> = values.into_iter().map(Into::into).collect();
        if values.len() != expected {
            return Err(TensorError::DataLengthMismatch {
                expected,
                actual: values.len(),
            }
            .into());
        }
        for &value in &values {
            D::validate(value)?;
        }
        let index = self.counts[D::KIND as usize];
        let identity = NEXT_FIELD.fetch_add(1, Ordering::Relaxed);
        self.counts[D::KIND as usize] += 1;
        self.definitions.push(Definition {
            identity,
            kind: D::KIND,
            index,
            name,
            shape: shape.to_vec(),
            values,
        });
        Ok(Field {
            owner: self.id,
            identity,
            index,
            domain: PhantomData,
        })
    }

    /// Adds a simultaneous assignment. All expressions read the previous state.
    pub fn evolve<D, E: IntoExpression>(
        self,
        target: Field<D>,
        expression: E,
    ) -> Model<Updates<P, D, E::Node>> {
        Model {
            id: self.id,
            definitions: self.definitions,
            counts: self.counts,
            program: Updates {
                previous: self.program,
                target,
                expression: expression.expression().0,
            },
        }
    }

    /// Prepares the default f64/i64/u64 CPU specialization.
    #[allow(private_bounds)] // The static execution contract is inferred and intentionally internal.
    pub fn prepare(self) -> Result<Prepared<Representation, P>, ModelError>
    where
        P: Program<Representation>,
    {
        self.prepare_with(Representation::F64)
    }

    /// Binds numeric representations once and validates every assignment.
    #[allow(private_bounds)] // Users select a profile value, not execution-trait implementations.
    pub fn prepare_with<R: Profile>(self, _: R) -> Result<Prepared<R, P>, ModelError>
    where
        P: Program<R>,
    {
        let current = State::from_definitions(&self.definitions)?;
        let mut writes = Vec::new();
        let program = self.program.compile(&current, self.id, &mut writes)?;
        let next = State::destinations(&self.definitions, &writes)?;
        Ok(Prepared::<R, P> {
            id: self.id,
            current,
            next,
            program,
            steps: 0,
        })
    }
}

/// A concrete prepared field and its unchanged logical metadata.
pub(crate) struct StateField<T: Scalar> {
    pub(crate) identity: u64,
    pub(crate) values: Tensor<T>,
}

/// Homogeneous primitive arrays after binding; no per-element numeric tags.
pub(crate) struct State<R: Profile> {
    reals: Vec<StateField<R::Real>>,
    integers: Vec<StateField<R::Integer>>,
    counts: Vec<StateField<R::Count>>,
    complex: Vec<StateField<R::Complex>>,
}

/// Internal domain metadata and validation, used only during construction/binding.
pub(crate) trait Tag {
    const KIND: u8;
    fn validate(value: Number) -> Result<(), ModelError>;
}
impl Tag for Real {
    const KIND: u8 = 0;
    fn validate(value: Number) -> Result<(), ModelError> {
        if value.is_real() {
            Ok(())
        } else {
            Err(ModelError::InvalidDomain("real"))
        }
    }
}
impl Tag for Integer {
    const KIND: u8 = 1;
    fn validate(value: Number) -> Result<(), ModelError> {
        if value.is_integer() {
            Ok(())
        } else {
            Err(ModelError::InvalidDomain("integer"))
        }
    }
}
impl Tag for Count {
    const KIND: u8 = 2;
    fn validate(value: Number) -> Result<(), ModelError> {
        if value.is_count() {
            Ok(())
        } else {
            Err(ModelError::InvalidDomain("count"))
        }
    }
}
impl Tag for ComplexDomain {
    const KIND: u8 = 3;
    fn validate(_: Number) -> Result<(), ModelError> {
        Ok(())
    }
}

/// Statically maps a mathematical domain to its homogeneous storage bank.
pub(crate) trait DomainStorage<R: Profile>: Domain<R> + Tag {
    fn fields(state: &State<R>) -> &[StateField<Self::Element>];
    fn fields_mut(state: &mut State<R>) -> &mut [StateField<Self::Element>];
    fn validate_number(value: Number) -> Result<(), ModelError> {
        Self::validate(value)
    }
}
macro_rules! domain_storage {
    ($domain:ty, $member:ident) => {
        impl<R: Profile> DomainStorage<R> for $domain {
            fn fields(state: &State<R>) -> &[StateField<Self::Element>] {
                &state.$member
            }
            fn fields_mut(state: &mut State<R>) -> &mut [StateField<Self::Element>] {
                &mut state.$member
            }
        }
    };
}
domain_storage!(Real, reals);
domain_storage!(Integer, integers);
domain_storage!(Count, counts);
domain_storage!(ComplexDomain, complex);

impl<R: Profile> State<R> {
    fn from_definitions(definitions: &[Definition]) -> Result<Self, ModelError> {
        let mut state = Self {
            reals: Vec::new(),
            integers: Vec::new(),
            counts: Vec::new(),
            complex: Vec::new(),
        };
        for field in definitions {
            match field.kind {
                0 => state.reals.push(bind_field(field)?),
                1 => state.integers.push(bind_field(field)?),
                2 => state.counts.push(bind_field(field)?),
                3 => state.complex.push(bind_field(field)?),
                _ => unreachable!("validated mathematical domain"),
            }
        }
        Ok(state)
    }

    fn destinations(
        definitions: &[Definition],
        writes: &[(u8, usize)],
    ) -> Result<Self, ModelError> {
        let mut state = Self {
            reals: Vec::new(),
            integers: Vec::new(),
            counts: Vec::new(),
            complex: Vec::new(),
        };
        for field in definitions {
            let shape = if writes.contains(&(field.kind, field.index)) {
                field.shape.as_slice()
            } else {
                &[1]
            };
            match field.kind {
                0 => state.reals.push(StateField {
                    identity: field.identity,
                    values: Tensor::zeros(shape, Backend::Dense)?,
                }),
                1 => state.integers.push(StateField {
                    identity: field.identity,
                    values: Tensor::zeros(shape, Backend::Dense)?,
                }),
                2 => state.counts.push(StateField {
                    identity: field.identity,
                    values: Tensor::zeros(shape, Backend::Dense)?,
                }),
                3 => state.complex.push(StateField {
                    identity: field.identity,
                    values: Tensor::zeros(shape, Backend::Dense)?,
                }),
                _ => unreachable!("validated mathematical domain"),
            }
        }
        Ok(state)
    }
}

fn bind_field<T: Scalar>(field: &Definition) -> Result<StateField<T>, ModelError> {
    let values = field
        .values
        .iter()
        .map(|value| value.bind())
        .collect::<Result<Vec<T>, _>>()?;
    Ok(StateField {
        identity: field.identity,
        values: Tensor::from_values(&field.shape, Backend::Dense, values)?,
    })
}

/// Internal static program contract. Its recursion disappears into concrete calls.
pub(crate) trait Program<R: Profile> {
    type Compiled: CompiledProgram<R>;
    fn compile(
        &self,
        state: &State<R>,
        owner: u64,
        writes: &mut Vec<(u8, usize)>,
    ) -> Result<Self::Compiled, ModelError>;
}

/// Execution contract contains no construction-time conversion or shape validation.
pub(crate) trait CompiledProgram<R: Profile> {
    fn execute(&self, state: &State<R>, next: &mut State<R>);
    fn commit(&self, state: &mut State<R>, next: &mut State<R>);
}
impl<R: Profile> Program<R> for NoUpdates {
    type Compiled = Self;
    fn compile(&self, _: &State<R>, _: u64, _: &mut Vec<(u8, usize)>) -> Result<Self, ModelError> {
        Ok(*self)
    }
}
impl<R: Profile> CompiledProgram<R> for NoUpdates {
    fn execute(&self, _: &State<R>, _: &mut State<R>) {}
    fn commit(&self, _: &mut State<R>, _: &mut State<R>) {}
}
impl<R, P, D, E> Program<R> for Updates<P, D, E>
where
    R: Profile,
    P: Program<R>,
    D: DomainStorage<R>,
    E: Node<R, D>,
{
    type Compiled = Updates<P::Compiled, D, E::Prepared>;
    fn compile(
        &self,
        state: &State<R>,
        owner: u64,
        writes: &mut Vec<(u8, usize)>,
    ) -> Result<Self::Compiled, ModelError> {
        let previous = self.previous.compile(state, owner, writes)?;
        if self.target.owner != owner {
            return Err(ModelError::ForeignField);
        }
        let field = D::fields(state)
            .get(self.target.index)
            .ok_or(ModelError::UnknownField)?;
        if field.identity != self.target.identity {
            return Err(ModelError::ForeignField);
        }
        if writes.contains(&(D::KIND, self.target.index)) {
            return Err(ModelError::DuplicateWrite);
        }
        writes.push((D::KIND, self.target.index));
        let expression = self
            .expression
            .prepare(state, owner, field.values.shape())?;
        Ok(Updates {
            previous,
            target: self.target,
            expression,
        })
    }
}
impl<R, P, D, E> CompiledProgram<R> for Updates<P, D, E>
where
    R: Profile,
    P: CompiledProgram<R>,
    D: DomainStorage<R>,
    E: PreparedNode<R, D>,
{
    fn execute(&self, state: &State<R>, next: &mut State<R>) {
        self.previous.execute(state, next);
        let output = &mut D::fields_mut(next)[self.target.index].values;
        let kernel = self.expression.bind(state);
        kernel.write(
            output
                .dense_values_mut()
                .expect("prepared dense destination"),
        );
    }
    fn commit(&self, state: &mut State<R>, next: &mut State<R>) {
        self.previous.commit(state, next);
        core::mem::swap(
            &mut D::fields_mut(state)[self.target.index].values,
            &mut D::fields_mut(next)[self.target.index].values,
        );
    }
}

/// A CPU specialization with primitive storage and reusable update destinations.
#[allow(private_bounds)] // The inferred source program selects an internal compiled type.
pub struct Prepared<R: Profile, P: Program<R>> {
    id: u64,
    current: State<R>,
    next: State<R>,
    program: P::Compiled,
    steps: u64,
}

#[allow(private_bounds)] // The concrete program is inferred from mathematical assignments.
impl<R: Profile, P: Program<R>> Prepared<R, P> {
    /// Executes complete simultaneous updates, with no model-construction allocation.
    pub fn advance(&mut self, steps: usize) {
        for _ in 0..steps {
            self.program.execute(&self.current, &mut self.next);
            self.program.commit(&mut self.current, &mut self.next);
            self.steps = self.steps.wrapping_add(1);
        }
    }

    /// Number of completed updates, independent of observation frequency.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Borrows a concrete PiP tensor with its inferred prepared representation.
    #[allow(private_bounds)] // Public domain bindings determine the public return type.
    pub fn field<D: DomainStorage<R>>(
        &self,
        field: Field<D>,
    ) -> Result<&Tensor<D::Element>, ModelError> {
        if field.owner != self.id {
            return Err(ModelError::ForeignField);
        }
        let stored = D::fields(&self.current)
            .get(field.index)
            .ok_or(ModelError::UnknownField)?;
        if stored.identity != field.identity {
            return Err(ModelError::ForeignField);
        }
        Ok(&stored.values)
    }
}
