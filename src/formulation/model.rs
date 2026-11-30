//! Mathematical definitions: no storage binding, numerical kernels or execution.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::math::{TensorError, checked_num_elements};

use super::Number;
use super::expression::IntoExpression;
use super::field::Key;
use super::representation::{ComplexDomain, Count, Integer, Profile, Real, Representation, Role};
use super::{Field, Formulation, ModelError, Prepared};

static NEXT_MODEL: AtomicU64 = AtomicU64::new(1);
static NEXT_FIELD: AtomicU64 = AtomicU64::new(1);

/// Domain-independent field construction metadata, never used in element loops.
#[derive(Clone, Debug)]
pub(super) struct Definition {
    pub(super) identity: u64,
    pub(super) kind: u8,
    pub(super) index: usize,
    pub(super) name: String,
    pub(super) shape: Vec<usize>,
    pub(super) values: Vec<Number>,
}

/// A sequence without numerical updates, useful for immutable prepared inputs.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoUpdates;

/// A statically composed assignment sequence, inferred from `Model::evolve`.
#[derive(Clone, Debug)]
pub struct Updates<P, D, E> {
    pub(super) previous: P,
    pub(super) target: Field<D>,
    pub(super) expression: E,
}

/// Mathematical fields and statically expressed simultaneous updates.
#[derive(Clone, Debug)]
pub struct Model<P = NoUpdates> {
    pub(super) id: u64,
    pub(super) definitions: Vec<Definition>,
    counts: [usize; 4],
    pub(super) program: P,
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

    fn define<D: Role, N: Into<Number>>(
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
        Ok(Field::new(Key {
            owner: self.id,
            identity,
            index,
        }))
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

    /// Prepares CPU execution with f32 reals, i64 integers and u64 counts.
    pub fn prepare(self) -> Result<impl Prepared<Representation = Representation>, ModelError>
    where
        Self: Formulation,
    {
        Formulation::prepare(self)
    }

    /// Chooses numeric representations once, before executing the model.
    pub fn prepare_with<R: Profile>(
        self,
        representation: R,
    ) -> Result<impl Prepared<Representation = R>, ModelError>
    where
        Self: Formulation,
    {
        Formulation::prepare_with(self, representation)
    }
}
