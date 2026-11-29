//! The only bridge from model expressions to CPU plans and primitive buffers.
use super::expression::{Binary, Constant};
use super::lattice::Laplacian;
use super::model::{Definition, Model, NoUpdates, Updates};
use super::representation::Role;
use super::{
    ComplexDomain, Count, Field, Formulation, Integer, ModelError, Prepared, Profile, Real, sealed,
};
use crate::execution::{self, Bank, State};
use crate::math::{Backend, Tensor, checked_num_elements};
use crate::plan;
use crate::space::stencil::BindError;
use core::marker::PhantomData;
use num_traits::Zero;

struct Metadata<'a> {
    owner: u64,
    definitions: &'a [Definition],
}
impl Metadata<'_> {
    fn field<D: Role>(&self, handle: Field<D>) -> Result<&Definition, ModelError> {
        if handle.key.owner != self.owner {
            return Err(ModelError::ForeignField);
        }
        let field = self
            .definitions
            .iter()
            .find(|d| d.kind == D::KIND && d.index == handle.key.index)
            .ok_or(ModelError::UnknownField)?;
        if field.identity != handle.key.identity {
            return Err(ModelError::ForeignField);
        }
        Ok(field)
    }
    fn check<D: Role>(&self, handle: Field<D>, shape: &[usize]) -> Result<(), ModelError> {
        let field = self.field(handle)?;
        if field.shape != shape {
            return Err(ModelError::ExpressionShape {
                expected: shape.to_vec(),
                actual: field.shape.clone(),
            });
        }
        Ok(())
    }
}

trait CompileNode<D: Role>: Clone {
    const POINTWISE: bool;
    type Output<R: Profile>: execution::Node<R, D>;
    fn compile<R: Profile>(
        &self,
        metadata: &Metadata<'_>,
        shape: &[usize],
    ) -> Result<Self::Output<R>, ModelError>;
}
impl<D: Role + Bank> CompileNode<D> for Field<D> {
    const POINTWISE: bool = true;
    type Output<R: Profile> = plan::Read<D>;
    fn compile<R: Profile>(
        &self,
        metadata: &Metadata<'_>,
        shape: &[usize],
    ) -> Result<Self::Output<R>, ModelError> {
        metadata.check(*self, shape)?;
        Ok(plan::Read {
            index: self.key.index,
            domain: PhantomData,
        })
    }
}
impl<D: Role> CompileNode<D> for Constant {
    const POINTWISE: bool = true;
    type Output<R: Profile> = plan::Constant<D::Element<R>>;
    fn compile<R: Profile>(
        &self,
        _: &Metadata<'_>,
        _: &[usize],
    ) -> Result<Self::Output<R>, ModelError> {
        D::validate(self.0)?;
        Ok(plan::Constant(self.0.try_cast()?))
    }
}
impl<D, L, U, O> CompileNode<D> for Binary<L, U, O>
where
    D: Role,
    L: CompileNode<D>,
    U: CompileNode<D>,
    O: plan::Operation,
{
    const POINTWISE: bool = L::POINTWISE && U::POINTWISE;
    type Output<R: Profile> = plan::Binary<L::Output<R>, U::Output<R>, O, D::Element<R>>;
    fn compile<R: Profile>(
        &self,
        metadata: &Metadata<'_>,
        shape: &[usize],
    ) -> Result<Self::Output<R>, ModelError> {
        let left = self.0.compile::<R>(metadata, shape)?;
        let right = self.1.compile::<R>(metadata, shape)?;
        let scratch = if !L::POINTWISE && !U::POINTWISE {
            Some(vec![D::Element::<R>::zero(); checked_num_elements(shape)?])
        } else {
            None
        };
        Ok(plan::Binary {
            left,
            right,
            scratch,
            operation: PhantomData,
        })
    }
}
impl CompileNode<Real> for Laplacian {
    const POINTWISE: bool = false;
    type Output<R: Profile> = plan::Stencil<R::Real>;
    fn compile<R: Profile>(
        &self,
        metadata: &Metadata<'_>,
        shape: &[usize],
    ) -> Result<Self::Output<R>, ModelError> {
        metadata.check(self.field, shape)?;
        if self.geometry.shape() != shape {
            return Err(ModelError::ExpressionShape {
                expected: shape.to_vec(),
                actual: self.geometry.shape().to_vec(),
            });
        }
        let operator = self
            .geometry
            .prepare_laplacian()
            .map_err(|error| match error {
                BindError::Cast(error) => ModelError::Cast(error),
                BindError::InvalidCoefficient => {
                    ModelError::InvalidDomain("positive finite prepared lattice coefficient")
                }
            })?;
        Ok(plan::Stencil {
            input: self.field.key.index,
            operator,
        })
    }
}

trait Compile: Clone {
    type Output<R: Profile>: execution::Program<R>;
    fn compile<R: Profile>(
        &self,
        metadata: &Metadata<'_>,
        writes: &mut Vec<(u8, usize)>,
    ) -> Result<Self::Output<R>, ModelError>;
}
impl Compile for NoUpdates {
    type Output<R: Profile> = plan::Empty;
    fn compile<R: Profile>(
        &self,
        _: &Metadata<'_>,
        _: &mut Vec<(u8, usize)>,
    ) -> Result<Self::Output<R>, ModelError> {
        Ok(plan::Empty)
    }
}
impl<P, D, E> Compile for Updates<P, D, E>
where
    P: Compile,
    D: Role + Bank,
    E: CompileNode<D>,
{
    type Output<R: Profile> = plan::Assign<P::Output<R>, D, E::Output<R>>;
    fn compile<R: Profile>(
        &self,
        metadata: &Metadata<'_>,
        writes: &mut Vec<(u8, usize)>,
    ) -> Result<Self::Output<R>, ModelError> {
        let previous = self.previous.compile::<R>(metadata, writes)?;
        let field = metadata.field(self.target)?;
        let key = (D::KIND, self.target.key.index);
        if writes.contains(&key) {
            return Err(ModelError::DuplicateWrite);
        }
        writes.push(key);
        Ok(plan::Assign {
            previous,
            target: self.target.key.index,
            expression: self.expression.compile::<R>(metadata, &field.shape)?,
            domain: PhantomData,
        })
    }
}

impl<P: Compile> sealed::Formulation for Model<P> {}
impl<P: Compile> Formulation for Model<P> {
    fn prepare_with<R: Profile>(
        self,
        _: R,
    ) -> Result<impl Prepared<Representation = R>, ModelError> {
        let metadata = Metadata {
            owner: self.id,
            definitions: &self.definitions,
        };
        let mut writes = Vec::new();
        let program = self.program.compile::<R>(&metadata, &mut writes)?;
        let mut current = State::<R>::new();
        let mut next = State::<R>::new();
        for field in &self.definitions {
            let shape = if writes.contains(&(field.kind, field.index)) {
                field.shape.as_slice()
            } else {
                &[1]
            };
            match field.kind {
                0 => bind::<R, Real>(&mut current, &mut next, field, shape)?,
                1 => bind::<R, Integer>(&mut current, &mut next, field, shape)?,
                2 => bind::<R, Count>(&mut current, &mut next, field, shape)?,
                3 => bind::<R, ComplexDomain>(&mut current, &mut next, field, shape)?,
                _ => unreachable!("validated domain"),
            }
        }
        Ok(execution::Run::new(self.id, current, next, program))
    }
}
fn bind<R: Profile, D: Bank>(
    current: &mut State<R>,
    next: &mut State<R>,
    field: &Definition,
    scratch_shape: &[usize],
) -> Result<(), ModelError> {
    let values = field
        .values
        .iter()
        .map(|v| v.try_cast())
        .collect::<Result<Vec<D::Element<R>>, _>>()?;
    current.push::<D>(
        field.identity,
        Tensor::from_values(&field.shape, Backend::Dense, values)?,
    );
    next.push::<D>(
        field.identity,
        Tensor::zeros(scratch_shape, Backend::Dense)?,
    );
    Ok(())
}
