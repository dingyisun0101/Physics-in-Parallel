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

trait CompileNode<D: Role>: Clone + 'static {
    fn bind_literals<R: Profile>(&mut self) -> Result<(), ModelError> {
        Ok(())
    }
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
    fn bind_literals<R: Profile>(&mut self) -> Result<(), ModelError> {
        use crate::math::Scalar;
        use num_traits::ToPrimitive;
        let value: D::Element<R> = self.0.try_cast()?;
        self.0 = match D::KIND {
            0 => super::Number::Real(value.re().to_f64().expect("real profile")),
            1 => super::Number::Integer(value.re().to_i128().expect("signed profile")),
            2 => super::Number::Count(value.re().to_u128().expect("count profile")),
            3 => super::Number::Complex(crate::math::Complex::new(
                value.re().to_f64().expect("complex profile"),
                value.im().to_f64().expect("complex profile"),
            )),
            _ => unreachable!("sealed mathematical domains"),
        };
        Ok(())
    }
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
    fn bind_literals<R: Profile>(&mut self) -> Result<(), ModelError> {
        self.0.bind_literals::<R>()?;
        self.1.bind_literals::<R>()
    }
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

trait Compile: Clone + 'static {
    fn bind_literals<R: Profile>(&mut self) -> Result<(), ModelError> {
        Ok(())
    }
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
    fn bind_literals<R: Profile>(&mut self) -> Result<(), ModelError> {
        self.previous.bind_literals::<R>()?;
        self.expression.bind_literals::<R>()
    }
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
        prepare::<P, R>(self)
    }
}

struct Computation<P: Compile, R: Profile> {
    definition: Model<P>,
    run: execution::Run<R, P::Output<R>>,
}
fn prepare<P: Compile, R: Profile>(
    mut self_model: Model<P>,
) -> Result<Computation<P, R>, ModelError> {
    let metadata = Metadata {
        owner: self_model.id,
        definitions: &self_model.definitions,
    };
    let mut writes = Vec::new();
    let program = self_model.program.compile::<R>(&metadata, &mut writes)?;
    self_model.program.bind_literals::<R>()?;
    let mut current = State::<R>::new();
    let mut next = State::<R>::new();
    for field in &self_model.definitions {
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
    let run = execution::Run::new(self_model.id, current, next, program);
    // Retain only equations and field metadata. Setup value arrays never
    // remain beside prepared primitive state.
    for field in &mut self_model.definitions {
        field.values = Vec::new();
    }
    Ok(Computation {
        definition: self_model,
        run,
    })
}

impl<P: Compile, R: Profile> sealed::Prepared for Computation<P, R> {}
impl<P: Compile, R: Profile> Prepared for Computation<P, R> {
    type Representation = R;
    fn advance(&mut self, steps: usize) {
        self.run.advance(steps);
    }
    fn steps(&self) -> u64 {
        self.run.steps()
    }
    fn field<D: super::Domain>(
        &self,
        field: Field<D>,
    ) -> Result<&Tensor<D::Element<R>>, ModelError> {
        self.run.field(field)
    }
    fn try_cast<Q: Profile + Default>(
        self,
    ) -> Result<impl Prepared<Representation = Q> + use<P, R, Q>, ModelError> {
        clone_computation::<P, R, Q>(&self)
    }
    fn try_clone_as<Q: Profile + Default>(
        &self,
    ) -> Result<impl Prepared<Representation = Q> + use<P, R, Q>, ModelError> {
        clone_computation::<P, R, Q>(self)
    }
}
fn clone_computation<P: Compile, R: Profile, Q: Profile>(
    source: &Computation<P, R>,
) -> Result<Computation<P, Q>, ModelError> {
    use super::Number;
    use super::field::Key;
    use crate::math::Scalar;
    use num_traits::ToPrimitive;
    let mut definition = source.definition.clone();
    for field in &mut definition.definitions {
        let key = Key {
            owner: definition.id,
            identity: field.identity,
            index: field.index,
        };
        field.values = match field.kind {
            0 => source
                .run
                .field(Field::<Real>::new(key))?
                .values()
                .map(|v| Number::Real(v.to_f64().expect("real profile fits f64")))
                .collect(),
            1 => source
                .run
                .field(Field::<Integer>::new(key))?
                .values()
                .map(|v| Number::Integer(v.to_i128().expect("signed profile fits i128")))
                .collect(),
            2 => source
                .run
                .field(Field::<Count>::new(key))?
                .values()
                .map(|v| Number::Count(v.to_u128().expect("count profile fits u128")))
                .collect(),
            3 => source
                .run
                .field(Field::<ComplexDomain>::new(key))?
                .values()
                .map(|v| {
                    Number::Complex(crate::math::Complex::new(
                        v.re().to_f64().expect("real profile"),
                        v.im().to_f64().expect("real profile"),
                    ))
                })
                .collect(),
            _ => unreachable!("validated domains"),
        };
    }
    let mut converted = prepare::<P, Q>(definition)?;
    converted.run.restore_steps(source.run.steps());
    Ok(converted)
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
