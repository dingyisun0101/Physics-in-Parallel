//! Mathematical seed-based initializers resolve precision and create fresh lanes only at launch.
use super::{
    NativeDistribution, NativeRandomStream, RandomSample, RandomStreamLayout, ResolvedRng,
    RngMethod,
};
use crate::{
    Error, ErrorKind, Result,
    domain::{Axis, Domain, Integer, Real},
    initialization::InitializerRecipe,
    object::{BindingRelation, ObjectDefinition, PreparedPrimitive, Primitive},
    preparation::{
        CapturedObject, KernelElement, kernel_failure as failure, value::ObjectMetadata,
    },
    scalar::{ComplexValue, IntegerBounds, Scalar},
    tensor::Tensor,
};
use std::marker::PhantomData;

/// A pure seed-to-initial-values recipe; every independent launch starts fresh lanes.
/// This is initialization, not persistent mutable stream state. Use an indexed recipe
/// and an authoritative counter for retained stochastic evolution/checkpoint replay.
#[derive(Clone)]
pub struct SeededInitialization<D: Domain> {
    identity: ResolvedRng,
    kind: Kind,
    parameters: Vec<CapturedObject>,
    domain: PhantomData<D>,
}
#[derive(Clone, Copy, Debug)]
enum Kind {
    Uniform,
    Normal,
    Integer,
    Bernoulli,
}
fn recipe<D: Domain>(
    identity: ResolvedRng,
    kind: Kind,
    parameters: Vec<CapturedObject>,
) -> SeededInitialization<D> {
    SeededInitialization {
        identity,
        kind,
        parameters,
        domain: PhantomData,
    }
}
/// Describes native-precision uniform real initialization with no immediate numerical filling.
pub fn seeded_uniform(
    identity: ResolvedRng,
    minimum: Scalar<Real>,
    maximum: Scalar<Real>,
) -> SeededInitialization<Real> {
    recipe(
        identity,
        Kind::Uniform,
        vec![
            CapturedObject::new(minimum.definition),
            CapturedObject::new(maximum.definition),
        ],
    )
}
/// Describes normal real initialization; parameters join the result's single component binding.
pub fn seeded_normal(
    identity: ResolvedRng,
    mean: Scalar<Real>,
    standard_deviation: Scalar<Real>,
) -> SeededInitialization<Real> {
    recipe(
        identity,
        Kind::Normal,
        vec![
            CapturedObject::new(mean.definition),
            CapturedObject::new(standard_deviation.definition),
        ],
    )
}
/// Describes exact inclusive integer uniform initialization over the complete declared interval.
pub fn seeded_uniform_integer(
    identity: ResolvedRng,
    minimum: Scalar<Integer>,
    maximum: Scalar<Integer>,
) -> SeededInitialization<Integer> {
    recipe(
        identity,
        Kind::Integer,
        vec![
            CapturedObject::new(minimum.definition),
            CapturedObject::new(maximum.definition),
        ],
    )
}
/// Describes zero/one initialization into a declared mathematical domain; probability stays Real.
pub fn seeded_bernoulli<D: Domain>(
    identity: ResolvedRng,
    probability: Scalar<Real>,
) -> SeededInitialization<D> {
    recipe(
        identity,
        Kind::Bernoulli,
        vec![CapturedObject::new(probability.definition)],
    )
}
impl<D: Domain> InitializerRecipe<Tensor<D>> for SeededInitialization<D> {
    fn define(self, axes: &[Axis]) -> Result<Tensor<D>> {
        if self.identity.method() == RngMethod::IndexedSplitMix64 {
            return Err(Error::new(
                ErrorKind::Domain,
                "seeded lane initialization requires a stateful method; use an indexed recipe with explicit coordinates",
            ));
        }
        Ok(Tensor::from_definition(ObjectDefinition::primitive(
            axes.to_vec().into(),
            self.parameters,
            SeededPrimitive {
                identity: self.identity,
                kind: self.kind,
                domain: D::NAME,
            },
        )?))
    }
}
impl<D: Domain> InitializerRecipe<Scalar<D>> for SeededInitialization<D> {
    fn define(self, axes: &[Axis]) -> Result<Scalar<D>> {
        let tensor: Tensor<D> = InitializerRecipe::define(self, axes)?;
        Ok(Scalar::from_definition(tensor.definition))
    }
}
#[derive(Clone, Debug)]
struct SeededPrimitive {
    identity: ResolvedRng,
    kind: Kind,
    domain: &'static str,
}
impl Primitive for SeededPrimitive {
    fn name(&self) -> &'static str {
        "seeded initialization with fixed deterministic lanes"
    }
    fn binding(&self) -> BindingRelation {
        if matches!(self.kind, Kind::Bernoulli) {
            if self.domain == "Real" || self.domain == "Complex" {
                BindingRelation::ComponentWidths
            } else {
                BindingRelation::Independent
            }
        } else {
            BindingRelation::SameRepresentation
        }
    }
    fn integer_bounds(&self, inputs: &[Option<IntegerBounds>]) -> Option<IntegerBounds> {
        if self.domain != "Integer" {
            None
        } else if matches!(self.kind, Kind::Bernoulli) {
            IntegerBounds::inclusive(0..=1).ok()
        } else {
            inputs[0]?.enclosing(inputs[1]?)
        }
    }
    fn prepare(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        let expected = if matches!(self.kind, Kind::Bernoulli) {
            1
        } else {
            2
        };
        if inputs.len() != expected || inputs.iter().any(|input| !input.axes.is_empty()) {
            return Err(Error::new(
                ErrorKind::Indices,
                "random distribution parameters must be Scalars",
            ));
        }
        if !matches!(self.kind, Kind::Bernoulli)
            && inputs
                .iter()
                .any(|input| input.representation != output.representation)
        {
            return Err(Error::new(
                ErrorKind::Representation,
                "random endpoints and output have incompatible fixed representations",
            ));
        }
        if matches!(self.kind, Kind::Bernoulli) {
            macro_rules! select {($($native:ty),*)=>{$(if output.representation==std::any::type_name::<$native>() {return bernoulli::<$native>(self,output,inputs[0].representation=="f64");})*};}
            select!(
                i8,
                i16,
                i32,
                i64,
                i128,
                isize,
                u8,
                u16,
                u32,
                u64,
                u128,
                usize,
                f32,
                f64,
                ComplexValue<f32>,
                ComplexValue<f64>,
                bool
            );
        } else {
            macro_rules! select {($($native:ty),*)=>{$(if output.representation==std::any::type_name::<$native>() {return numerical::<$native>(self,output);})*};}
            select!(
                i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
            );
        }
        Err(Error::new(
            ErrorKind::Domain,
            "unsupported random initialization domain",
        ))
    }
}
fn values<R: RandomSample + KernelElement>(
    context: &staged_compute::KernelContext<'_>,
    output: &ObjectMetadata,
    identity: ResolvedRng,
    distribution: NativeDistribution<R>,
) -> staged_compute::Result<crate::preparation::runtime::ResidentStorage> {
    let length = crate::domain::validate_axes(&output.axes).map_err(failure)?;
    let _reservation = crate::preparation::host_allocation(
        context,
        super::stream::workspace_bytes::<R>(length).map_err(failure)?,
        || Ok(()),
    )?;
    let mut stream =
        NativeRandomStream::new(identity, distribution, RandomStreamLayout::PipVersion1)
            .map_err(failure)?;
    let mut pending = vec![R::parse_literal("0").map_err(failure)?; length];
    stream.fill_slice(&mut pending).map_err(failure)?;
    crate::preparation::produce_values(context, output.storage, &output.axes, |ordinal| {
        Ok(pending[ordinal])
    })
}
fn numerical<R: RandomSample + KernelElement>(
    operation: &SeededPrimitive,
    output: &ObjectMetadata,
) -> Result<PreparedPrimitive> {
    let operation = operation.clone();
    let output = output.clone();
    Ok(Box::new(move |context, inputs| {
        let first = inputs[0].storage.read::<R>(context)?.get(0);
        let second = inputs[1].storage.read::<R>(context)?.get(0);
        let distribution = match operation.kind {
            Kind::Uniform => NativeDistribution::Uniform {
                minimum: first,
                maximum: second,
            },
            Kind::Normal => NativeDistribution::Normal {
                mean: first,
                standard_deviation: second,
            },
            Kind::Integer => NativeDistribution::UniformInteger {
                minimum: first,
                maximum: second,
            },
            Kind::Bernoulli => {
                return Err(failure(Error::new(
                    ErrorKind::Domain,
                    "Bernoulli has a separate probability domain",
                )));
            }
        };
        values(context, &output, operation.identity, distribution)
    }))
}
fn bernoulli<R: RandomSample + KernelElement>(
    operation: &SeededPrimitive,
    output: &ObjectMetadata,
    double: bool,
) -> Result<PreparedPrimitive> {
    let identity = operation.identity;
    let output = output.clone();
    Ok(Box::new(move |context, inputs| {
        let probability = if double {
            inputs[0].storage.read::<f64>(context)?.get(0)
        } else {
            f64::from(inputs[0].storage.read::<f32>(context)?.get(0))
        };
        // f32 to f64 is an exact backend ABI embedding, never a second object binding.
        values::<R>(
            context,
            &output,
            identity,
            NativeDistribution::Bernoulli { probability },
        )
    }))
}
