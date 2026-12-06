//! Mathematical seed-based initializers resolve precision and create fresh lanes only at launch.
use super::{
    NativeDistribution, NativeRandomStream, RandomSample, RandomStreamLayout, ResolvedRng,
    RngMethod,
};
use crate::{
    Error, ErrorKind, Result,
    domain::Axis,
    initialization::InitializerRecipe,
    object::{BindingRelation, InferredDefinition, PreparedPrimitive, Primitive},
    preparation::{
        CapturedObject, KernelElement, kernel_failure as failure, value::ObjectMetadata,
    },
    scalar::{ComplexValue, IntegerBounds, Scalar, ScalarSource},
    tensor::Tensor,
};

/// A pure seed-to-initial-values recipe; every independent launch starts fresh lanes.
/// This is initialization, not persistent mutable stream state. Use an indexed recipe
/// and an authoritative counter for retained stochastic evolution/checkpoint replay.
#[derive(Clone)]
struct SeededInitialization {
    identity: ResolvedRng,
    kind: Kind,
    parameters: Vec<CapturedObject>,
}
#[derive(Clone, Copy, Debug)]
enum Kind {
    Uniform,
    Normal,
    Integer,
    Bernoulli,
}
fn recipe(
    identity: ResolvedRng,
    kind: Kind,
    parameters: Vec<CapturedObject>,
) -> SeededInitialization {
    SeededInitialization {
        identity,
        kind,
        parameters,
    }
}
macro_rules! named_recipe {
    ($builder:ident, $constructor:ident, $domain:ty, $kind:ident; $($parameter:ident => $label:literal),+) => {
        /// Deferred seeded initialization with required, explicitly named distribution parameters.
        #[derive(Clone)]
        pub struct $builder {
            identity: ResolvedRng,
            $($parameter: Option<ScalarSource>),+
        }
        /// Starts a seeded recipe; supply its named parameters before using it as an initializer.
        pub fn $constructor(identity: ResolvedRng) -> $builder {
            $builder { identity, $($parameter: None),+ }
        }
        impl $builder {
            $(
                #[doc = concat!("Supplies the deferred ", $label, "; no sample is drawn or precision selected.")]
                pub fn $parameter(mut self, value: impl crate::scalar::ScalarOperand) -> Self {
                    self.$parameter = Some(crate::scalar::scalar_source(value));
                    self
                }
            )+
            fn finish(self) -> Result<SeededInitialization> {
                Ok(recipe(self.identity, Kind::$kind, vec![$(
                    CapturedObject::new(self.$parameter.ok_or_else(|| Error::new(ErrorKind::Domain,
                        concat!(stringify!($constructor), " requires ", $label)))?.into_expression()?.definition)
                ),+]))
            }
        }
        impl InitializerRecipe<Tensor> for $builder {
            fn define(self, axes: &[Axis]) -> Result<Tensor> { self.finish()?.define(axes) }
        }
        impl InitializerRecipe<Scalar> for $builder {
            fn define(self, axes: &[Axis]) -> Result<Scalar> { self.finish()?.define(axes) }
        }
    };
}
named_recipe!(SeededUniform, seeded_uniform, Real, Uniform; minimum => "minimum", maximum => "maximum");
named_recipe!(SeededNormal, seeded_normal, Real, Normal; mean => "mean", standard_deviation => "standard deviation");
named_recipe!(SeededUniformInteger, seeded_uniform_integer, Integer, Integer; minimum => "minimum", maximum => "maximum");

/// Deferred seeded zero/one initialization; the probability is always Real.
#[derive(Clone)]
pub struct SeededBernoulli {
    identity: ResolvedRng,
    probability: Option<ScalarSource>,
}
/// Starts Bernoulli initialization without selecting the result's mathematical domain or width.
pub fn seeded_bernoulli(identity: ResolvedRng) -> SeededBernoulli {
    SeededBernoulli {
        identity,
        probability: None,
    }
}
impl SeededBernoulli {
    /// Supplies a deferred Real probability; zero/one outcomes bind with the result object.
    pub fn probability(mut self, probability: impl crate::scalar::ScalarOperand) -> Self {
        self.probability = Some(crate::scalar::scalar_source(probability));
        self
    }
    fn finish(self) -> Result<SeededInitialization> {
        let probability = self
            .probability
            .ok_or_else(|| Error::new(ErrorKind::Domain, "seeded_bernoulli requires probability"))?
            .into_expression()?;
        Ok(recipe(
            self.identity,
            Kind::Bernoulli,
            vec![CapturedObject::new(probability.definition)],
        ))
    }
}
impl InitializerRecipe<Tensor> for SeededBernoulli {
    fn define(self, axes: &[Axis]) -> Result<Tensor> {
        self.finish()?.define(axes)
    }
}
impl InitializerRecipe<Scalar> for SeededBernoulli {
    fn define(self, axes: &[Axis]) -> Result<Scalar> {
        self.finish()?.define(axes)
    }
}
impl InitializerRecipe<Tensor> for SeededInitialization {
    fn define(self, axes: &[Axis]) -> Result<Tensor> {
        if self.identity.method() == RngMethod::IndexedSplitMix64 {
            return Err(Error::new(
                ErrorKind::Domain,
                "seeded lane initialization requires a stateful method; use an indexed recipe with explicit coordinates",
            ));
        }
        Ok(Tensor::from_definition(InferredDefinition::primitive(
            axes.to_vec().into(),
            self.parameters,
            SeededPrimitive {
                identity: self.identity,
                kind: self.kind,
            },
        )?))
    }
}
impl InitializerRecipe<Scalar> for SeededInitialization {
    fn define(self, axes: &[Axis]) -> Result<Scalar> {
        let tensor: Tensor = InitializerRecipe::define(self, axes)?;
        Ok(Scalar::from_definition(tensor.definition))
    }
}
#[derive(Clone, Debug)]
struct SeededPrimitive {
    identity: ResolvedRng,
    kind: Kind,
}
impl Primitive for SeededPrimitive {
    fn result_domains(&self) -> crate::domain::DomainSet {
        match self.kind {
            Kind::Uniform | Kind::Normal => crate::domain::DomainKind::Real.admissible(),
            Kind::Integer => crate::domain::DomainKind::Integer.admissible(),
            Kind::Bernoulli => crate::domain::DomainSet::ALL,
        }
    }
    fn operand_domains(&self, _: usize) -> crate::domain::DomainSet {
        if matches!(self.kind, Kind::Integer) {
            crate::domain::DomainKind::Integer.admissible()
        } else {
            crate::domain::DomainKind::Real.admissible()
        }
    }
    fn name(&self) -> &'static str {
        "seeded initialization with fixed deterministic lanes"
    }
    fn binding(&self) -> BindingRelation {
        if matches!(self.kind, Kind::Bernoulli) {
            BindingRelation::FieldResultComponentWidthsPrefix(1)
        } else {
            BindingRelation::SameRepresentation
        }
    }
    fn integer_bounds(&self, inputs: &[Option<IntegerBounds>]) -> Option<IntegerBounds> {
        if matches!(self.kind, Kind::Bernoulli) {
            IntegerBounds::inclusive(0..=1).ok()
        } else if matches!(self.kind, Kind::Integer) {
            inputs[0]?.enclosing(inputs[1]?)
        } else {
            None
        }
    }
    fn lower(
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

/// Canonical constructor sources retain their mathematical graph and explicit RNG identity.
macro_rules! canonical_recipe { ($($recipe:ty),*) => {$ (
    impl From<$recipe> for crate::initialization::Initializer {
        fn from(recipe: $recipe) -> Self {
            Self::composed(move |axes| Ok(<$recipe as InitializerRecipe<Tensor>>::define(recipe.clone(), axes)?.definition))
        }
    }
)*}; }
canonical_recipe!(
    SeededUniform,
    SeededNormal,
    SeededUniformInteger,
    SeededBernoulli
);
