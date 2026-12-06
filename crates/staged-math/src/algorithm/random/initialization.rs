//! Precision-unresolved indexed recipes; represented values are filled only inside launch scopes.
use super::{IndexedRng, RandomReal};
use crate::{
    Error, ErrorKind, Result,
    domain::Axis,
    initialization::InitializerRecipe,
    object::{BindingRelation, InferredDefinition, PreparedPrimitive, Primitive},
    preparation::{
        CapturedObject, KernelElement as Element, kernel_failure as failure, value::ObjectMetadata,
    },
    scalar::{IntegerBounds, Scalar, ScalarSource},
    tensor::Tensor,
};
use std::sync::Arc;

/// Named indexed coordinates, independent of numerical representation and worker schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RandomCoordinates {
    /// Explicit evolution counter; initialization usually uses zero.
    pub iteration: u64,
    /// Explicit purpose identity, commonly obtained with `random::domain`.
    pub stream: u64,
    /// First native item ordinal represented by this recipe.
    pub first_item: u64,
    /// Components per item in logical flattened order; must be positive.
    pub components: usize,
}
impl RandomCoordinates {
    /// Declares one component per item without choosing a numeric type.
    pub const fn new(iteration: u64, stream: u64) -> Self {
        Self {
            iteration,
            stream,
            first_item: 0,
            components: 1,
        }
    }
    /// Declares row/component grouping; the mapping remains explicit and versioned.
    pub fn with_components(mut self, components: usize) -> Result<Self> {
        if components == 0 {
            return Err(Error::new(
                ErrorKind::Indices,
                "indexed coordinates require a positive component count",
            ));
        }
        self.components = components;
        Ok(self)
    }
    fn item(self, ordinal: usize) -> Result<u64> {
        self.first_item
            .checked_add((ordinal / self.components) as u64)
            .ok_or_else(|| Error::new(ErrorKind::Overflow, "indexed item coordinate overflows u64"))
    }
    fn validate(self, length: usize) -> Result<()> {
        if self.components == 0 {
            return Err(Error::new(
                ErrorKind::Indices,
                "indexed coordinates require a positive component count",
            ));
        }
        if length > 0 {
            self.item(length - 1)?;
        }
        Ok(())
    }
}
/// Indexed uniform initialization using native `minimum + (maximum - minimum) * unit`.
/// The unit sample lies in [0, 1); rounding of the affine expression may reach the
/// upper endpoint. This formula is stable for replay, with finite-output checks.
/// Endpoints remain mathematical definitions until manifestation.
#[derive(Clone, Debug)]
pub struct IndexedUniform {
    random: IndexedRng,
    coordinates: RandomCoordinates,
    minimum: Option<ScalarSource>,
    maximum: Option<ScalarSource>,
    counter: Option<Scalar>,
}
impl IndexedUniform {
    /// Describes uniform values without parsing endpoints or filling a buffer.
    pub fn new(random: IndexedRng, coordinates: RandomCoordinates) -> Self {
        Self {
            random,
            coordinates,
            minimum: None,
            maximum: None,
            counter: None,
        }
    }
    /// Supplies the deferred lower endpoint of the uniform interval.
    pub fn minimum(mut self, minimum: impl crate::scalar::ScalarOperand) -> Self {
        self.minimum = Some(crate::scalar::scalar_source(minimum));
        self
    }
    /// Supplies the deferred upper endpoint; floating rounding follows the documented affine formula.
    pub fn maximum(mut self, maximum: impl crate::scalar::ScalarOperand) -> Self {
        self.maximum = Some(crate::scalar::scalar_source(maximum));
        self
    }
}
/// Native-precision Box–Muller normal initialization with explicit mean and standard deviation.
#[derive(Clone, Debug)]
pub struct IndexedNormal {
    random: IndexedRng,
    coordinates: RandomCoordinates,
    mean: Option<ScalarSource>,
    standard_deviation: Option<ScalarSource>,
    counter: Option<Scalar>,
}
impl IndexedNormal {
    /// Describes independent normal values; finite/domain checks occur at manifestation.
    pub fn new(random: IndexedRng, coordinates: RandomCoordinates) -> Self {
        Self {
            random,
            coordinates,
            mean: None,
            standard_deviation: None,
            counter: None,
        }
    }
    /// Supplies the deferred expectation of the normal distribution.
    pub fn mean(mut self, mean: impl crate::scalar::ScalarOperand) -> Self {
        self.mean = Some(crate::scalar::scalar_source(mean));
        self
    }
    /// Supplies the deferred standard deviation, checked at the manifested precision.
    pub fn standard_deviation(
        mut self,
        standard_deviation: impl crate::scalar::ScalarOperand,
    ) -> Self {
        self.standard_deviation = Some(crate::scalar::scalar_source(standard_deviation));
        self
    }
}
/// Bernoulli initialization into Boolean or a numerical domain; probability remains Real.
#[derive(Clone, Debug)]
pub struct IndexedBernoulli {
    random: IndexedRng,
    coordinates: RandomCoordinates,
    probability: Option<ScalarSource>,
    counter: Option<Scalar>,
}
impl IndexedBernoulli {
    /// Describes zero/one outcomes without silently choosing probability precision.
    pub fn new(random: IndexedRng, coordinates: RandomCoordinates) -> Self {
        Self {
            random,
            coordinates,
            probability: None,
            counter: None,
        }
    }
    /// Supplies a deferred Real success probability independently of the outcome domain.
    pub fn probability(mut self, probability: impl crate::scalar::ScalarOperand) -> Self {
        self.probability = Some(crate::scalar::scalar_source(probability));
        self
    }
}
macro_rules! counter {($($recipe:ident),*)=>{$(impl $recipe {
    /// Uses an authoritative Integer state as the iteration coordinate at each execution.
    /// Include the counter in the retained collection and update it explicitly; checkpoint
    /// restoration then resumes the stream without hidden host state.
    pub fn with_iteration_counter(mut self,counter:&Scalar)->Self {self.counter=Some(counter.clone());self}
})*};}
counter!(IndexedUniform, IndexedNormal, IndexedBernoulli);
#[derive(Clone, Copy, Debug)]
enum Distribution {
    Uniform,
    Normal,
    Bernoulli,
}
#[derive(Clone, Debug)]
struct RandomPrimitive {
    random: IndexedRng,
    coordinates: RandomCoordinates,
    distribution: Distribution,
    counter: bool,
}
impl Primitive for RandomPrimitive {
    fn result_domains(&self) -> crate::domain::DomainSet {
        if matches!(self.distribution, Distribution::Bernoulli) {
            crate::domain::DomainSet::ALL
        } else {
            crate::domain::DomainKind::Real.admissible()
        }
    }
    fn operand_domains(&self, operand: usize) -> crate::domain::DomainSet {
        let parameters = if matches!(self.distribution, Distribution::Bernoulli) {
            1
        } else {
            2
        };
        if self.counter && operand == parameters {
            crate::domain::DomainKind::Integer.admissible()
        } else {
            crate::domain::DomainKind::Real.admissible()
        }
    }
    fn name(&self) -> &'static str {
        match self.distribution {
            Distribution::Uniform => "indexed uniform initialization",
            Distribution::Normal => "indexed normal initialization",
            Distribution::Bernoulli => "indexed Bernoulli initialization",
        }
    }
    fn binding(&self) -> BindingRelation {
        if matches!(self.distribution, Distribution::Bernoulli) {
            BindingRelation::FieldResultComponentWidthsPrefix(1)
        } else {
            BindingRelation::ComponentWidthsPrefix(2)
        }
    }
    fn integer_bounds(&self, _: &[Option<IntegerBounds>]) -> Option<IntegerBounds> {
        matches!(self.distribution, Distribution::Bernoulli)
            .then(|| IntegerBounds::inclusive(0..=1).expect("Bernoulli interval"))
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        self.coordinates
            .validate(crate::domain::validate_axes(&output.axes)?)?;
        let expected = if matches!(self.distribution, Distribution::Bernoulli) {
            1
        } else {
            2
        };
        if inputs.len() != expected + usize::from(self.counter)
            || inputs.iter().any(|input| !input.axes.is_empty())
        {
            return Err(Error::new(
                ErrorKind::Indices,
                "random distribution parameters must be scalars",
            ));
        }
        let double = inputs[0].representation == "f64";
        if inputs[..expected]
            .iter()
            .any(|input| input.representation != inputs[0].representation)
        {
            return Err(Error::new(
                ErrorKind::Representation,
                "random parameters have incompatible fixed precisions; convert explicitly",
            ));
        }
        if !matches!(self.distribution, Distribution::Bernoulli) {
            if output.representation != inputs[0].representation {
                return Err(Error::new(
                    ErrorKind::Representation,
                    "real random output must retain its parameter precision",
                ));
            }
            return if double {
                field_kernel::<f64>(output, self)
            } else {
                field_kernel::<f32>(output, self)
            };
        }
        macro_rules! select {($($native:ty),*)=>{$(if output.representation==std::any::type_name::<$native>() {return if double {bernoulli_kernel::<$native,f64>(output,self)}else{bernoulli_kernel::<$native,f32>(output,self)};})*};}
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
            crate::scalar::ComplexValue<f32>,
            crate::scalar::ComplexValue<f64>,
            bool
        );
        Err(Error::new(
            ErrorKind::Representation,
            "unregistered random result representation",
        ))
    }
}
fn definition(
    axes: &[Axis],
    random: IndexedRng,
    coordinates: RandomCoordinates,
    distribution: Distribution,
    parameters: Vec<Scalar>,
    counter: Option<Scalar>,
) -> Result<Tensor> {
    coordinates.validate(crate::domain::validate_axes(axes)?)?;
    let has_counter = counter.is_some();
    let mut inputs = parameters
        .into_iter()
        .map(|value| CapturedObject::new(value.definition))
        .collect::<Vec<_>>();
    if let Some(counter) = counter {
        inputs.push(CapturedObject::new(counter.definition));
    }
    Ok(Tensor::from_definition(InferredDefinition::primitive(
        Arc::from(axes),
        inputs,
        RandomPrimitive {
            random,
            coordinates,
            distribution,
            counter: has_counter,
        },
    )?))
}
fn required_parameter(value: Option<ScalarSource>, name: &str) -> Result<Scalar> {
    value
        .ok_or_else(|| {
            Error::new(
                ErrorKind::Domain,
                format!("indexed initialization requires {}", name.replace('_', " ")),
            )
        })?
        .into_expression()
}
macro_rules! recipe {($name:ident,$kind:ident,[$($field:ident),*],$domain:ident,$bound:path)=>{
    impl InitializerRecipe<Tensor> for $name {
        fn define(self,axes:&[Axis])->Result<Tensor> {definition(axes,self.random,self.coordinates,Distribution::$kind,vec![$(required_parameter(self.$field,stringify!($field))?),*],self.counter)}
    }
    impl InitializerRecipe<Scalar> for $name {
        fn define(self,axes:&[Axis])->Result<Scalar> {let tensor:Tensor=InitializerRecipe::define(self,axes)?;Ok(Scalar::from_definition(tensor.definition))}
    }
};}
// Uniform/normal recipes require Real, not every mathematical domain.
macro_rules! real_recipe {($name:ident,$kind:ident,[$($field:ident),*])=>{
    impl InitializerRecipe<Tensor> for $name {fn define(self,axes:&[Axis])->Result<Tensor> {definition(axes,self.random,self.coordinates,Distribution::$kind,vec![$(required_parameter(self.$field,stringify!($field))?),*],self.counter)}}
    impl InitializerRecipe<Scalar> for $name {fn define(self,axes:&[Axis])->Result<Scalar> {let tensor:Tensor=InitializerRecipe::define(self,axes)?;Ok(Scalar::from_definition(tensor.definition))}}
};}
real_recipe!(IndexedUniform, Uniform, [minimum, maximum]);
real_recipe!(IndexedNormal, Normal, [mean, standard_deviation]);
recipe!(IndexedBernoulli, Bernoulli, [probability], D, Domain);
trait Component:
    Element
    + RandomReal
    + PartialOrd
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Add<Output = Self>
{
    fn zero() -> Self;
    fn one() -> Self;
}
impl Component for f32 {
    fn zero() -> Self {
        0.
    }
    fn one() -> Self {
        1.
    }
}
impl Component for f64 {
    fn zero() -> Self {
        0.
    }
    fn one() -> Self {
        1.
    }
}
fn field_kernel<R: Component>(
    output: &ObjectMetadata,
    operation: &RandomPrimitive,
) -> Result<PreparedPrimitive> {
    let axes = output.axes.clone();
    let storage = output.storage;
    let operation = operation.clone();
    Ok(Box::new(move |context, inputs| {
        let iteration = iteration(context, inputs, &operation)?;
        let first = inputs[0].storage.read::<R>(context)?.get(0);
        let second = inputs[1].storage.read::<R>(context)?.get(0);
        match operation.distribution {
            Distribution::Uniform if first >= second => {
                return Err(failure(Error::new(
                    ErrorKind::Domain,
                    "uniform initialization requires minimum < maximum",
                )));
            }
            Distribution::Normal if second < R::zero() => {
                return Err(failure(Error::new(
                    ErrorKind::Domain,
                    "normal standard deviation cannot be negative",
                )));
            }
            _ => {}
        }
        let width = if matches!(operation.distribution, Distribution::Uniform) {
            second.subtraction(first).map_err(failure)?
        } else {
            R::zero()
        };
        crate::preparation::produce_values(context, storage, &axes, |ordinal| {
            let item = operation.coordinates.item(ordinal).map_err(failure)?;
            let component = (ordinal % operation.coordinates.components) as u64;
            let sample = match operation.distribution {
                Distribution::Uniform => {
                    first
                        + width
                            * operation.random.unit_as::<R>(
                                iteration,
                                operation.coordinates.stream,
                                item,
                                component,
                                0,
                            )
                }
                Distribution::Normal => {
                    first
                        + second
                            * operation.random.standard_normal_as::<R>(
                                iteration,
                                operation.coordinates.stream,
                                item,
                                component,
                            )
                }
                Distribution::Bernoulli => {
                    return Err(failure(Error::new(
                        ErrorKind::Execution,
                        "Bernoulli must use its typed zero/one producer",
                    )));
                }
            };
            sample.validate().map_err(|error| {
                failure(Error::new(
                    error.kind(),
                    format!(
                        "indexed random value at logical entry {}: {error}",
                        ordinal + 1
                    ),
                ))
            })?;
            Ok(sample)
        })
    }))
}
fn bernoulli_kernel<Output: Element, R: Component>(
    output: &ObjectMetadata,
    operation: &RandomPrimitive,
) -> Result<PreparedPrimitive> {
    let axes = output.axes.clone();
    let storage = output.storage;
    let operation = operation.clone();
    Ok(Box::new(move |context, inputs| {
        let iteration = iteration(context, inputs, &operation)?;
        let probability = inputs[0].storage.read::<R>(context)?.get(0);
        if probability < R::zero() || probability > R::one() {
            return Err(failure(Error::new(
                ErrorKind::Domain,
                "Bernoulli probability must lie in [0, 1]",
            )));
        }
        let zero = Output::parse_literal("0").map_err(failure)?;
        let one = Output::parse_literal("1").map_err(failure)?;
        crate::preparation::produce_values(context, storage, &axes, |ordinal| {
            let item = operation.coordinates.item(ordinal).map_err(failure)?;
            let component = (ordinal % operation.coordinates.components) as u64;
            Ok(
                if operation.random.unit_as::<R>(
                    iteration,
                    operation.coordinates.stream,
                    item,
                    component,
                    0,
                ) < probability
                {
                    one
                } else {
                    zero
                },
            )
        })
    }))
}

/// Resolves one exact counter coordinate outside the entry loop; it is never a floating cast.
fn iteration(
    context: &staged_compute::KernelContext<'_>,
    inputs: &[&crate::preparation::value::ResidentValue],
    operation: &RandomPrimitive,
) -> staged_compute::Result<u64> {
    if !operation.counter {
        return Ok(operation.coordinates.iteration);
    }
    let source = inputs.last().expect("prepared counter input");
    macro_rules! select {($($native:ty),*)=>{$(if source.metadata.representation==std::any::type_name::<$native>() {
        let value=source.storage.read::<$native>(context)?.get(0);
        return u64::try_from(value).map_err(|_|failure(Error::new(ErrorKind::Indices,"random iteration counter must be a nonnegative integer no larger than u64::MAX")));
    })*};}
    select!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
    Err(failure(Error::new(
        ErrorKind::Domain,
        "random iteration counter must have an Integer representation",
    )))
}

/// Canonical constructor sources retain their mathematical graph and explicit RNG identity.
macro_rules! canonical_recipe { ($($recipe:ty),*) => {$ (
    impl From<$recipe> for crate::initialization::Initializer {
        fn from(recipe: $recipe) -> Self {
            Self::composed(move |axes| Ok(<$recipe as InitializerRecipe<Tensor>>::define(recipe.clone(), axes)?.definition))
        }
    }
)*}; }
canonical_recipe!(IndexedUniform, IndexedNormal, IndexedBernoulli);
