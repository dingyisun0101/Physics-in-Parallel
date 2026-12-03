mod consuming;
crate::object::unary_method!(
    Tensor,
    TensorUpdate,
    crate::domain::OrderedNumericDomain,
    squared_magnitude,
    SquaredMagnitude,
    "Defines entrywise unchanged-domain squared magnitude for Integer and Real."
);
crate::object::consuming_unary!(
    Tensor,
    crate::domain::OrderedNumericDomain,
    squared_magnitude
);
crate::object::embedding_grammar!(Tensor;
    tensor_addition=>Addition:NumericDomain,
    tensor_subtraction=>Subtraction:NumericDomain,
    hadamard_product=>Multiplication:NumericDomain,
    entrywise_division=>Division:FieldDomain,
);
use crate::{
    NewObject, Result, ResultWriter, ThisObject,
    domain::{Axis, Domain, Integer, NumericDomain, Selection, compatible_axes},
    initialization::Initializer,
    object::ObjectDefinition,
    scalar::{IntegerBounds, Representation, Scalar},
};
use std::marker::PhantomData;

/// Immutable tensor definition; cloning shares identity, not ready mutable state.
#[derive(Clone, Debug)]
pub struct Tensor<D: Domain> {
    /// Common numerical graph is independent of the public container wrapper.
    pub(crate) definition: ObjectDefinition<D>,
}

/// Exclusive construction access; updates retain owned identities, not this borrow.
pub struct TensorViewMut<'a, D: Domain> {
    /// Prevalidated source and region mapping.
    definition: Tensor<D>,
    /// Prevents conflicting construction borrows while the capability is live.
    exclusive: PhantomData<&'a mut Tensor<D>>,
}

/// Owned deferred update; constructing or dropping it never performs mutation.
#[must_use = "initialize this update or group it in an UpdatePlan"]
#[derive(Clone, Debug)]
pub struct TensorUpdate<D: Domain> {
    /// Destination identity, including any view mapping.
    pub(in crate::tensor) destination: Tensor<D>,
    /// New values follow the enclosing ordered/simultaneous plan.
    pub(in crate::tensor) values: Tensor<D>,
}

impl<D: Domain> Tensor<D> {
    /// Declares ordered mathematical arguments; attach a recipe or finish with `declare`.
    pub fn on_axes(
        axes: impl IntoIterator<Item = Axis>,
    ) -> crate::initialization::ObjectBuilder<Self> {
        crate::initialization::ObjectBuilder::new(axes)
    }
    /// Wraps a shared, shape-validated mathematical definition.
    pub(crate) fn from_definition(definition: ObjectDefinition<D>) -> Self {
        Self { definition }
    }
    /// Validates mathematical indices and describes filling without creating data.
    pub fn from_initializer(
        axes: impl IntoIterator<Item = Axis>,
        initializer: impl crate::initialization::InitializerRecipe<Self>,
    ) -> Result<Self> {
        let axes = axes.into_iter().collect::<Vec<_>>();
        crate::domain::validate_axes(&axes)?;
        let defined = initializer.define(&axes)?;
        if defined.axes() != axes {
            return Err(crate::Error::new(
                crate::ErrorKind::Indices,
                "initializer returned different logical axes or names from those requested",
            ));
        }
        Ok(defined)
    }
    /// Selects physical storage for this definition before initialization.
    pub fn with_storage(self, storage: super::Storage) -> Result<Self> {
        Ok(Self {
            definition: self.definition.with_storage(storage)?,
        })
    }
    /// Borrows logical axes without binding representation or traversing values.
    pub fn axes(&self) -> &[Axis] {
        self.definition.axes()
    }
    /// Describes a view retaining source identity and original logical labels.
    pub fn view(&self, selection: Selection) -> Result<Self> {
        Ok(Self {
            definition: self.definition.view(selection)?,
        })
    }
    /// Borrows exclusive view construction access; returned updates own identities.
    pub fn view_mut(&mut self, selection: Selection) -> Result<TensorViewMut<'_, D>> {
        Ok(TensorViewMut {
            definition: self.view(selection)?,
            exclusive: PhantomData,
        })
    }
    /// Adds a hard first-binding requirement; existing input is never cast.
    pub fn with_representation<R: Representation<Domain = D>>(self) -> Result<Self> {
        Ok(Self {
            definition: self.definition.with_representation::<R>()?,
        })
    }
}
impl<D: Domain> crate::initialization::Declarable for Tensor<D> {
    fn signature(&self) -> &[Axis] {
        self.axes()
    }
    fn declare_on_axes(axes: Vec<Axis>) -> Result<Self> {
        Ok(Self::from_definition(ObjectDefinition::input(axes.into())?))
    }
}
impl Tensor<Integer> {
    /// Declares lifetime requirements used for minimal checked integer binding.
    pub fn with_integer_bounds(self, bounds: IntegerBounds) -> Result<Self> {
        Ok(Self {
            definition: self.definition.with_integer_bounds(bounds)?,
        })
    }
}
impl<D: Domain> TensorUpdate<D> {
    /// Captures the written tensor owner and transitive reads, without filling values.
    pub fn prepare(
        &self,
        context: &crate::execution::ExecutionContext,
    ) -> Result<crate::execution::PreparedUpdate<super::TensorObservation>> {
        crate::execution::prepare_single_update(&self.destination, self.clone().into(), context)
    }
    /// Fills independent starting state; `execute` applies this update once.
    pub fn initialize(
        &self,
        context: &crate::execution::ExecutionContext,
    ) -> Result<crate::execution::UpdateState<super::TensorObservation>> {
        self.prepare(context)?.initialize()
    }
    /// Borrows the destination's mathematical index signature.
    pub fn destination_axes(&self) -> &[Axis] {
        self.destination.axes()
    }
    /// Borrows the new values' signature without performing the update.
    pub fn value_axes(&self) -> &[Axis] {
        self.values.axes()
    }
}
impl<D: NumericDomain> ResultWriter<&Tensor<D>, NewObject> {
    /// Describes entrywise addition with exact logical index compatibility.
    pub fn tensor_addition(self, right: &Tensor<D>) -> Result<Tensor<D>> {
        Ok(Tensor {
            definition: self.source.definition.addition(&right.definition)?,
        })
    }
    /// Sums all logical entries into a scalar with unchanged accumulation precision.
    pub fn summation(self) -> Result<Scalar<D>> {
        Ok(Scalar::from_definition(self.source.definition.sum()))
    }
}
impl<D: NumericDomain> ResultWriter<&mut Tensor<D>, ThisObject> {
    /// Describes a future update; no borrowed callback is retained.
    pub fn tensor_addition(self, right: &Tensor<D>) -> Result<TensorUpdate<D>> {
        let values = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .tensor_addition(right)?;
        Ok(TensorUpdate {
            destination: self.source.clone(),
            values,
        })
    }
}
impl<D: NumericDomain> ResultWriter<&Tensor<D>, &mut Tensor<D>> {
    /// Describes writing into a compatible destination without resizing it.
    pub fn tensor_addition(self, right: &Tensor<D>) -> Result<TensorUpdate<D>> {
        compatible_axes(self.source.axes(), self.destination.axes())?;
        let values = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .tensor_addition(right)?;
        Ok(TensorUpdate {
            destination: self.destination.clone(),
            values,
        })
    }
}
impl<D: NumericDomain> ResultWriter<&mut TensorViewMut<'_, D>, ThisObject> {
    /// Owns graph identities without extending a construction borrow to static.
    pub fn tensor_addition(self, right: &Tensor<D>) -> Result<TensorUpdate<D>> {
        ResultWriter {
            source: &mut self.source.definition,
            destination: ThisObject,
        }
        .tensor_addition(right)
    }
}

use crate::object::{binary_method, definition_copies, unary_method};
binary_method!(
    Tensor,
    TensorUpdate,
    crate::domain::NumericDomain,
    tensor_subtraction,
    Subtraction,
    "Subtracts corresponding values with checked arithmetic."
);
binary_method!(
    Tensor,
    TensorUpdate,
    crate::domain::NumericDomain,
    hadamard_product,
    Multiplication,
    "Multiplies corresponding values; this is not a contraction."
);
binary_method!(
    Tensor,
    TensorUpdate,
    crate::domain::FieldDomain,
    entrywise_division,
    Division,
    "Divides corresponding field values; a zero divisor is an error."
);
unary_method!(
    Tensor,
    TensorUpdate,
    crate::domain::NumericDomain,
    negation,
    Negation,
    "Negates each value; unrepresentable integer negation is an error."
);
unary_method!(
    Tensor,
    TensorUpdate,
    crate::domain::NumericDomain,
    conjugation,
    Conjugation,
    "Conjugates each value, preserving real and integer values."
);
unary_method!(
    Tensor,
    TensorUpdate,
    crate::domain::OrderedNumericDomain,
    absolute_value,
    AbsoluteValue,
    "Takes each absolute value without changing its domain."
);
unary_method!(
    Tensor,
    TensorUpdate,
    crate::domain::FieldDomain,
    square_root,
    SquareRoot,
    "Takes the principal square root; negative real values are an error."
);
definition_copies!(Tensor);

impl crate::ResultWriter<&Tensor<crate::domain::Integer>, crate::NewObject> {
    /// Describes floor division in the unchanged mathematical domain.
    pub fn floor_division(
        self,
        right: &Tensor<crate::domain::Integer>,
    ) -> crate::Result<Tensor<crate::domain::Integer>> {
        Ok(Tensor::from_definition(self.source.definition.binary(
            &right.definition,
            crate::object::BinaryArithmetic::FloorDivision,
            false,
        )?))
    }
}
impl crate::ResultWriter<&mut Tensor<crate::domain::Integer>, crate::ThisObject> {
    /// Describes a checked deferred floor division update.
    pub fn floor_division(
        self,
        right: &Tensor<crate::domain::Integer>,
    ) -> crate::Result<TensorUpdate<crate::domain::Integer>> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .floor_division(right)?;
        Ok(TensorUpdate {
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Tensor<crate::domain::Integer>, &mut Tensor<crate::domain::Integer>> {
    /// Describes writing floor division into a compatible existing object.
    pub fn floor_division(
        self,
        right: &Tensor<crate::domain::Integer>,
    ) -> crate::Result<TensorUpdate<crate::domain::Integer>> {
        crate::domain::compatible_axes(
            self.source.definition.axes(),
            self.destination.definition.axes(),
        )?;
        let values = crate::ResultWriter {
            source: self.source,
            destination: crate::NewObject,
        }
        .floor_division(right)?;
        Ok(TensorUpdate {
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Tensor<crate::domain::Integer>, crate::NewObject> {
    /// Describes euclidean division in the unchanged mathematical domain.
    pub fn euclidean_division(
        self,
        right: &Tensor<crate::domain::Integer>,
    ) -> crate::Result<Tensor<crate::domain::Integer>> {
        Ok(Tensor::from_definition(self.source.definition.binary(
            &right.definition,
            crate::object::BinaryArithmetic::EuclideanDivision,
            false,
        )?))
    }
}
impl crate::ResultWriter<&mut Tensor<crate::domain::Integer>, crate::ThisObject> {
    /// Describes a checked deferred euclidean division update.
    pub fn euclidean_division(
        self,
        right: &Tensor<crate::domain::Integer>,
    ) -> crate::Result<TensorUpdate<crate::domain::Integer>> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .euclidean_division(right)?;
        Ok(TensorUpdate {
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Tensor<crate::domain::Integer>, &mut Tensor<crate::domain::Integer>> {
    /// Describes writing euclidean division into a compatible existing object.
    pub fn euclidean_division(
        self,
        right: &Tensor<crate::domain::Integer>,
    ) -> crate::Result<TensorUpdate<crate::domain::Integer>> {
        crate::domain::compatible_axes(
            self.source.definition.axes(),
            self.destination.definition.axes(),
        )?;
        let values = crate::ResultWriter {
            source: self.source,
            destination: crate::NewObject,
        }
        .euclidean_division(right)?;
        Ok(TensorUpdate {
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Tensor<crate::domain::Integer>, crate::NewObject> {
    /// Describes euclidean remainder in the unchanged mathematical domain.
    pub fn euclidean_remainder(
        self,
        right: &Tensor<crate::domain::Integer>,
    ) -> crate::Result<Tensor<crate::domain::Integer>> {
        Ok(Tensor::from_definition(self.source.definition.binary(
            &right.definition,
            crate::object::BinaryArithmetic::EuclideanRemainder,
            false,
        )?))
    }
}
impl crate::ResultWriter<&mut Tensor<crate::domain::Integer>, crate::ThisObject> {
    /// Describes a checked deferred euclidean remainder update.
    pub fn euclidean_remainder(
        self,
        right: &Tensor<crate::domain::Integer>,
    ) -> crate::Result<TensorUpdate<crate::domain::Integer>> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .euclidean_remainder(right)?;
        Ok(TensorUpdate {
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Tensor<crate::domain::Integer>, &mut Tensor<crate::domain::Integer>> {
    /// Describes writing euclidean remainder into a compatible existing object.
    pub fn euclidean_remainder(
        self,
        right: &Tensor<crate::domain::Integer>,
    ) -> crate::Result<TensorUpdate<crate::domain::Integer>> {
        crate::domain::compatible_axes(
            self.source.definition.axes(),
            self.destination.definition.axes(),
        )?;
        let values = crate::ResultWriter {
            source: self.source,
            destination: crate::NewObject,
        }
        .euclidean_remainder(right)?;
        Ok(TensorUpdate {
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Tensor<crate::domain::Boolean>, crate::NewObject> {
    /// Describes logical conjunction in the unchanged mathematical domain.
    pub fn logical_conjunction(
        self,
        right: &Tensor<crate::domain::Boolean>,
    ) -> crate::Result<Tensor<crate::domain::Boolean>> {
        Ok(Tensor::from_definition(self.source.definition.binary(
            &right.definition,
            crate::object::BinaryArithmetic::Conjunction,
            false,
        )?))
    }
}
impl crate::ResultWriter<&mut Tensor<crate::domain::Boolean>, crate::ThisObject> {
    /// Describes a checked deferred logical conjunction update.
    pub fn logical_conjunction(
        self,
        right: &Tensor<crate::domain::Boolean>,
    ) -> crate::Result<TensorUpdate<crate::domain::Boolean>> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .logical_conjunction(right)?;
        Ok(TensorUpdate {
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Tensor<crate::domain::Boolean>, &mut Tensor<crate::domain::Boolean>> {
    /// Describes writing logical conjunction into a compatible existing object.
    pub fn logical_conjunction(
        self,
        right: &Tensor<crate::domain::Boolean>,
    ) -> crate::Result<TensorUpdate<crate::domain::Boolean>> {
        crate::domain::compatible_axes(
            self.source.definition.axes(),
            self.destination.definition.axes(),
        )?;
        let values = crate::ResultWriter {
            source: self.source,
            destination: crate::NewObject,
        }
        .logical_conjunction(right)?;
        Ok(TensorUpdate {
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Tensor<crate::domain::Boolean>, crate::NewObject> {
    /// Describes logical disjunction in the unchanged mathematical domain.
    pub fn logical_disjunction(
        self,
        right: &Tensor<crate::domain::Boolean>,
    ) -> crate::Result<Tensor<crate::domain::Boolean>> {
        Ok(Tensor::from_definition(self.source.definition.binary(
            &right.definition,
            crate::object::BinaryArithmetic::Disjunction,
            false,
        )?))
    }
}
impl crate::ResultWriter<&mut Tensor<crate::domain::Boolean>, crate::ThisObject> {
    /// Describes a checked deferred logical disjunction update.
    pub fn logical_disjunction(
        self,
        right: &Tensor<crate::domain::Boolean>,
    ) -> crate::Result<TensorUpdate<crate::domain::Boolean>> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .logical_disjunction(right)?;
        Ok(TensorUpdate {
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Tensor<crate::domain::Boolean>, &mut Tensor<crate::domain::Boolean>> {
    /// Describes writing logical disjunction into a compatible existing object.
    pub fn logical_disjunction(
        self,
        right: &Tensor<crate::domain::Boolean>,
    ) -> crate::Result<TensorUpdate<crate::domain::Boolean>> {
        crate::domain::compatible_axes(
            self.source.definition.axes(),
            self.destination.definition.axes(),
        )?;
        let values = crate::ResultWriter {
            source: self.source,
            destination: crate::NewObject,
        }
        .logical_disjunction(right)?;
        Ok(TensorUpdate {
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Tensor<crate::domain::Real>, crate::NewObject> {
    /// Describes floor in the unchanged mathematical domain.
    pub fn floor(self) -> crate::Result<Tensor<crate::domain::Real>> {
        Ok(Tensor::from_definition(
            self.source
                .definition
                .unary(crate::object::UnaryArithmetic::Floor)?,
        ))
    }
}
impl crate::ResultWriter<&mut Tensor<crate::domain::Real>, crate::ThisObject> {
    /// Describes a checked deferred floor update.
    pub fn floor(self) -> crate::Result<TensorUpdate<crate::domain::Real>> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .floor()?;
        Ok(TensorUpdate {
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Tensor<crate::domain::Real>, &mut Tensor<crate::domain::Real>> {
    /// Describes writing floor into a compatible existing object.
    pub fn floor(self) -> crate::Result<TensorUpdate<crate::domain::Real>> {
        crate::domain::compatible_axes(
            self.source.definition.axes(),
            self.destination.definition.axes(),
        )?;
        let values = crate::ResultWriter {
            source: self.source,
            destination: crate::NewObject,
        }
        .floor()?;
        Ok(TensorUpdate {
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Tensor<crate::domain::Real>, crate::NewObject> {
    /// Describes ceiling in the unchanged mathematical domain.
    pub fn ceiling(self) -> crate::Result<Tensor<crate::domain::Real>> {
        Ok(Tensor::from_definition(
            self.source
                .definition
                .unary(crate::object::UnaryArithmetic::Ceiling)?,
        ))
    }
}
impl crate::ResultWriter<&mut Tensor<crate::domain::Real>, crate::ThisObject> {
    /// Describes a checked deferred ceiling update.
    pub fn ceiling(self) -> crate::Result<TensorUpdate<crate::domain::Real>> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .ceiling()?;
        Ok(TensorUpdate {
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Tensor<crate::domain::Real>, &mut Tensor<crate::domain::Real>> {
    /// Describes writing ceiling into a compatible existing object.
    pub fn ceiling(self) -> crate::Result<TensorUpdate<crate::domain::Real>> {
        crate::domain::compatible_axes(
            self.source.definition.axes(),
            self.destination.definition.axes(),
        )?;
        let values = crate::ResultWriter {
            source: self.source,
            destination: crate::NewObject,
        }
        .ceiling()?;
        Ok(TensorUpdate {
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Tensor<crate::domain::Real>, crate::NewObject> {
    /// Describes truncation in the unchanged mathematical domain.
    pub fn truncation(self) -> crate::Result<Tensor<crate::domain::Real>> {
        Ok(Tensor::from_definition(
            self.source
                .definition
                .unary(crate::object::UnaryArithmetic::Truncation)?,
        ))
    }
}
impl crate::ResultWriter<&mut Tensor<crate::domain::Real>, crate::ThisObject> {
    /// Describes a checked deferred truncation update.
    pub fn truncation(self) -> crate::Result<TensorUpdate<crate::domain::Real>> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .truncation()?;
        Ok(TensorUpdate {
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Tensor<crate::domain::Real>, &mut Tensor<crate::domain::Real>> {
    /// Describes writing truncation into a compatible existing object.
    pub fn truncation(self) -> crate::Result<TensorUpdate<crate::domain::Real>> {
        crate::domain::compatible_axes(
            self.source.definition.axes(),
            self.destination.definition.axes(),
        )?;
        let values = crate::ResultWriter {
            source: self.source,
            destination: crate::NewObject,
        }
        .truncation()?;
        Ok(TensorUpdate {
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Tensor<crate::domain::Real>, crate::NewObject> {
    /// Describes nearest integer in the unchanged mathematical domain.
    pub fn nearest_integer(self) -> crate::Result<Tensor<crate::domain::Real>> {
        Ok(Tensor::from_definition(
            self.source
                .definition
                .unary(crate::object::UnaryArithmetic::NearestInteger)?,
        ))
    }
}
impl crate::ResultWriter<&mut Tensor<crate::domain::Real>, crate::ThisObject> {
    /// Describes a checked deferred nearest integer update.
    pub fn nearest_integer(self) -> crate::Result<TensorUpdate<crate::domain::Real>> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .nearest_integer()?;
        Ok(TensorUpdate {
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Tensor<crate::domain::Real>, &mut Tensor<crate::domain::Real>> {
    /// Describes writing nearest integer into a compatible existing object.
    pub fn nearest_integer(self) -> crate::Result<TensorUpdate<crate::domain::Real>> {
        crate::domain::compatible_axes(
            self.source.definition.axes(),
            self.destination.definition.axes(),
        )?;
        let values = crate::ResultWriter {
            source: self.source,
            destination: crate::NewObject,
        }
        .nearest_integer()?;
        Ok(TensorUpdate {
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Tensor<crate::domain::Boolean>, crate::NewObject> {
    /// Describes logical negation in the unchanged mathematical domain.
    pub fn logical_negation(self) -> crate::Result<Tensor<crate::domain::Boolean>> {
        Ok(Tensor::from_definition(
            self.source
                .definition
                .unary(crate::object::UnaryArithmetic::LogicalNegation)?,
        ))
    }
}
impl crate::ResultWriter<&mut Tensor<crate::domain::Boolean>, crate::ThisObject> {
    /// Describes a checked deferred logical negation update.
    pub fn logical_negation(self) -> crate::Result<TensorUpdate<crate::domain::Boolean>> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .logical_negation()?;
        Ok(TensorUpdate {
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Tensor<crate::domain::Boolean>, &mut Tensor<crate::domain::Boolean>> {
    /// Describes writing logical negation into a compatible existing object.
    pub fn logical_negation(self) -> crate::Result<TensorUpdate<crate::domain::Boolean>> {
        crate::domain::compatible_axes(
            self.source.definition.axes(),
            self.destination.definition.axes(),
        )?;
        let values = crate::ResultWriter {
            source: self.source,
            destination: crate::NewObject,
        }
        .logical_negation()?;
        Ok(TensorUpdate {
            destination: self.destination.clone(),
            values,
        })
    }
}

impl<D: Domain> Tensor<D> {
    /// Describes a regular alias with the named axes in exactly the requested order.
    pub fn permuted_view(
        &self,
        names: impl IntoIterator<Item = impl Into<crate::domain::AxisSelector>>,
    ) -> Result<Tensor<D>> {
        let names = names.into_iter().map(Into::into).collect::<Vec<_>>();
        if names.len() != self.axes().len() {
            return Err(crate::Error::new(
                crate::ErrorKind::Indices,
                "axis permutation must name every axis exactly once",
            ));
        }
        let mut order = Vec::new();
        for name in names {
            let position = name.resolve(self.axes())?;
            if order.contains(&position) {
                return Err(crate::Error::new(
                    crate::ErrorKind::Indices,
                    "axis permutation contains a repeated axis",
                ));
            }
            order.push(position);
        }
        let axes = order
            .iter()
            .map(|position| self.axes()[*position].clone())
            .collect::<Vec<_>>();
        Ok(Tensor::from_definition(ObjectDefinition::primitive(
            axes.into(),
            vec![crate::preparation::CapturedObject::new(
                self.definition.clone(),
            )],
            crate::preparation::PermutationPrimitive(order),
        )?))
    }
}
impl<D: Domain> ResultWriter<&Tensor<D>, NewObject> {
    /// Permutes named axes into an independent result, preserving their original labels.
    pub fn axis_permutation(
        self,
        names: impl IntoIterator<Item = impl Into<crate::domain::AxisSelector>>,
    ) -> Result<Tensor<D>> {
        Ok(Tensor::from_definition(
            self.source
                .permuted_view(names)?
                .definition
                .independent_copy()?,
        ))
    }
}

impl<D: crate::domain::Domain, Destination> crate::WriteResultTo<Destination> for Tensor<D> {
    type Writer = crate::ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        crate::ResultWriter {
            source: self,
            destination,
        }
    }
}

impl<D: Domain, Source: Into<Initializer<D>>> crate::initialization::InitializerRecipe<Tensor<D>>
    for Source
{
    fn define(self, axes: &[Axis]) -> Result<Tensor<D>> {
        Ok(Tensor::from_definition(
            self.into().into_definition(axes.to_vec().into())?,
        ))
    }
}

impl<D: Domain> From<TensorUpdate<D>> for crate::execution::Update {
    fn from(update: TensorUpdate<D>) -> Self {
        use crate::execution::object::Sealed;
        Self {
            destination: update.destination.capture(),
            values: update.values.capture(),
        }
    }
}

impl<D: Domain> TensorUpdate<D> {
    /// Validates a shared update protocol while keeping construction fields inside the tensor layer.
    pub(crate) fn from_assignment(destination: &Tensor<D>, values: Tensor<D>) -> Result<Self> {
        crate::domain::compatible_axes(destination.axes(), values.axes())?;
        Ok(Self {
            destination: destination.clone(),
            values,
        })
    }
}
use super::TensorState;
crate::object::host_mappings!(
    Tensor,
    TensorState,
    TensorUpdate,
    entrywise_mapping,
    binary_entrywise_mapping
);

impl<D: Domain> ResultWriter<&mut super::TensorViewMut<'_, D>, crate::ThisObject> {
    /// Describes a constant assignment confined to this selected destination.
    pub fn constant_assignment(self, value: &Scalar<D>) -> Result<super::TensorUpdate<D>> {
        ResultWriter {
            source: &mut self.source.definition,
            destination: crate::ThisObject,
        }
        .constant_assignment(value)
    }
}
impl<D: NumericDomain> ResultWriter<&mut super::TensorViewMut<'_, D>, crate::ThisObject> {
    /// Describes per-vector scaling only inside this exclusive selected region.
    pub fn axis_scalar_multiplication(
        self,
        component_axis: impl Into<crate::domain::AxisSelector>,
        scales: &Tensor<D>,
    ) -> Result<super::TensorUpdate<D>> {
        ResultWriter {
            source: &mut self.source.definition,
            destination: crate::ThisObject,
        }
        .axis_scalar_multiplication(component_axis, scales)
    }
}
