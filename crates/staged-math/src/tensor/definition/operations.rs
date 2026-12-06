//! Tensor declarations, expressions and deferred updates over the shared graph.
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
    domain::{Axis, Domain, Selection, compatible_axes},
    initialization::Initializer,
    object::InferredDefinition,
    scalar::{IntegerBounds, Representation, Scalar},
};
use std::marker::PhantomData;

/// Tensor definition with optional write-once initialization; clones share graph identity.
#[derive(Clone, Debug)]
pub struct Tensor {
    /// Common numerical graph is independent of the public container wrapper.
    pub(crate) definition: InferredDefinition,
}

/// Exclusive construction access; updates retain owned identities, not this borrow.
pub struct TensorViewMut<'a> {
    /// Prevalidated source and region mapping.
    definition: Tensor,
    /// Prevents conflicting construction borrows while the capability is live.
    exclusive: PhantomData<&'a mut Tensor>,
}

/// Owned deferred update; constructing or dropping it never performs mutation.
#[must_use = "materialize this update or group it in an UpdatePlan"]
#[derive(Clone, Debug)]
pub struct TensorUpdate {
    /// Existing-run state; constructing this command never performs numerical mutation.
    pub(in crate::tensor) materialized: crate::execution::Materialization<
        crate::execution::UpdateState<crate::tensor::TensorObservation>,
    >,
    /// Destination identity, including any view mapping.
    pub(in crate::tensor) destination: Tensor,
    /// New values follow the enclosing ordered/simultaneous plan.
    pub(in crate::tensor) values: Tensor,
}

impl Tensor {
    /// Declares axes and identity; attach the value recipe separately before materialization.
    pub fn declare(axes: impl IntoIterator<Item = Axis>) -> Result<Self> {
        let axes = axes.into_iter().collect::<Vec<_>>();
        crate::domain::validate_axes(&axes)?;
        Ok(Self::from_definition(InferredDefinition::input(
            axes.into(),
        )?))
    }
    /// Attaches one deferred source while preserving every earlier reference to this identity.
    pub fn with_initializer(
        &mut self,
        recipe: impl crate::initialization::InitializerRecipe<Self>,
    ) -> Result<()> {
        crate::execution::ensure_unmaterialized(self)?;
        let source = Self::from_initializer(self.axes().to_vec(), recipe)?;
        self.definition.set_initializer(source.definition)
    }
    /// Wraps a shared, shape-validated mathematical definition.
    pub(crate) fn from_definition<SourceDomain: Domain>(
        definition: crate::object::ObjectDefinition<SourceDomain>,
    ) -> Self {
        Self {
            definition: definition.into_inferred(),
        }
    }
    /// Validates mathematical indices and describes filling without creating data.
    pub(crate) fn from_initializer(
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
        crate::execution::ensure_unmaterialized(&self)?;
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
    pub fn view_mut(&mut self, selection: Selection) -> Result<TensorViewMut<'_>> {
        Ok(TensorViewMut {
            definition: self.view(selection)?,
            exclusive: PhantomData,
        })
    }
    /// Adds a hard first-binding requirement; existing input is never cast.
    pub fn with_representation<R: Representation>(self) -> Result<Self> {
        crate::execution::ensure_unmaterialized(&self)?;
        Ok(Self {
            definition: self.definition.with_representation::<R>()?,
        })
    }
    /// Constrains the mathematical domain without converting source values or fixing precision.
    pub fn with_domain<RequestedDomain: Domain>(self) -> Result<Self> {
        crate::execution::ensure_unmaterialized(&self)?;
        Ok(Self {
            definition: self
                .definition
                .in_domain::<RequestedDomain>()?
                .into_inferred(),
        })
    }
}
impl crate::initialization::Declarable for Tensor {
    fn declare_on_axes(axes: Vec<Axis>) -> Result<Self> {
        Ok(Self::from_definition(InferredDefinition::input(
            axes.into(),
        )?))
    }
}
impl Tensor {
    /// Declares lifetime requirements used for minimal checked integer binding.
    pub fn with_integer_bounds(self, bounds: IntegerBounds) -> Result<Self> {
        crate::execution::ensure_unmaterialized(&self)?;
        Ok(Self {
            definition: self.definition.with_integer_bounds(bounds)?,
        })
    }
}
impl TensorUpdate {
    /// Captures the written tensor owner and transitive reads, without filling values.
    pub fn prepare(
        &self,
        context: &crate::execution::ExecutionContext,
    ) -> Result<crate::execution::PreparedUpdate<super::TensorObservation>> {
        crate::execution::prepare_single_update(&self.destination, self.clone().into(), context)
    }
    /// Fills independent starting state; `execute` applies this update once.
    pub fn instantiate(
        &self,
        context: &crate::execution::ExecutionContext,
    ) -> Result<crate::execution::UpdateState<super::TensorObservation>> {
        self.prepare(context)?.instantiate()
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
impl ResultWriter<&Tensor, NewObject> {
    /// Describes entrywise addition with exact logical index compatibility.
    pub fn tensor_addition(self, right: &Tensor) -> Result<Tensor> {
        Ok(Tensor {
            definition: self.source.definition.addition(&right.definition)?,
        })
    }
    /// Sums all logical entries into a scalar with unchanged accumulation precision.
    pub fn summation(self) -> Result<Scalar> {
        Ok(Scalar::from_definition(self.source.definition.sum()))
    }
}
impl ResultWriter<&mut Tensor, ThisObject> {
    /// Describes a future update; no borrowed callback is retained.
    pub fn tensor_addition(self, right: &Tensor) -> Result<TensorUpdate> {
        let values = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .tensor_addition(right)?;
        Ok(TensorUpdate {
            materialized: Default::default(),
            destination: self.source.clone(),
            values,
        })
    }
}
impl ResultWriter<&Tensor, &mut Tensor> {
    /// Describes writing into a compatible destination without resizing it.
    pub fn tensor_addition(self, right: &Tensor) -> Result<TensorUpdate> {
        compatible_axes(self.source.axes(), self.destination.axes())?;
        let values = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .tensor_addition(right)?;
        Ok(TensorUpdate {
            materialized: Default::default(),
            destination: self.destination.clone(),
            values,
        })
    }
}
impl ResultWriter<&mut TensorViewMut<'_>, ThisObject> {
    /// Owns graph identities without extending a construction borrow to static.
    pub fn tensor_addition(self, right: &Tensor) -> Result<TensorUpdate> {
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

impl crate::ResultWriter<&Tensor, crate::NewObject> {
    /// Describes floor division in the unchanged mathematical domain.
    pub fn floor_division(self, right: &Tensor) -> crate::Result<Tensor> {
        Ok(Tensor::from_definition(self.source.definition.binary(
            &right.definition,
            crate::object::BinaryArithmetic::FloorDivision,
            false,
        )?))
    }
}
impl crate::ResultWriter<&mut Tensor, crate::ThisObject> {
    /// Describes a checked deferred floor division update.
    pub fn floor_division(self, right: &Tensor) -> crate::Result<TensorUpdate> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .floor_division(right)?;
        Ok(TensorUpdate {
            materialized: Default::default(),
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Tensor, &mut Tensor> {
    /// Describes writing floor division into a compatible existing object.
    pub fn floor_division(self, right: &Tensor) -> crate::Result<TensorUpdate> {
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
            materialized: Default::default(),
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Tensor, crate::NewObject> {
    /// Describes euclidean division in the unchanged mathematical domain.
    pub fn euclidean_division(self, right: &Tensor) -> crate::Result<Tensor> {
        Ok(Tensor::from_definition(self.source.definition.binary(
            &right.definition,
            crate::object::BinaryArithmetic::EuclideanDivision,
            false,
        )?))
    }
}
impl crate::ResultWriter<&mut Tensor, crate::ThisObject> {
    /// Describes a checked deferred euclidean division update.
    pub fn euclidean_division(self, right: &Tensor) -> crate::Result<TensorUpdate> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .euclidean_division(right)?;
        Ok(TensorUpdate {
            materialized: Default::default(),
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Tensor, &mut Tensor> {
    /// Describes writing euclidean division into a compatible existing object.
    pub fn euclidean_division(self, right: &Tensor) -> crate::Result<TensorUpdate> {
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
            materialized: Default::default(),
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Tensor, crate::NewObject> {
    /// Describes euclidean remainder in the unchanged mathematical domain.
    pub fn euclidean_remainder(self, right: &Tensor) -> crate::Result<Tensor> {
        Ok(Tensor::from_definition(self.source.definition.binary(
            &right.definition,
            crate::object::BinaryArithmetic::EuclideanRemainder,
            false,
        )?))
    }
}
impl crate::ResultWriter<&mut Tensor, crate::ThisObject> {
    /// Describes a checked deferred euclidean remainder update.
    pub fn euclidean_remainder(self, right: &Tensor) -> crate::Result<TensorUpdate> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .euclidean_remainder(right)?;
        Ok(TensorUpdate {
            materialized: Default::default(),
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Tensor, &mut Tensor> {
    /// Describes writing euclidean remainder into a compatible existing object.
    pub fn euclidean_remainder(self, right: &Tensor) -> crate::Result<TensorUpdate> {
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
            materialized: Default::default(),
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Tensor, crate::NewObject> {
    /// Describes logical conjunction in the unchanged mathematical domain.
    pub fn logical_conjunction(self, right: &Tensor) -> crate::Result<Tensor> {
        Ok(Tensor::from_definition(self.source.definition.binary(
            &right.definition,
            crate::object::BinaryArithmetic::Conjunction,
            false,
        )?))
    }
}
impl crate::ResultWriter<&mut Tensor, crate::ThisObject> {
    /// Describes a checked deferred logical conjunction update.
    pub fn logical_conjunction(self, right: &Tensor) -> crate::Result<TensorUpdate> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .logical_conjunction(right)?;
        Ok(TensorUpdate {
            materialized: Default::default(),
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Tensor, &mut Tensor> {
    /// Describes writing logical conjunction into a compatible existing object.
    pub fn logical_conjunction(self, right: &Tensor) -> crate::Result<TensorUpdate> {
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
            materialized: Default::default(),
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Tensor, crate::NewObject> {
    /// Describes logical disjunction in the unchanged mathematical domain.
    pub fn logical_disjunction(self, right: &Tensor) -> crate::Result<Tensor> {
        Ok(Tensor::from_definition(self.source.definition.binary(
            &right.definition,
            crate::object::BinaryArithmetic::Disjunction,
            false,
        )?))
    }
}
impl crate::ResultWriter<&mut Tensor, crate::ThisObject> {
    /// Describes a checked deferred logical disjunction update.
    pub fn logical_disjunction(self, right: &Tensor) -> crate::Result<TensorUpdate> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .logical_disjunction(right)?;
        Ok(TensorUpdate {
            materialized: Default::default(),
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Tensor, &mut Tensor> {
    /// Describes writing logical disjunction into a compatible existing object.
    pub fn logical_disjunction(self, right: &Tensor) -> crate::Result<TensorUpdate> {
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
            materialized: Default::default(),
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Tensor, crate::NewObject> {
    /// Describes floor in the unchanged mathematical domain.
    pub fn floor(self) -> crate::Result<Tensor> {
        Ok(Tensor::from_definition(
            self.source
                .definition
                .unary(crate::object::UnaryArithmetic::Floor)?,
        ))
    }
}
impl crate::ResultWriter<&mut Tensor, crate::ThisObject> {
    /// Describes a checked deferred floor update.
    pub fn floor(self) -> crate::Result<TensorUpdate> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .floor()?;
        Ok(TensorUpdate {
            materialized: Default::default(),
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Tensor, &mut Tensor> {
    /// Describes writing floor into a compatible existing object.
    pub fn floor(self) -> crate::Result<TensorUpdate> {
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
            materialized: Default::default(),
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Tensor, crate::NewObject> {
    /// Describes ceiling in the unchanged mathematical domain.
    pub fn ceiling(self) -> crate::Result<Tensor> {
        Ok(Tensor::from_definition(
            self.source
                .definition
                .unary(crate::object::UnaryArithmetic::Ceiling)?,
        ))
    }
}
impl crate::ResultWriter<&mut Tensor, crate::ThisObject> {
    /// Describes a checked deferred ceiling update.
    pub fn ceiling(self) -> crate::Result<TensorUpdate> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .ceiling()?;
        Ok(TensorUpdate {
            materialized: Default::default(),
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Tensor, &mut Tensor> {
    /// Describes writing ceiling into a compatible existing object.
    pub fn ceiling(self) -> crate::Result<TensorUpdate> {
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
            materialized: Default::default(),
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Tensor, crate::NewObject> {
    /// Describes truncation in the unchanged mathematical domain.
    pub fn truncation(self) -> crate::Result<Tensor> {
        Ok(Tensor::from_definition(
            self.source
                .definition
                .unary(crate::object::UnaryArithmetic::Truncation)?,
        ))
    }
}
impl crate::ResultWriter<&mut Tensor, crate::ThisObject> {
    /// Describes a checked deferred truncation update.
    pub fn truncation(self) -> crate::Result<TensorUpdate> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .truncation()?;
        Ok(TensorUpdate {
            materialized: Default::default(),
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Tensor, &mut Tensor> {
    /// Describes writing truncation into a compatible existing object.
    pub fn truncation(self) -> crate::Result<TensorUpdate> {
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
            materialized: Default::default(),
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Tensor, crate::NewObject> {
    /// Describes nearest integer in the unchanged mathematical domain.
    pub fn nearest_integer(self) -> crate::Result<Tensor> {
        Ok(Tensor::from_definition(
            self.source
                .definition
                .unary(crate::object::UnaryArithmetic::NearestInteger)?,
        ))
    }
}
impl crate::ResultWriter<&mut Tensor, crate::ThisObject> {
    /// Describes a checked deferred nearest integer update.
    pub fn nearest_integer(self) -> crate::Result<TensorUpdate> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .nearest_integer()?;
        Ok(TensorUpdate {
            materialized: Default::default(),
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Tensor, &mut Tensor> {
    /// Describes writing nearest integer into a compatible existing object.
    pub fn nearest_integer(self) -> crate::Result<TensorUpdate> {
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
            materialized: Default::default(),
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Tensor, crate::NewObject> {
    /// Describes logical negation in the unchanged mathematical domain.
    pub fn logical_negation(self) -> crate::Result<Tensor> {
        Ok(Tensor::from_definition(
            self.source
                .definition
                .unary(crate::object::UnaryArithmetic::LogicalNegation)?,
        ))
    }
}
impl crate::ResultWriter<&mut Tensor, crate::ThisObject> {
    /// Describes a checked deferred logical negation update.
    pub fn logical_negation(self) -> crate::Result<TensorUpdate> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .logical_negation()?;
        Ok(TensorUpdate {
            materialized: Default::default(),
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Tensor, &mut Tensor> {
    /// Describes writing logical negation into a compatible existing object.
    pub fn logical_negation(self) -> crate::Result<TensorUpdate> {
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
            materialized: Default::default(),
            destination: self.destination.clone(),
            values,
        })
    }
}

impl Tensor {
    /// Describes a regular alias with the named axes in exactly the requested order.
    pub fn permuted_view(
        &self,
        names: impl IntoIterator<Item = impl Into<crate::domain::AxisSelector>>,
    ) -> Result<Tensor> {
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
        Ok(Tensor::from_definition(InferredDefinition::primitive(
            axes.into(),
            vec![crate::preparation::CapturedObject::new(
                self.definition.clone(),
            )],
            crate::preparation::PermutationPrimitive(order),
        )?))
    }
}
impl ResultWriter<&Tensor, NewObject> {
    /// Permutes named axes into an independent result, preserving their original labels.
    pub fn axis_permutation(
        self,
        names: impl IntoIterator<Item = impl Into<crate::domain::AxisSelector>>,
    ) -> Result<Tensor> {
        Ok(Tensor::from_definition(
            self.source
                .permuted_view(names)?
                .definition
                .independent_copy()?,
        ))
    }
}

impl<Destination> crate::WriteResultTo<Destination> for Tensor {
    type Writer = crate::ResultWriter<Self, Destination>;
    fn write_result_to(self, destination: Destination) -> Self::Writer {
        crate::ResultWriter {
            source: self,
            destination,
        }
    }
}

impl crate::initialization::InitializerRecipe<Tensor> for Initializer {
    fn define(self, axes: &[Axis]) -> Result<Tensor> {
        Ok(Tensor::from_definition(
            self.into_definition(axes.to_vec().into())?,
        ))
    }
}

impl From<TensorUpdate> for crate::execution::Update {
    fn from(update: TensorUpdate) -> Self {
        use crate::execution::object::Sealed;
        Self {
            destination: update.destination.capture(),
            values: update.values.capture(),
        }
    }
}

impl TensorUpdate {
    /// Validates a shared update protocol while keeping construction fields inside the tensor layer.
    pub(crate) fn from_assignment(destination: &Tensor, values: Tensor) -> Result<Self> {
        crate::domain::compatible_axes(destination.axes(), values.axes())?;
        Ok(Self {
            materialized: Default::default(),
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

impl ResultWriter<&mut super::TensorViewMut<'_>, crate::ThisObject> {
    /// Describes a constant assignment confined to this selected destination.
    pub fn constant_assignment(
        self,
        value: impl crate::scalar::ScalarOperand,
    ) -> Result<super::TensorUpdate> {
        ResultWriter {
            source: &mut self.source.definition,
            destination: crate::ThisObject,
        }
        .constant_assignment(value)
    }
}
impl ResultWriter<&mut super::TensorViewMut<'_>, crate::ThisObject> {
    /// Describes per-vector scaling only inside this exclusive selected region.
    pub fn axis_scalar_multiplication(
        self,
        component_axis: impl Into<crate::domain::AxisSelector>,
        scales: &Tensor,
    ) -> Result<super::TensorUpdate> {
        ResultWriter {
            source: &mut self.source.definition,
            destination: crate::ThisObject,
        }
        .axis_scalar_multiplication(component_axis, scales)
    }
}

crate::execution::materializable_role!(
    Tensor,
    crate::tensor::TensorState,
    |self| &self.definition,
    |state| Ok(state.observe()?.into_native())
);

impl Tensor {
    /// Observes this object after successful in-place materialization.
    pub fn observe(&self) -> crate::Result<crate::tensor::TensorObservation> {
        crate::execution::object::Sealed::observation_from(
            self,
            crate::execution::observe_object(self)?,
        )
    }
}

impl Tensor {
    /// Ranked wrappers validate the shared lifecycle before publishing a recipe.
    pub(in crate::tensor) fn ensure_unmaterialized(&self) -> Result<()> {
        crate::execution::ensure_unmaterialized(self)
    }
}

impl TensorUpdate {
    /// Initializes this command's retained owner in place without applying the update.
    pub fn materialize(
        &mut self,
        context: &crate::execution::ExecutionContext,
    ) -> crate::Result<()> {
        crate::execution::materialize_update(
            &self.materialized,
            self.clone().into(),
            context,
            || self.instantiate(context),
        )
    }
    /// Executes this materialized command once against its existing destination owner.
    pub fn execute(&mut self) -> crate::Result<()> {
        self.materialized
            .with_mut(crate::execution::UpdateState::execute)
    }
    /// Observes this command's existing written destination.
    pub fn observe(&self) -> crate::Result<crate::tensor::TensorObservation> {
        self.materialized
            .with(crate::execution::UpdateState::observe)
    }
}
