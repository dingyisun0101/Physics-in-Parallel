//! Deferred scalar expressions and update construction.
crate::object::assignments!(Scalar, ScalarState, ScalarUpdate);
crate::object::embedding_grammar!(Scalar;
    scalar_addition=>Addition:NumericDomain,
    scalar_subtraction=>Subtraction:NumericDomain,
    scalar_multiplication=>Multiplication:NumericDomain,
    scalar_division=>Division:FieldDomain,
);
use super::Scalar;

use crate::{NewObject, Result, ResultWriter, ThisObject};

/// Owned deferred scalar update; construction and dropping never perform mutation.
#[must_use = "materialize this update or group it in an UpdatePlan"]
#[derive(Clone, Debug)]
pub struct ScalarUpdate {
    /// Existing-run state; constructing this command never performs numerical mutation.
    pub(in crate::scalar) materialized: crate::execution::Materialization<
        crate::execution::UpdateState<crate::scalar::ScalarObservation>,
    >,
    /// Destination and value identities are independent of construction borrows.
    destination: Scalar,
    /// New value read according to the enclosing ordered/simultaneous plan.
    values: Scalar,
}
impl ScalarUpdate {
    /// Captures the written scalar and transitive reads, then fixes numerical bindings.
    pub fn prepare(
        &self,
        context: &crate::execution::ExecutionContext,
    ) -> Result<crate::execution::PreparedUpdate<crate::scalar::ScalarObservation>> {
        crate::execution::prepare_single_update(&self.destination, self.clone().into(), context)
    }
    /// Fills independent starting state; `execute` applies this update once.
    pub fn instantiate(
        &self,
        context: &crate::execution::ExecutionContext,
    ) -> Result<crate::execution::UpdateState<crate::scalar::ScalarObservation>> {
        self.prepare(context)?.instantiate()
    }
    /// Borrows the destination definition without exposing a numerical owner alias.
    pub fn destination(&self) -> &Scalar {
        &self.destination
    }
    /// Borrows the deferred new value; this does not perform the update.
    pub fn values(&self) -> &Scalar {
        &self.values
    }
}
impl ResultWriter<&Scalar, NewObject> {
    /// Defines addition before either operand's representation is selected.
    pub fn scalar_addition(self, right: impl crate::scalar::ScalarOperand) -> Result<Scalar> {
        let right = crate::scalar::scalar_operand(right)?;
        Ok(Scalar::from_definition(
            self.source.definition.addition(&right.definition)?,
        ))
    }
}
impl ResultWriter<&mut Scalar, ThisObject> {
    /// Describes an owned future update rather than mutating during construction.
    pub fn scalar_addition(self, right: impl crate::scalar::ScalarOperand) -> Result<ScalarUpdate> {
        let values = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .scalar_addition(right)?;
        Ok(ScalarUpdate {
            materialized: Default::default(),
            destination: self.source.clone(),
            values,
        })
    }
}
impl ResultWriter<&Scalar, &mut Scalar> {
    /// Describes writing into an existing same-domain scalar definition.
    pub fn scalar_addition(self, right: impl crate::scalar::ScalarOperand) -> Result<ScalarUpdate> {
        let values = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .scalar_addition(right)?;
        Ok(ScalarUpdate {
            materialized: Default::default(),
            destination: self.destination.clone(),
            values,
        })
    }
}

use crate::object::{binary_method, definition_copies, unary_method};
unary_method!(
    Scalar,
    ScalarUpdate,
    crate::domain::OrderedNumericDomain,
    squared_magnitude,
    SquaredMagnitude,
    "Defines unchanged-domain squared magnitude for Integer and Real."
);
crate::object::consuming_unary!(
    Scalar,
    crate::domain::OrderedNumericDomain,
    squared_magnitude
);
binary_method!(
    Scalar,
    ScalarUpdate,
    crate::domain::NumericDomain,
    scalar_subtraction,
    Subtraction,
    "Subtracts corresponding values with checked arithmetic."
);
binary_method!(
    Scalar,
    ScalarUpdate,
    crate::domain::NumericDomain,
    scalar_multiplication,
    Multiplication,
    "Multiplies corresponding values; this is not a contraction."
);
binary_method!(
    Scalar,
    ScalarUpdate,
    crate::domain::FieldDomain,
    scalar_division,
    Division,
    "Divides corresponding field values; a zero divisor is an error."
);
unary_method!(
    Scalar,
    ScalarUpdate,
    crate::domain::NumericDomain,
    negation,
    Negation,
    "Negates each value; unrepresentable integer negation is an error."
);
unary_method!(
    Scalar,
    ScalarUpdate,
    crate::domain::NumericDomain,
    conjugation,
    Conjugation,
    "Conjugates each value, preserving real and integer values."
);
unary_method!(
    Scalar,
    ScalarUpdate,
    crate::domain::OrderedNumericDomain,
    absolute_value,
    AbsoluteValue,
    "Takes each absolute value without changing its domain."
);
unary_method!(
    Scalar,
    ScalarUpdate,
    crate::domain::FieldDomain,
    square_root,
    SquareRoot,
    "Takes the principal square root; negative real values are an error."
);
definition_copies!(Scalar);

impl crate::ResultWriter<&Scalar, crate::NewObject> {
    /// Describes floor division in the unchanged mathematical domain.
    pub fn floor_division(self, right: impl crate::scalar::ScalarOperand) -> crate::Result<Scalar> {
        let right = crate::scalar::scalar_operand(right)?;
        Ok(Scalar::from_definition(self.source.definition.binary(
            &right.definition,
            crate::object::BinaryArithmetic::FloorDivision,
            false,
        )?))
    }
}
impl crate::ResultWriter<&mut Scalar, crate::ThisObject> {
    /// Describes a checked deferred floor division update.
    pub fn floor_division(
        self,
        right: impl crate::scalar::ScalarOperand,
    ) -> crate::Result<ScalarUpdate> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .floor_division(right)?;
        Ok(ScalarUpdate {
            materialized: Default::default(),
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Scalar, &mut Scalar> {
    /// Describes writing floor division into a compatible existing object.
    pub fn floor_division(
        self,
        right: impl crate::scalar::ScalarOperand,
    ) -> crate::Result<ScalarUpdate> {
        crate::domain::compatible_axes(
            self.source.definition.axes(),
            self.destination.definition.axes(),
        )?;
        let values = crate::ResultWriter {
            source: self.source,
            destination: crate::NewObject,
        }
        .floor_division(right)?;
        Ok(ScalarUpdate {
            materialized: Default::default(),
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Scalar, crate::NewObject> {
    /// Describes euclidean division in the unchanged mathematical domain.
    pub fn euclidean_division(
        self,
        right: impl crate::scalar::ScalarOperand,
    ) -> crate::Result<Scalar> {
        let right = crate::scalar::scalar_operand(right)?;
        Ok(Scalar::from_definition(self.source.definition.binary(
            &right.definition,
            crate::object::BinaryArithmetic::EuclideanDivision,
            false,
        )?))
    }
}
impl crate::ResultWriter<&mut Scalar, crate::ThisObject> {
    /// Describes a checked deferred euclidean division update.
    pub fn euclidean_division(
        self,
        right: impl crate::scalar::ScalarOperand,
    ) -> crate::Result<ScalarUpdate> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .euclidean_division(right)?;
        Ok(ScalarUpdate {
            materialized: Default::default(),
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Scalar, &mut Scalar> {
    /// Describes writing euclidean division into a compatible existing object.
    pub fn euclidean_division(
        self,
        right: impl crate::scalar::ScalarOperand,
    ) -> crate::Result<ScalarUpdate> {
        crate::domain::compatible_axes(
            self.source.definition.axes(),
            self.destination.definition.axes(),
        )?;
        let values = crate::ResultWriter {
            source: self.source,
            destination: crate::NewObject,
        }
        .euclidean_division(right)?;
        Ok(ScalarUpdate {
            materialized: Default::default(),
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Scalar, crate::NewObject> {
    /// Describes euclidean remainder in the unchanged mathematical domain.
    pub fn euclidean_remainder(
        self,
        right: impl crate::scalar::ScalarOperand,
    ) -> crate::Result<Scalar> {
        let right = crate::scalar::scalar_operand(right)?;
        Ok(Scalar::from_definition(self.source.definition.binary(
            &right.definition,
            crate::object::BinaryArithmetic::EuclideanRemainder,
            false,
        )?))
    }
}
impl crate::ResultWriter<&mut Scalar, crate::ThisObject> {
    /// Describes a checked deferred euclidean remainder update.
    pub fn euclidean_remainder(
        self,
        right: impl crate::scalar::ScalarOperand,
    ) -> crate::Result<ScalarUpdate> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .euclidean_remainder(right)?;
        Ok(ScalarUpdate {
            materialized: Default::default(),
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Scalar, &mut Scalar> {
    /// Describes writing euclidean remainder into a compatible existing object.
    pub fn euclidean_remainder(
        self,
        right: impl crate::scalar::ScalarOperand,
    ) -> crate::Result<ScalarUpdate> {
        crate::domain::compatible_axes(
            self.source.definition.axes(),
            self.destination.definition.axes(),
        )?;
        let values = crate::ResultWriter {
            source: self.source,
            destination: crate::NewObject,
        }
        .euclidean_remainder(right)?;
        Ok(ScalarUpdate {
            materialized: Default::default(),
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Scalar, crate::NewObject> {
    /// Describes logical conjunction in the unchanged mathematical domain.
    pub fn logical_conjunction(
        self,
        right: impl crate::scalar::ScalarOperand,
    ) -> crate::Result<Scalar> {
        let right = crate::scalar::scalar_operand(right)?;
        Ok(Scalar::from_definition(self.source.definition.binary(
            &right.definition,
            crate::object::BinaryArithmetic::Conjunction,
            false,
        )?))
    }
}
impl crate::ResultWriter<&mut Scalar, crate::ThisObject> {
    /// Describes a checked deferred logical conjunction update.
    pub fn logical_conjunction(
        self,
        right: impl crate::scalar::ScalarOperand,
    ) -> crate::Result<ScalarUpdate> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .logical_conjunction(right)?;
        Ok(ScalarUpdate {
            materialized: Default::default(),
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Scalar, &mut Scalar> {
    /// Describes writing logical conjunction into a compatible existing object.
    pub fn logical_conjunction(
        self,
        right: impl crate::scalar::ScalarOperand,
    ) -> crate::Result<ScalarUpdate> {
        crate::domain::compatible_axes(
            self.source.definition.axes(),
            self.destination.definition.axes(),
        )?;
        let values = crate::ResultWriter {
            source: self.source,
            destination: crate::NewObject,
        }
        .logical_conjunction(right)?;
        Ok(ScalarUpdate {
            materialized: Default::default(),
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Scalar, crate::NewObject> {
    /// Describes logical disjunction in the unchanged mathematical domain.
    pub fn logical_disjunction(
        self,
        right: impl crate::scalar::ScalarOperand,
    ) -> crate::Result<Scalar> {
        let right = crate::scalar::scalar_operand(right)?;
        Ok(Scalar::from_definition(self.source.definition.binary(
            &right.definition,
            crate::object::BinaryArithmetic::Disjunction,
            false,
        )?))
    }
}
impl crate::ResultWriter<&mut Scalar, crate::ThisObject> {
    /// Describes a checked deferred logical disjunction update.
    pub fn logical_disjunction(
        self,
        right: impl crate::scalar::ScalarOperand,
    ) -> crate::Result<ScalarUpdate> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .logical_disjunction(right)?;
        Ok(ScalarUpdate {
            materialized: Default::default(),
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Scalar, &mut Scalar> {
    /// Describes writing logical disjunction into a compatible existing object.
    pub fn logical_disjunction(
        self,
        right: impl crate::scalar::ScalarOperand,
    ) -> crate::Result<ScalarUpdate> {
        crate::domain::compatible_axes(
            self.source.definition.axes(),
            self.destination.definition.axes(),
        )?;
        let values = crate::ResultWriter {
            source: self.source,
            destination: crate::NewObject,
        }
        .logical_disjunction(right)?;
        Ok(ScalarUpdate {
            materialized: Default::default(),
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Scalar, crate::NewObject> {
    /// Describes floor in the unchanged mathematical domain.
    pub fn floor(self) -> crate::Result<Scalar> {
        Ok(Scalar::from_definition(
            self.source
                .definition
                .unary(crate::object::UnaryArithmetic::Floor)?,
        ))
    }
}
impl crate::ResultWriter<&mut Scalar, crate::ThisObject> {
    /// Describes a checked deferred floor update.
    pub fn floor(self) -> crate::Result<ScalarUpdate> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .floor()?;
        Ok(ScalarUpdate {
            materialized: Default::default(),
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Scalar, &mut Scalar> {
    /// Describes writing floor into a compatible existing object.
    pub fn floor(self) -> crate::Result<ScalarUpdate> {
        crate::domain::compatible_axes(
            self.source.definition.axes(),
            self.destination.definition.axes(),
        )?;
        let values = crate::ResultWriter {
            source: self.source,
            destination: crate::NewObject,
        }
        .floor()?;
        Ok(ScalarUpdate {
            materialized: Default::default(),
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Scalar, crate::NewObject> {
    /// Describes ceiling in the unchanged mathematical domain.
    pub fn ceiling(self) -> crate::Result<Scalar> {
        Ok(Scalar::from_definition(
            self.source
                .definition
                .unary(crate::object::UnaryArithmetic::Ceiling)?,
        ))
    }
}
impl crate::ResultWriter<&mut Scalar, crate::ThisObject> {
    /// Describes a checked deferred ceiling update.
    pub fn ceiling(self) -> crate::Result<ScalarUpdate> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .ceiling()?;
        Ok(ScalarUpdate {
            materialized: Default::default(),
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Scalar, &mut Scalar> {
    /// Describes writing ceiling into a compatible existing object.
    pub fn ceiling(self) -> crate::Result<ScalarUpdate> {
        crate::domain::compatible_axes(
            self.source.definition.axes(),
            self.destination.definition.axes(),
        )?;
        let values = crate::ResultWriter {
            source: self.source,
            destination: crate::NewObject,
        }
        .ceiling()?;
        Ok(ScalarUpdate {
            materialized: Default::default(),
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Scalar, crate::NewObject> {
    /// Describes truncation in the unchanged mathematical domain.
    pub fn truncation(self) -> crate::Result<Scalar> {
        Ok(Scalar::from_definition(
            self.source
                .definition
                .unary(crate::object::UnaryArithmetic::Truncation)?,
        ))
    }
}
impl crate::ResultWriter<&mut Scalar, crate::ThisObject> {
    /// Describes a checked deferred truncation update.
    pub fn truncation(self) -> crate::Result<ScalarUpdate> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .truncation()?;
        Ok(ScalarUpdate {
            materialized: Default::default(),
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Scalar, &mut Scalar> {
    /// Describes writing truncation into a compatible existing object.
    pub fn truncation(self) -> crate::Result<ScalarUpdate> {
        crate::domain::compatible_axes(
            self.source.definition.axes(),
            self.destination.definition.axes(),
        )?;
        let values = crate::ResultWriter {
            source: self.source,
            destination: crate::NewObject,
        }
        .truncation()?;
        Ok(ScalarUpdate {
            materialized: Default::default(),
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Scalar, crate::NewObject> {
    /// Describes nearest integer in the unchanged mathematical domain.
    pub fn nearest_integer(self) -> crate::Result<Scalar> {
        Ok(Scalar::from_definition(
            self.source
                .definition
                .unary(crate::object::UnaryArithmetic::NearestInteger)?,
        ))
    }
}
impl crate::ResultWriter<&mut Scalar, crate::ThisObject> {
    /// Describes a checked deferred nearest integer update.
    pub fn nearest_integer(self) -> crate::Result<ScalarUpdate> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .nearest_integer()?;
        Ok(ScalarUpdate {
            materialized: Default::default(),
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Scalar, &mut Scalar> {
    /// Describes writing nearest integer into a compatible existing object.
    pub fn nearest_integer(self) -> crate::Result<ScalarUpdate> {
        crate::domain::compatible_axes(
            self.source.definition.axes(),
            self.destination.definition.axes(),
        )?;
        let values = crate::ResultWriter {
            source: self.source,
            destination: crate::NewObject,
        }
        .nearest_integer()?;
        Ok(ScalarUpdate {
            materialized: Default::default(),
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Scalar, crate::NewObject> {
    /// Describes logical negation in the unchanged mathematical domain.
    pub fn logical_negation(self) -> crate::Result<Scalar> {
        Ok(Scalar::from_definition(
            self.source
                .definition
                .unary(crate::object::UnaryArithmetic::LogicalNegation)?,
        ))
    }
}
impl crate::ResultWriter<&mut Scalar, crate::ThisObject> {
    /// Describes a checked deferred logical negation update.
    pub fn logical_negation(self) -> crate::Result<ScalarUpdate> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .logical_negation()?;
        Ok(ScalarUpdate {
            materialized: Default::default(),
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Scalar, &mut Scalar> {
    /// Describes writing logical negation into a compatible existing object.
    pub fn logical_negation(self) -> crate::Result<ScalarUpdate> {
        crate::domain::compatible_axes(
            self.source.definition.axes(),
            self.destination.definition.axes(),
        )?;
        let values = crate::ResultWriter {
            source: self.source,
            destination: crate::NewObject,
        }
        .logical_negation()?;
        Ok(ScalarUpdate {
            materialized: Default::default(),
            destination: self.destination.clone(),
            values,
        })
    }
}

impl
    crate::ResultWriter<
        &Scalar,
        crate::destination::CodomainDestination<crate::NewObject, crate::domain::Real>,
    >
{
    /// Takes entrywise magnitude with the unchanged real component precision.
    pub fn absolute_value(self) -> crate::Result<Scalar> {
        Ok(Scalar::from_definition(
            crate::object::InferredDefinition::primitive(
                self.source.definition.node.axes.clone(),
                vec![crate::preparation::CapturedObject::new(
                    self.source.definition.clone(),
                )],
                crate::preparation::MetricPrimitive {
                    reduction: false,
                    squared: false,
                    maximum: false,
                },
            )?,
        ))
    }
    /// Takes entrywise squared magnitude in the source's real component precision.
    pub fn squared_magnitude(self) -> crate::Result<Scalar> {
        Ok(Scalar::from_definition(
            crate::object::InferredDefinition::primitive(
                self.source.definition.node.axes.clone(),
                vec![crate::preparation::CapturedObject::new(
                    self.source.definition.clone(),
                )],
                crate::preparation::MetricPrimitive {
                    reduction: false,
                    squared: true,
                    maximum: false,
                },
            )?,
        ))
    }
}

impl ScalarUpdate {
    /// Constructs a same-domain assignment without exposing a second mutable state owner.
    pub(crate) fn from_assignment(destination: &Scalar, values: Scalar) -> Result<Self> {
        Ok(Self {
            materialized: Default::default(),
            destination: destination.clone(),
            values,
        })
    }
}
use crate::scalar::ScalarState;
crate::object::host_mappings!(
    Scalar,
    ScalarState,
    ScalarUpdate,
    function_application,
    binary_function_application
);

crate::object::metric_owned!(@definition [] crate::domain::Inferred;Scalar,ScalarState=>Scalar,ScalarState;absolute_value());
crate::object::metric_owned!(@definition [] crate::domain::Inferred;Scalar,ScalarState=>Scalar,ScalarState;squared_magnitude());

impl ScalarUpdate {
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
    pub fn observe(&self) -> crate::Result<crate::scalar::ScalarObservation> {
        self.materialized
            .with(crate::execution::UpdateState::observe)
    }
}
