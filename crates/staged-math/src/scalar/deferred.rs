mod consuming;
crate::object::assignments!(Scalar, ScalarState, ScalarUpdate);
crate::object::embedding_grammar!(Scalar;
    scalar_addition=>Addition:NumericDomain,
    scalar_subtraction=>Subtraction:NumericDomain,
    scalar_multiplication=>Multiplication:NumericDomain,
    scalar_division=>Division:FieldDomain,
);
use super::Scalar;
impl Scalar<crate::domain::Integer> {
    /// Keeps the newly introduced real component unresolved until preparation.
    fn metric_in_real_domain(&self) -> crate::Result<Scalar<crate::domain::Real>> {
        Ok(Scalar::from_definition(
            self.definition.embedding::<crate::domain::Real>()?,
        ))
    }
}
crate::object::integer_metrics!(Scalar;
    absolute_value()=>Scalar<crate::domain::Real>,
    squared_magnitude()=>Scalar<crate::domain::Real>,
);
use crate::{
    NewObject, Result, ResultWriter, ThisObject,
    domain::{Domain, NumericDomain},
};

/// Owned deferred scalar update; construction and dropping never perform mutation.
#[must_use = "initialize this update or group it in an UpdatePlan"]
#[derive(Clone, Debug)]
pub struct ScalarUpdate<D: Domain> {
    /// Destination and value identities are independent of construction borrows.
    destination: Scalar<D>,
    /// New value read according to the enclosing ordered/simultaneous plan.
    values: Scalar<D>,
}
impl<D: Domain> ScalarUpdate<D> {
    /// Captures the written scalar and transitive reads, then fixes numerical bindings.
    pub fn prepare(
        &self,
        context: &crate::execution::ExecutionContext,
    ) -> Result<crate::execution::PreparedUpdate<crate::scalar::ScalarObservation>> {
        crate::execution::prepare_single_update(&self.destination, self.clone().into(), context)
    }
    /// Fills independent starting state; `execute` applies this update once.
    pub fn initialize(
        &self,
        context: &crate::execution::ExecutionContext,
    ) -> Result<crate::execution::UpdateState<crate::scalar::ScalarObservation>> {
        self.prepare(context)?.initialize()
    }
    /// Borrows the destination definition without exposing a numerical owner alias.
    pub fn destination(&self) -> &Scalar<D> {
        &self.destination
    }
    /// Borrows the deferred new value; this does not perform the update.
    pub fn values(&self) -> &Scalar<D> {
        &self.values
    }
}
impl<D: NumericDomain> ResultWriter<&Scalar<D>, NewObject> {
    /// Defines addition before either operand's representation is selected.
    pub fn scalar_addition(self, right: &Scalar<D>) -> Result<Scalar<D>> {
        Ok(Scalar::from_definition(
            self.source.definition.addition(&right.definition)?,
        ))
    }
}
impl<D: NumericDomain> ResultWriter<&mut Scalar<D>, ThisObject> {
    /// Describes an owned future update rather than mutating during construction.
    pub fn scalar_addition(self, right: &Scalar<D>) -> Result<ScalarUpdate<D>> {
        let values = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .scalar_addition(right)?;
        Ok(ScalarUpdate {
            destination: self.source.clone(),
            values,
        })
    }
}
impl<D: NumericDomain> ResultWriter<&Scalar<D>, &mut Scalar<D>> {
    /// Describes writing into an existing same-domain scalar definition.
    pub fn scalar_addition(self, right: &Scalar<D>) -> Result<ScalarUpdate<D>> {
        let values = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .scalar_addition(right)?;
        Ok(ScalarUpdate {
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

impl crate::ResultWriter<&Scalar<crate::domain::Integer>, crate::NewObject> {
    /// Describes floor division in the unchanged mathematical domain.
    pub fn floor_division(
        self,
        right: &Scalar<crate::domain::Integer>,
    ) -> crate::Result<Scalar<crate::domain::Integer>> {
        Ok(Scalar::from_definition(self.source.definition.binary(
            &right.definition,
            crate::object::BinaryArithmetic::FloorDivision,
            false,
        )?))
    }
}
impl crate::ResultWriter<&mut Scalar<crate::domain::Integer>, crate::ThisObject> {
    /// Describes a checked deferred floor division update.
    pub fn floor_division(
        self,
        right: &Scalar<crate::domain::Integer>,
    ) -> crate::Result<ScalarUpdate<crate::domain::Integer>> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .floor_division(right)?;
        Ok(ScalarUpdate {
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Scalar<crate::domain::Integer>, &mut Scalar<crate::domain::Integer>> {
    /// Describes writing floor division into a compatible existing object.
    pub fn floor_division(
        self,
        right: &Scalar<crate::domain::Integer>,
    ) -> crate::Result<ScalarUpdate<crate::domain::Integer>> {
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
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Scalar<crate::domain::Integer>, crate::NewObject> {
    /// Describes euclidean division in the unchanged mathematical domain.
    pub fn euclidean_division(
        self,
        right: &Scalar<crate::domain::Integer>,
    ) -> crate::Result<Scalar<crate::domain::Integer>> {
        Ok(Scalar::from_definition(self.source.definition.binary(
            &right.definition,
            crate::object::BinaryArithmetic::EuclideanDivision,
            false,
        )?))
    }
}
impl crate::ResultWriter<&mut Scalar<crate::domain::Integer>, crate::ThisObject> {
    /// Describes a checked deferred euclidean division update.
    pub fn euclidean_division(
        self,
        right: &Scalar<crate::domain::Integer>,
    ) -> crate::Result<ScalarUpdate<crate::domain::Integer>> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .euclidean_division(right)?;
        Ok(ScalarUpdate {
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Scalar<crate::domain::Integer>, &mut Scalar<crate::domain::Integer>> {
    /// Describes writing euclidean division into a compatible existing object.
    pub fn euclidean_division(
        self,
        right: &Scalar<crate::domain::Integer>,
    ) -> crate::Result<ScalarUpdate<crate::domain::Integer>> {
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
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Scalar<crate::domain::Integer>, crate::NewObject> {
    /// Describes euclidean remainder in the unchanged mathematical domain.
    pub fn euclidean_remainder(
        self,
        right: &Scalar<crate::domain::Integer>,
    ) -> crate::Result<Scalar<crate::domain::Integer>> {
        Ok(Scalar::from_definition(self.source.definition.binary(
            &right.definition,
            crate::object::BinaryArithmetic::EuclideanRemainder,
            false,
        )?))
    }
}
impl crate::ResultWriter<&mut Scalar<crate::domain::Integer>, crate::ThisObject> {
    /// Describes a checked deferred euclidean remainder update.
    pub fn euclidean_remainder(
        self,
        right: &Scalar<crate::domain::Integer>,
    ) -> crate::Result<ScalarUpdate<crate::domain::Integer>> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .euclidean_remainder(right)?;
        Ok(ScalarUpdate {
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Scalar<crate::domain::Integer>, &mut Scalar<crate::domain::Integer>> {
    /// Describes writing euclidean remainder into a compatible existing object.
    pub fn euclidean_remainder(
        self,
        right: &Scalar<crate::domain::Integer>,
    ) -> crate::Result<ScalarUpdate<crate::domain::Integer>> {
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
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Scalar<crate::domain::Boolean>, crate::NewObject> {
    /// Describes logical conjunction in the unchanged mathematical domain.
    pub fn logical_conjunction(
        self,
        right: &Scalar<crate::domain::Boolean>,
    ) -> crate::Result<Scalar<crate::domain::Boolean>> {
        Ok(Scalar::from_definition(self.source.definition.binary(
            &right.definition,
            crate::object::BinaryArithmetic::Conjunction,
            false,
        )?))
    }
}
impl crate::ResultWriter<&mut Scalar<crate::domain::Boolean>, crate::ThisObject> {
    /// Describes a checked deferred logical conjunction update.
    pub fn logical_conjunction(
        self,
        right: &Scalar<crate::domain::Boolean>,
    ) -> crate::Result<ScalarUpdate<crate::domain::Boolean>> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .logical_conjunction(right)?;
        Ok(ScalarUpdate {
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Scalar<crate::domain::Boolean>, &mut Scalar<crate::domain::Boolean>> {
    /// Describes writing logical conjunction into a compatible existing object.
    pub fn logical_conjunction(
        self,
        right: &Scalar<crate::domain::Boolean>,
    ) -> crate::Result<ScalarUpdate<crate::domain::Boolean>> {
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
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Scalar<crate::domain::Boolean>, crate::NewObject> {
    /// Describes logical disjunction in the unchanged mathematical domain.
    pub fn logical_disjunction(
        self,
        right: &Scalar<crate::domain::Boolean>,
    ) -> crate::Result<Scalar<crate::domain::Boolean>> {
        Ok(Scalar::from_definition(self.source.definition.binary(
            &right.definition,
            crate::object::BinaryArithmetic::Disjunction,
            false,
        )?))
    }
}
impl crate::ResultWriter<&mut Scalar<crate::domain::Boolean>, crate::ThisObject> {
    /// Describes a checked deferred logical disjunction update.
    pub fn logical_disjunction(
        self,
        right: &Scalar<crate::domain::Boolean>,
    ) -> crate::Result<ScalarUpdate<crate::domain::Boolean>> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .logical_disjunction(right)?;
        Ok(ScalarUpdate {
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Scalar<crate::domain::Boolean>, &mut Scalar<crate::domain::Boolean>> {
    /// Describes writing logical disjunction into a compatible existing object.
    pub fn logical_disjunction(
        self,
        right: &Scalar<crate::domain::Boolean>,
    ) -> crate::Result<ScalarUpdate<crate::domain::Boolean>> {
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
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Scalar<crate::domain::Real>, crate::NewObject> {
    /// Describes floor in the unchanged mathematical domain.
    pub fn floor(self) -> crate::Result<Scalar<crate::domain::Real>> {
        Ok(Scalar::from_definition(
            self.source
                .definition
                .unary(crate::object::UnaryArithmetic::Floor)?,
        ))
    }
}
impl crate::ResultWriter<&mut Scalar<crate::domain::Real>, crate::ThisObject> {
    /// Describes a checked deferred floor update.
    pub fn floor(self) -> crate::Result<ScalarUpdate<crate::domain::Real>> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .floor()?;
        Ok(ScalarUpdate {
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Scalar<crate::domain::Real>, &mut Scalar<crate::domain::Real>> {
    /// Describes writing floor into a compatible existing object.
    pub fn floor(self) -> crate::Result<ScalarUpdate<crate::domain::Real>> {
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
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Scalar<crate::domain::Real>, crate::NewObject> {
    /// Describes ceiling in the unchanged mathematical domain.
    pub fn ceiling(self) -> crate::Result<Scalar<crate::domain::Real>> {
        Ok(Scalar::from_definition(
            self.source
                .definition
                .unary(crate::object::UnaryArithmetic::Ceiling)?,
        ))
    }
}
impl crate::ResultWriter<&mut Scalar<crate::domain::Real>, crate::ThisObject> {
    /// Describes a checked deferred ceiling update.
    pub fn ceiling(self) -> crate::Result<ScalarUpdate<crate::domain::Real>> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .ceiling()?;
        Ok(ScalarUpdate {
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Scalar<crate::domain::Real>, &mut Scalar<crate::domain::Real>> {
    /// Describes writing ceiling into a compatible existing object.
    pub fn ceiling(self) -> crate::Result<ScalarUpdate<crate::domain::Real>> {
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
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Scalar<crate::domain::Real>, crate::NewObject> {
    /// Describes truncation in the unchanged mathematical domain.
    pub fn truncation(self) -> crate::Result<Scalar<crate::domain::Real>> {
        Ok(Scalar::from_definition(
            self.source
                .definition
                .unary(crate::object::UnaryArithmetic::Truncation)?,
        ))
    }
}
impl crate::ResultWriter<&mut Scalar<crate::domain::Real>, crate::ThisObject> {
    /// Describes a checked deferred truncation update.
    pub fn truncation(self) -> crate::Result<ScalarUpdate<crate::domain::Real>> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .truncation()?;
        Ok(ScalarUpdate {
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Scalar<crate::domain::Real>, &mut Scalar<crate::domain::Real>> {
    /// Describes writing truncation into a compatible existing object.
    pub fn truncation(self) -> crate::Result<ScalarUpdate<crate::domain::Real>> {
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
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Scalar<crate::domain::Real>, crate::NewObject> {
    /// Describes nearest integer in the unchanged mathematical domain.
    pub fn nearest_integer(self) -> crate::Result<Scalar<crate::domain::Real>> {
        Ok(Scalar::from_definition(
            self.source
                .definition
                .unary(crate::object::UnaryArithmetic::NearestInteger)?,
        ))
    }
}
impl crate::ResultWriter<&mut Scalar<crate::domain::Real>, crate::ThisObject> {
    /// Describes a checked deferred nearest integer update.
    pub fn nearest_integer(self) -> crate::Result<ScalarUpdate<crate::domain::Real>> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .nearest_integer()?;
        Ok(ScalarUpdate {
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Scalar<crate::domain::Real>, &mut Scalar<crate::domain::Real>> {
    /// Describes writing nearest integer into a compatible existing object.
    pub fn nearest_integer(self) -> crate::Result<ScalarUpdate<crate::domain::Real>> {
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
            destination: self.destination.clone(),
            values,
        })
    }
}

impl crate::ResultWriter<&Scalar<crate::domain::Boolean>, crate::NewObject> {
    /// Describes logical negation in the unchanged mathematical domain.
    pub fn logical_negation(self) -> crate::Result<Scalar<crate::domain::Boolean>> {
        Ok(Scalar::from_definition(
            self.source
                .definition
                .unary(crate::object::UnaryArithmetic::LogicalNegation)?,
        ))
    }
}
impl crate::ResultWriter<&mut Scalar<crate::domain::Boolean>, crate::ThisObject> {
    /// Describes a checked deferred logical negation update.
    pub fn logical_negation(self) -> crate::Result<ScalarUpdate<crate::domain::Boolean>> {
        let values = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .logical_negation()?;
        Ok(ScalarUpdate {
            destination: self.source.clone(),
            values,
        })
    }
}
impl crate::ResultWriter<&Scalar<crate::domain::Boolean>, &mut Scalar<crate::domain::Boolean>> {
    /// Describes writing logical negation into a compatible existing object.
    pub fn logical_negation(self) -> crate::Result<ScalarUpdate<crate::domain::Boolean>> {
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
            destination: self.destination.clone(),
            values,
        })
    }
}

impl<D: crate::domain::FieldDomain>
    crate::ResultWriter<
        &Scalar<D>,
        crate::destination::CodomainDestination<crate::NewObject, crate::domain::Real>,
    >
{
    /// Takes entrywise magnitude with the unchanged real component precision.
    pub fn absolute_value(self) -> crate::Result<Scalar<crate::domain::Real>> {
        Ok(Scalar::from_definition(
            crate::object::ObjectDefinition::primitive(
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
    pub fn squared_magnitude(self) -> crate::Result<Scalar<crate::domain::Real>> {
        Ok(Scalar::from_definition(
            crate::object::ObjectDefinition::primitive(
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

impl<D: Domain> ScalarUpdate<D> {
    /// Constructs a same-domain assignment without exposing a second mutable state owner.
    pub(crate) fn from_assignment(destination: &Scalar<D>, values: Scalar<D>) -> Result<Self> {
        Ok(Self {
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

crate::object::metric_owned!(@definition [D:crate::domain::FieldDomain] D;Scalar,ScalarState=>Scalar,ScalarState;absolute_value());
crate::object::metric_owned!(@definition [D:crate::domain::FieldDomain] D;Scalar,ScalarState=>Scalar,ScalarState;squared_magnitude());
