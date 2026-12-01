//! Executable destination grammar for fixed-binding numerical owners.
crate::object::ready_unary_method!(
    ScalarState,
    crate::domain::OrderedNumericDomain,
    squared_magnitude,
    SquaredMagnitude
);
use super::ScalarState;
use crate::{
    NewObject, Result, ResultWriter, ThisObject,
    domain::Domain,
    object::{BinaryArithmetic, UnaryArithmetic},
};
impl<D: Domain> ScalarState<D> {
    /// Rewraps a compute result whose metadata was checked before publication.
    pub(crate) fn from_instance(
        instance: staged_compute::Instance<crate::preparation::value::ResidentValue>,
    ) -> Self {
        let metadata = instance.metadata();
        debug_assert!(metadata.axes.is_empty());
        Self {
            instance,
            metadata,
            domain: std::marker::PhantomData,
        }
    }
    /// Borrows operands without copying observations or selecting another representation.
    fn binary_operation(&self, right: &Self, operation: BinaryArithmetic) -> Result<Self> {
        let primitive = crate::preparation::BinaryPrimitive {
            operation,
            scalar_right: false,
        };
        let left = &self.instance;
        let other = &right.instance;
        Ok(Self::from_instance(crate::preparation::ready_binary(
            left,
            &self.metadata,
            other,
            &right.metadata,
            self.metadata.clone(),
            primitive,
        )?))
    }
    /// Unary execution specializes once per object and allocates an independent result.
    fn unary_operation(&self, operation: UnaryArithmetic) -> Result<Self> {
        let source = &self.instance;
        Ok(Self::from_instance(crate::preparation::ready_unary(
            source,
            &self.metadata,
            self.metadata.clone(),
            crate::preparation::UnaryPrimitive(operation),
        )?))
    }
    /// Commits only after all numerical work and fixed destination checks succeed.
    pub(crate) fn assign_result(&mut self, result: &Self) -> Result<()> {
        let source = &result.instance;
        crate::preparation::ready_assign(
            &mut self.instance,
            &self.metadata,
            source,
            &result.metadata,
        )
    }
}

impl<D: crate::domain::NumericDomain> ResultWriter<&ScalarState<D>, NewObject> {
    /// Executes checked scalar addition into an independent fixed-binding owner.
    pub fn scalar_addition(self, right: &ScalarState<D>) -> Result<ScalarState<D>> {
        self.source
            .binary_operation(right, BinaryArithmetic::Addition)
    }
}
impl<D: crate::domain::NumericDomain> ResultWriter<&mut ScalarState<D>, ThisObject> {
    /// Executes scalar addition in place; host numerical failures preserve the source.
    pub fn scalar_addition(self, right: &ScalarState<D>) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .scalar_addition(right)?;
        self.source.assign_result(&result)
    }
}
impl<D: crate::domain::NumericDomain> ResultWriter<&ScalarState<D>, &mut ScalarState<D>> {
    /// Executes scalar addition into a compatible supplied destination without rebinding it.
    pub fn scalar_addition(self, right: &ScalarState<D>) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .scalar_addition(right)?;
        self.destination.assign_result(&result)
    }
}

impl<D: crate::domain::NumericDomain> ResultWriter<&ScalarState<D>, NewObject> {
    /// Executes checked scalar subtraction into an independent fixed-binding owner.
    pub fn scalar_subtraction(self, right: &ScalarState<D>) -> Result<ScalarState<D>> {
        self.source
            .binary_operation(right, BinaryArithmetic::Subtraction)
    }
}
impl<D: crate::domain::NumericDomain> ResultWriter<&mut ScalarState<D>, ThisObject> {
    /// Executes scalar subtraction in place; host numerical failures preserve the source.
    pub fn scalar_subtraction(self, right: &ScalarState<D>) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .scalar_subtraction(right)?;
        self.source.assign_result(&result)
    }
}
impl<D: crate::domain::NumericDomain> ResultWriter<&ScalarState<D>, &mut ScalarState<D>> {
    /// Executes scalar subtraction into a compatible supplied destination without rebinding it.
    pub fn scalar_subtraction(self, right: &ScalarState<D>) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .scalar_subtraction(right)?;
        self.destination.assign_result(&result)
    }
}

impl<D: crate::domain::NumericDomain> ResultWriter<&ScalarState<D>, NewObject> {
    /// Executes checked scalar multiplication into an independent fixed-binding owner.
    pub fn scalar_multiplication(self, right: &ScalarState<D>) -> Result<ScalarState<D>> {
        self.source
            .binary_operation(right, BinaryArithmetic::Multiplication)
    }
}
impl<D: crate::domain::NumericDomain> ResultWriter<&mut ScalarState<D>, ThisObject> {
    /// Executes scalar multiplication in place; host numerical failures preserve the source.
    pub fn scalar_multiplication(self, right: &ScalarState<D>) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .scalar_multiplication(right)?;
        self.source.assign_result(&result)
    }
}
impl<D: crate::domain::NumericDomain> ResultWriter<&ScalarState<D>, &mut ScalarState<D>> {
    /// Executes scalar multiplication into a compatible supplied destination without rebinding it.
    pub fn scalar_multiplication(self, right: &ScalarState<D>) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .scalar_multiplication(right)?;
        self.destination.assign_result(&result)
    }
}

impl<D: crate::domain::FieldDomain> ResultWriter<&ScalarState<D>, NewObject> {
    /// Executes checked scalar division into an independent fixed-binding owner.
    pub fn scalar_division(self, right: &ScalarState<D>) -> Result<ScalarState<D>> {
        self.source
            .binary_operation(right, BinaryArithmetic::Division)
    }
}
impl<D: crate::domain::FieldDomain> ResultWriter<&mut ScalarState<D>, ThisObject> {
    /// Executes scalar division in place; host numerical failures preserve the source.
    pub fn scalar_division(self, right: &ScalarState<D>) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .scalar_division(right)?;
        self.source.assign_result(&result)
    }
}
impl<D: crate::domain::FieldDomain> ResultWriter<&ScalarState<D>, &mut ScalarState<D>> {
    /// Executes scalar division into a compatible supplied destination without rebinding it.
    pub fn scalar_division(self, right: &ScalarState<D>) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .scalar_division(right)?;
        self.destination.assign_result(&result)
    }
}

impl ResultWriter<&ScalarState<crate::domain::Integer>, NewObject> {
    /// Executes checked floor division into an independent fixed-binding owner.
    pub fn floor_division(
        self,
        right: &ScalarState<crate::domain::Integer>,
    ) -> Result<ScalarState<crate::domain::Integer>> {
        self.source
            .binary_operation(right, BinaryArithmetic::FloorDivision)
    }
}
impl ResultWriter<&mut ScalarState<crate::domain::Integer>, ThisObject> {
    /// Executes floor division in place; host numerical failures preserve the source.
    pub fn floor_division(self, right: &ScalarState<crate::domain::Integer>) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .floor_division(right)?;
        self.source.assign_result(&result)
    }
}
impl ResultWriter<&ScalarState<crate::domain::Integer>, &mut ScalarState<crate::domain::Integer>> {
    /// Executes floor division into a compatible supplied destination without rebinding it.
    pub fn floor_division(self, right: &ScalarState<crate::domain::Integer>) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .floor_division(right)?;
        self.destination.assign_result(&result)
    }
}

impl ResultWriter<&ScalarState<crate::domain::Integer>, NewObject> {
    /// Executes checked euclidean division into an independent fixed-binding owner.
    pub fn euclidean_division(
        self,
        right: &ScalarState<crate::domain::Integer>,
    ) -> Result<ScalarState<crate::domain::Integer>> {
        self.source
            .binary_operation(right, BinaryArithmetic::EuclideanDivision)
    }
}
impl ResultWriter<&mut ScalarState<crate::domain::Integer>, ThisObject> {
    /// Executes euclidean division in place; host numerical failures preserve the source.
    pub fn euclidean_division(self, right: &ScalarState<crate::domain::Integer>) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .euclidean_division(right)?;
        self.source.assign_result(&result)
    }
}
impl ResultWriter<&ScalarState<crate::domain::Integer>, &mut ScalarState<crate::domain::Integer>> {
    /// Executes euclidean division into a compatible supplied destination without rebinding it.
    pub fn euclidean_division(self, right: &ScalarState<crate::domain::Integer>) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .euclidean_division(right)?;
        self.destination.assign_result(&result)
    }
}

impl ResultWriter<&ScalarState<crate::domain::Integer>, NewObject> {
    /// Executes checked euclidean remainder into an independent fixed-binding owner.
    pub fn euclidean_remainder(
        self,
        right: &ScalarState<crate::domain::Integer>,
    ) -> Result<ScalarState<crate::domain::Integer>> {
        self.source
            .binary_operation(right, BinaryArithmetic::EuclideanRemainder)
    }
}
impl ResultWriter<&mut ScalarState<crate::domain::Integer>, ThisObject> {
    /// Executes euclidean remainder in place; host numerical failures preserve the source.
    pub fn euclidean_remainder(self, right: &ScalarState<crate::domain::Integer>) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .euclidean_remainder(right)?;
        self.source.assign_result(&result)
    }
}
impl ResultWriter<&ScalarState<crate::domain::Integer>, &mut ScalarState<crate::domain::Integer>> {
    /// Executes euclidean remainder into a compatible supplied destination without rebinding it.
    pub fn euclidean_remainder(self, right: &ScalarState<crate::domain::Integer>) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .euclidean_remainder(right)?;
        self.destination.assign_result(&result)
    }
}

impl ResultWriter<&ScalarState<crate::domain::Boolean>, NewObject> {
    /// Executes checked logical conjunction into an independent fixed-binding owner.
    pub fn logical_conjunction(
        self,
        right: &ScalarState<crate::domain::Boolean>,
    ) -> Result<ScalarState<crate::domain::Boolean>> {
        self.source
            .binary_operation(right, BinaryArithmetic::Conjunction)
    }
}
impl ResultWriter<&mut ScalarState<crate::domain::Boolean>, ThisObject> {
    /// Executes logical conjunction in place; host numerical failures preserve the source.
    pub fn logical_conjunction(self, right: &ScalarState<crate::domain::Boolean>) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .logical_conjunction(right)?;
        self.source.assign_result(&result)
    }
}
impl ResultWriter<&ScalarState<crate::domain::Boolean>, &mut ScalarState<crate::domain::Boolean>> {
    /// Executes logical conjunction into a compatible supplied destination without rebinding it.
    pub fn logical_conjunction(self, right: &ScalarState<crate::domain::Boolean>) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .logical_conjunction(right)?;
        self.destination.assign_result(&result)
    }
}

impl ResultWriter<&ScalarState<crate::domain::Boolean>, NewObject> {
    /// Executes checked logical disjunction into an independent fixed-binding owner.
    pub fn logical_disjunction(
        self,
        right: &ScalarState<crate::domain::Boolean>,
    ) -> Result<ScalarState<crate::domain::Boolean>> {
        self.source
            .binary_operation(right, BinaryArithmetic::Disjunction)
    }
}
impl ResultWriter<&mut ScalarState<crate::domain::Boolean>, ThisObject> {
    /// Executes logical disjunction in place; host numerical failures preserve the source.
    pub fn logical_disjunction(self, right: &ScalarState<crate::domain::Boolean>) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .logical_disjunction(right)?;
        self.source.assign_result(&result)
    }
}
impl ResultWriter<&ScalarState<crate::domain::Boolean>, &mut ScalarState<crate::domain::Boolean>> {
    /// Executes logical disjunction into a compatible supplied destination without rebinding it.
    pub fn logical_disjunction(self, right: &ScalarState<crate::domain::Boolean>) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .logical_disjunction(right)?;
        self.destination.assign_result(&result)
    }
}

impl<D: crate::domain::NumericDomain> ResultWriter<&ScalarState<D>, NewObject> {
    /// Executes checked negation into an independent fixed-binding owner.
    pub fn negation(self) -> Result<ScalarState<D>> {
        self.source.unary_operation(UnaryArithmetic::Negation)
    }
}
impl<D: crate::domain::NumericDomain> ResultWriter<&mut ScalarState<D>, ThisObject> {
    /// Executes negation in place; host numerical failures preserve the source.
    pub fn negation(self) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .negation()?;
        self.source.assign_result(&result)
    }
}
impl<D: crate::domain::NumericDomain> ResultWriter<&ScalarState<D>, &mut ScalarState<D>> {
    /// Executes negation into a compatible supplied destination without rebinding it.
    pub fn negation(self) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .negation()?;
        self.destination.assign_result(&result)
    }
}

impl<D: crate::domain::NumericDomain> ResultWriter<&ScalarState<D>, NewObject> {
    /// Executes checked conjugation into an independent fixed-binding owner.
    pub fn conjugation(self) -> Result<ScalarState<D>> {
        self.source.unary_operation(UnaryArithmetic::Conjugation)
    }
}
impl<D: crate::domain::NumericDomain> ResultWriter<&mut ScalarState<D>, ThisObject> {
    /// Executes conjugation in place; host numerical failures preserve the source.
    pub fn conjugation(self) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .conjugation()?;
        self.source.assign_result(&result)
    }
}
impl<D: crate::domain::NumericDomain> ResultWriter<&ScalarState<D>, &mut ScalarState<D>> {
    /// Executes conjugation into a compatible supplied destination without rebinding it.
    pub fn conjugation(self) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .conjugation()?;
        self.destination.assign_result(&result)
    }
}

impl<D: crate::domain::OrderedNumericDomain> ResultWriter<&ScalarState<D>, NewObject> {
    /// Executes checked absolute value into an independent fixed-binding owner.
    pub fn absolute_value(self) -> Result<ScalarState<D>> {
        self.source.unary_operation(UnaryArithmetic::AbsoluteValue)
    }
}
impl<D: crate::domain::OrderedNumericDomain> ResultWriter<&mut ScalarState<D>, ThisObject> {
    /// Executes absolute value in place; host numerical failures preserve the source.
    pub fn absolute_value(self) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .absolute_value()?;
        self.source.assign_result(&result)
    }
}
impl<D: crate::domain::OrderedNumericDomain> ResultWriter<&ScalarState<D>, &mut ScalarState<D>> {
    /// Executes absolute value into a compatible supplied destination without rebinding it.
    pub fn absolute_value(self) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .absolute_value()?;
        self.destination.assign_result(&result)
    }
}

impl<D: crate::domain::FieldDomain> ResultWriter<&ScalarState<D>, NewObject> {
    /// Executes checked square root into an independent fixed-binding owner.
    pub fn square_root(self) -> Result<ScalarState<D>> {
        self.source.unary_operation(UnaryArithmetic::SquareRoot)
    }
}
impl<D: crate::domain::FieldDomain> ResultWriter<&mut ScalarState<D>, ThisObject> {
    /// Executes square root in place; host numerical failures preserve the source.
    pub fn square_root(self) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .square_root()?;
        self.source.assign_result(&result)
    }
}
impl<D: crate::domain::FieldDomain> ResultWriter<&ScalarState<D>, &mut ScalarState<D>> {
    /// Executes square root into a compatible supplied destination without rebinding it.
    pub fn square_root(self) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .square_root()?;
        self.destination.assign_result(&result)
    }
}

impl ResultWriter<&ScalarState<crate::domain::Real>, NewObject> {
    /// Executes checked floor into an independent fixed-binding owner.
    pub fn floor(self) -> Result<ScalarState<crate::domain::Real>> {
        self.source.unary_operation(UnaryArithmetic::Floor)
    }
}
impl ResultWriter<&mut ScalarState<crate::domain::Real>, ThisObject> {
    /// Executes floor in place; host numerical failures preserve the source.
    pub fn floor(self) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .floor()?;
        self.source.assign_result(&result)
    }
}
impl ResultWriter<&ScalarState<crate::domain::Real>, &mut ScalarState<crate::domain::Real>> {
    /// Executes floor into a compatible supplied destination without rebinding it.
    pub fn floor(self) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .floor()?;
        self.destination.assign_result(&result)
    }
}

impl ResultWriter<&ScalarState<crate::domain::Real>, NewObject> {
    /// Executes checked ceiling into an independent fixed-binding owner.
    pub fn ceiling(self) -> Result<ScalarState<crate::domain::Real>> {
        self.source.unary_operation(UnaryArithmetic::Ceiling)
    }
}
impl ResultWriter<&mut ScalarState<crate::domain::Real>, ThisObject> {
    /// Executes ceiling in place; host numerical failures preserve the source.
    pub fn ceiling(self) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .ceiling()?;
        self.source.assign_result(&result)
    }
}
impl ResultWriter<&ScalarState<crate::domain::Real>, &mut ScalarState<crate::domain::Real>> {
    /// Executes ceiling into a compatible supplied destination without rebinding it.
    pub fn ceiling(self) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .ceiling()?;
        self.destination.assign_result(&result)
    }
}

impl ResultWriter<&ScalarState<crate::domain::Real>, NewObject> {
    /// Executes checked truncation into an independent fixed-binding owner.
    pub fn truncation(self) -> Result<ScalarState<crate::domain::Real>> {
        self.source.unary_operation(UnaryArithmetic::Truncation)
    }
}
impl ResultWriter<&mut ScalarState<crate::domain::Real>, ThisObject> {
    /// Executes truncation in place; host numerical failures preserve the source.
    pub fn truncation(self) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .truncation()?;
        self.source.assign_result(&result)
    }
}
impl ResultWriter<&ScalarState<crate::domain::Real>, &mut ScalarState<crate::domain::Real>> {
    /// Executes truncation into a compatible supplied destination without rebinding it.
    pub fn truncation(self) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .truncation()?;
        self.destination.assign_result(&result)
    }
}

impl ResultWriter<&ScalarState<crate::domain::Real>, NewObject> {
    /// Executes checked nearest integer into an independent fixed-binding owner.
    pub fn nearest_integer(self) -> Result<ScalarState<crate::domain::Real>> {
        self.source.unary_operation(UnaryArithmetic::NearestInteger)
    }
}
impl ResultWriter<&mut ScalarState<crate::domain::Real>, ThisObject> {
    /// Executes nearest integer in place; host numerical failures preserve the source.
    pub fn nearest_integer(self) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .nearest_integer()?;
        self.source.assign_result(&result)
    }
}
impl ResultWriter<&ScalarState<crate::domain::Real>, &mut ScalarState<crate::domain::Real>> {
    /// Executes nearest integer into a compatible supplied destination without rebinding it.
    pub fn nearest_integer(self) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .nearest_integer()?;
        self.destination.assign_result(&result)
    }
}

impl ResultWriter<&ScalarState<crate::domain::Boolean>, NewObject> {
    /// Executes checked logical negation into an independent fixed-binding owner.
    pub fn logical_negation(self) -> Result<ScalarState<crate::domain::Boolean>> {
        self.source
            .unary_operation(UnaryArithmetic::LogicalNegation)
    }
}
impl ResultWriter<&mut ScalarState<crate::domain::Boolean>, ThisObject> {
    /// Executes logical negation in place; host numerical failures preserve the source.
    pub fn logical_negation(self) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .logical_negation()?;
        self.source.assign_result(&result)
    }
}
impl ResultWriter<&ScalarState<crate::domain::Boolean>, &mut ScalarState<crate::domain::Boolean>> {
    /// Executes logical negation into a compatible supplied destination without rebinding it.
    pub fn logical_negation(self) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .logical_negation()?;
        self.destination.assign_result(&result)
    }
}
