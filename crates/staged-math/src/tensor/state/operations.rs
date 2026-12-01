//! Executable destination grammar for fixed-binding numerical owners.
crate::object::ready_unary_method!(
    TensorState,
    crate::domain::OrderedNumericDomain,
    squared_magnitude,
    SquaredMagnitude
);
use super::TensorState;
use crate::{
    NewObject, Result, ResultWriter, ThisObject,
    domain::Domain,
    object::{BinaryArithmetic, UnaryArithmetic},
};
impl<D: Domain> TensorState<D> {
    /// Rewraps a compute result whose metadata was checked before publication.
    pub(crate) fn from_instance(
        instance: staged_compute::Instance<crate::preparation::value::ResidentValue>,
    ) -> Self {
        let metadata = instance.metadata();
        Self {
            instance: std::sync::RwLock::new(instance),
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
        let left = self.instance()?;
        if std::ptr::eq(self, right) {
            return Ok(Self::from_instance(crate::preparation::ready_binary(
                &left,
                &self.metadata,
                &left,
                &right.metadata,
                self.metadata.clone(),
                primitive,
            )?));
        }
        let other = right.instance()?;
        Ok(Self::from_instance(crate::preparation::ready_binary(
            &left,
            &self.metadata,
            &other,
            &right.metadata,
            self.metadata.clone(),
            primitive,
        )?))
    }
    /// Applies a prepared mathematical primitive without observing resident operands.
    pub(in crate::tensor) fn derived_with(
        &self,
        right: &Self,
        axes: Vec<crate::domain::Axis>,
        operation: impl crate::object::Primitive,
    ) -> Result<Self> {
        crate::domain::validate_axes(&axes)?;
        let mut output = self.metadata.clone();
        output.axes = axes.into();
        let left = self.instance()?;
        if std::ptr::eq(self, right) {
            return Ok(Self::from_instance(crate::preparation::ready_binary(
                &left,
                &self.metadata,
                &left,
                &right.metadata,
                output,
                operation,
            )?));
        }
        let right_instance = right.instance()?;
        Ok(Self::from_instance(crate::preparation::ready_binary(
            &left,
            &self.metadata,
            &right_instance,
            &right.metadata,
            output,
            operation,
        )?))
    }
    /// Applies one domain-aware unary primitive while borrowing resident source values.
    pub(in crate::tensor) fn derived<E: Domain>(
        &self,
        axes: Vec<crate::domain::Axis>,
        representation: &'static str,
        operation: impl crate::object::Primitive,
    ) -> Result<TensorState<E>> {
        crate::domain::validate_axes(&axes)?;
        let mut output = self.metadata.clone();
        output.axes = axes.into();
        output.representation = representation;
        let source = self.instance()?;
        Ok(TensorState::<E>::from_instance(
            crate::preparation::ready_unary(&source, &self.metadata, output, operation)?,
        ))
    }
    /// Moves a checked order-zero result into its lower-layer scalar wrapper.
    pub(in crate::tensor) fn into_scalar(self) -> Result<crate::scalar::ScalarState<D>> {
        if !self.axes().is_empty() {
            return Err(crate::Error::new(
                crate::ErrorKind::Indices,
                "scalar result must have order zero",
            ));
        }
        let instance = self.instance.into_inner().map_err(|_| {
            crate::Error::new(
                crate::ErrorKind::Execution,
                "scalar result lock was poisoned",
            )
        })?;
        Ok(crate::scalar::ScalarState::from_instance(instance))
    }
    /// Unary execution specializes once per object and allocates an independent result.
    fn unary_operation(&self, operation: UnaryArithmetic) -> Result<Self> {
        let source = self.instance()?;
        Ok(Self::from_instance(crate::preparation::ready_unary(
            &source,
            &self.metadata,
            self.metadata.clone(),
            crate::preparation::UnaryPrimitive(operation),
        )?))
    }
    /// Commits only after all numerical work and fixed destination checks succeed.
    pub(in crate::tensor) fn assign_result(&mut self, result: &Self) -> Result<()> {
        let source = result.instance()?;
        crate::preparation::ready_assign(
            &mut *self.instance_mut()?,
            &self.metadata,
            &source,
            &result.metadata,
        )
    }
}

impl<D: crate::domain::NumericDomain> ResultWriter<&TensorState<D>, NewObject> {
    /// Executes checked tensor addition into an independent fixed-binding owner.
    pub fn tensor_addition(self, right: &TensorState<D>) -> Result<TensorState<D>> {
        self.source
            .binary_operation(right, BinaryArithmetic::Addition)
    }
}
impl<D: crate::domain::NumericDomain> ResultWriter<&mut TensorState<D>, ThisObject> {
    /// Executes tensor addition in place; host numerical failures preserve the source.
    pub fn tensor_addition(self, right: &TensorState<D>) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .tensor_addition(right)?;
        self.source.assign_result(&result)
    }
}
impl<D: crate::domain::NumericDomain> ResultWriter<&TensorState<D>, &mut TensorState<D>> {
    /// Executes tensor addition into a compatible supplied destination without rebinding it.
    pub fn tensor_addition(self, right: &TensorState<D>) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .tensor_addition(right)?;
        self.destination.assign_result(&result)
    }
}

impl<D: crate::domain::NumericDomain> ResultWriter<&TensorState<D>, NewObject> {
    /// Executes checked tensor subtraction into an independent fixed-binding owner.
    pub fn tensor_subtraction(self, right: &TensorState<D>) -> Result<TensorState<D>> {
        self.source
            .binary_operation(right, BinaryArithmetic::Subtraction)
    }
}
impl<D: crate::domain::NumericDomain> ResultWriter<&mut TensorState<D>, ThisObject> {
    /// Executes tensor subtraction in place; host numerical failures preserve the source.
    pub fn tensor_subtraction(self, right: &TensorState<D>) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .tensor_subtraction(right)?;
        self.source.assign_result(&result)
    }
}
impl<D: crate::domain::NumericDomain> ResultWriter<&TensorState<D>, &mut TensorState<D>> {
    /// Executes tensor subtraction into a compatible supplied destination without rebinding it.
    pub fn tensor_subtraction(self, right: &TensorState<D>) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .tensor_subtraction(right)?;
        self.destination.assign_result(&result)
    }
}

impl<D: crate::domain::NumericDomain> ResultWriter<&TensorState<D>, NewObject> {
    /// Executes checked tensor multiplication into an independent fixed-binding owner.
    pub fn hadamard_product(self, right: &TensorState<D>) -> Result<TensorState<D>> {
        self.source
            .binary_operation(right, BinaryArithmetic::Multiplication)
    }
}
impl<D: crate::domain::NumericDomain> ResultWriter<&mut TensorState<D>, ThisObject> {
    /// Executes tensor multiplication in place; host numerical failures preserve the source.
    pub fn hadamard_product(self, right: &TensorState<D>) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .hadamard_product(right)?;
        self.source.assign_result(&result)
    }
}
impl<D: crate::domain::NumericDomain> ResultWriter<&TensorState<D>, &mut TensorState<D>> {
    /// Executes tensor multiplication into a compatible supplied destination without rebinding it.
    pub fn hadamard_product(self, right: &TensorState<D>) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .hadamard_product(right)?;
        self.destination.assign_result(&result)
    }
}

impl<D: crate::domain::FieldDomain> ResultWriter<&TensorState<D>, NewObject> {
    /// Executes checked tensor division into an independent fixed-binding owner.
    pub fn entrywise_division(self, right: &TensorState<D>) -> Result<TensorState<D>> {
        self.source
            .binary_operation(right, BinaryArithmetic::Division)
    }
}
impl<D: crate::domain::FieldDomain> ResultWriter<&mut TensorState<D>, ThisObject> {
    /// Executes tensor division in place; host numerical failures preserve the source.
    pub fn entrywise_division(self, right: &TensorState<D>) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .entrywise_division(right)?;
        self.source.assign_result(&result)
    }
}
impl<D: crate::domain::FieldDomain> ResultWriter<&TensorState<D>, &mut TensorState<D>> {
    /// Executes tensor division into a compatible supplied destination without rebinding it.
    pub fn entrywise_division(self, right: &TensorState<D>) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .entrywise_division(right)?;
        self.destination.assign_result(&result)
    }
}

impl ResultWriter<&TensorState<crate::domain::Integer>, NewObject> {
    /// Executes checked floor division into an independent fixed-binding owner.
    pub fn floor_division(
        self,
        right: &TensorState<crate::domain::Integer>,
    ) -> Result<TensorState<crate::domain::Integer>> {
        self.source
            .binary_operation(right, BinaryArithmetic::FloorDivision)
    }
}
impl ResultWriter<&mut TensorState<crate::domain::Integer>, ThisObject> {
    /// Executes floor division in place; host numerical failures preserve the source.
    pub fn floor_division(self, right: &TensorState<crate::domain::Integer>) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .floor_division(right)?;
        self.source.assign_result(&result)
    }
}
impl ResultWriter<&TensorState<crate::domain::Integer>, &mut TensorState<crate::domain::Integer>> {
    /// Executes floor division into a compatible supplied destination without rebinding it.
    pub fn floor_division(self, right: &TensorState<crate::domain::Integer>) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .floor_division(right)?;
        self.destination.assign_result(&result)
    }
}

impl ResultWriter<&TensorState<crate::domain::Integer>, NewObject> {
    /// Executes checked euclidean division into an independent fixed-binding owner.
    pub fn euclidean_division(
        self,
        right: &TensorState<crate::domain::Integer>,
    ) -> Result<TensorState<crate::domain::Integer>> {
        self.source
            .binary_operation(right, BinaryArithmetic::EuclideanDivision)
    }
}
impl ResultWriter<&mut TensorState<crate::domain::Integer>, ThisObject> {
    /// Executes euclidean division in place; host numerical failures preserve the source.
    pub fn euclidean_division(self, right: &TensorState<crate::domain::Integer>) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .euclidean_division(right)?;
        self.source.assign_result(&result)
    }
}
impl ResultWriter<&TensorState<crate::domain::Integer>, &mut TensorState<crate::domain::Integer>> {
    /// Executes euclidean division into a compatible supplied destination without rebinding it.
    pub fn euclidean_division(self, right: &TensorState<crate::domain::Integer>) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .euclidean_division(right)?;
        self.destination.assign_result(&result)
    }
}

impl ResultWriter<&TensorState<crate::domain::Integer>, NewObject> {
    /// Executes checked euclidean remainder into an independent fixed-binding owner.
    pub fn euclidean_remainder(
        self,
        right: &TensorState<crate::domain::Integer>,
    ) -> Result<TensorState<crate::domain::Integer>> {
        self.source
            .binary_operation(right, BinaryArithmetic::EuclideanRemainder)
    }
}
impl ResultWriter<&mut TensorState<crate::domain::Integer>, ThisObject> {
    /// Executes euclidean remainder in place; host numerical failures preserve the source.
    pub fn euclidean_remainder(self, right: &TensorState<crate::domain::Integer>) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .euclidean_remainder(right)?;
        self.source.assign_result(&result)
    }
}
impl ResultWriter<&TensorState<crate::domain::Integer>, &mut TensorState<crate::domain::Integer>> {
    /// Executes euclidean remainder into a compatible supplied destination without rebinding it.
    pub fn euclidean_remainder(self, right: &TensorState<crate::domain::Integer>) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .euclidean_remainder(right)?;
        self.destination.assign_result(&result)
    }
}

impl ResultWriter<&TensorState<crate::domain::Boolean>, NewObject> {
    /// Executes checked logical conjunction into an independent fixed-binding owner.
    pub fn logical_conjunction(
        self,
        right: &TensorState<crate::domain::Boolean>,
    ) -> Result<TensorState<crate::domain::Boolean>> {
        self.source
            .binary_operation(right, BinaryArithmetic::Conjunction)
    }
}
impl ResultWriter<&mut TensorState<crate::domain::Boolean>, ThisObject> {
    /// Executes logical conjunction in place; host numerical failures preserve the source.
    pub fn logical_conjunction(self, right: &TensorState<crate::domain::Boolean>) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .logical_conjunction(right)?;
        self.source.assign_result(&result)
    }
}
impl ResultWriter<&TensorState<crate::domain::Boolean>, &mut TensorState<crate::domain::Boolean>> {
    /// Executes logical conjunction into a compatible supplied destination without rebinding it.
    pub fn logical_conjunction(self, right: &TensorState<crate::domain::Boolean>) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .logical_conjunction(right)?;
        self.destination.assign_result(&result)
    }
}

impl ResultWriter<&TensorState<crate::domain::Boolean>, NewObject> {
    /// Executes checked logical disjunction into an independent fixed-binding owner.
    pub fn logical_disjunction(
        self,
        right: &TensorState<crate::domain::Boolean>,
    ) -> Result<TensorState<crate::domain::Boolean>> {
        self.source
            .binary_operation(right, BinaryArithmetic::Disjunction)
    }
}
impl ResultWriter<&mut TensorState<crate::domain::Boolean>, ThisObject> {
    /// Executes logical disjunction in place; host numerical failures preserve the source.
    pub fn logical_disjunction(self, right: &TensorState<crate::domain::Boolean>) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .logical_disjunction(right)?;
        self.source.assign_result(&result)
    }
}
impl ResultWriter<&TensorState<crate::domain::Boolean>, &mut TensorState<crate::domain::Boolean>> {
    /// Executes logical disjunction into a compatible supplied destination without rebinding it.
    pub fn logical_disjunction(self, right: &TensorState<crate::domain::Boolean>) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .logical_disjunction(right)?;
        self.destination.assign_result(&result)
    }
}

impl<D: crate::domain::NumericDomain> ResultWriter<&TensorState<D>, NewObject> {
    /// Executes checked negation into an independent fixed-binding owner.
    pub fn negation(self) -> Result<TensorState<D>> {
        self.source.unary_operation(UnaryArithmetic::Negation)
    }
}
impl<D: crate::domain::NumericDomain> ResultWriter<&mut TensorState<D>, ThisObject> {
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
impl<D: crate::domain::NumericDomain> ResultWriter<&TensorState<D>, &mut TensorState<D>> {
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

impl<D: crate::domain::NumericDomain> ResultWriter<&TensorState<D>, NewObject> {
    /// Executes checked conjugation into an independent fixed-binding owner.
    pub fn conjugation(self) -> Result<TensorState<D>> {
        self.source.unary_operation(UnaryArithmetic::Conjugation)
    }
}
impl<D: crate::domain::NumericDomain> ResultWriter<&mut TensorState<D>, ThisObject> {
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
impl<D: crate::domain::NumericDomain> ResultWriter<&TensorState<D>, &mut TensorState<D>> {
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

impl<D: crate::domain::OrderedNumericDomain> ResultWriter<&TensorState<D>, NewObject> {
    /// Executes checked absolute value into an independent fixed-binding owner.
    pub fn absolute_value(self) -> Result<TensorState<D>> {
        self.source.unary_operation(UnaryArithmetic::AbsoluteValue)
    }
}
impl<D: crate::domain::OrderedNumericDomain> ResultWriter<&mut TensorState<D>, ThisObject> {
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
impl<D: crate::domain::OrderedNumericDomain> ResultWriter<&TensorState<D>, &mut TensorState<D>> {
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

impl<D: crate::domain::FieldDomain> ResultWriter<&TensorState<D>, NewObject> {
    /// Executes checked square root into an independent fixed-binding owner.
    pub fn square_root(self) -> Result<TensorState<D>> {
        self.source.unary_operation(UnaryArithmetic::SquareRoot)
    }
}
impl<D: crate::domain::FieldDomain> ResultWriter<&mut TensorState<D>, ThisObject> {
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
impl<D: crate::domain::FieldDomain> ResultWriter<&TensorState<D>, &mut TensorState<D>> {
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

impl ResultWriter<&TensorState<crate::domain::Real>, NewObject> {
    /// Executes checked floor into an independent fixed-binding owner.
    pub fn floor(self) -> Result<TensorState<crate::domain::Real>> {
        self.source.unary_operation(UnaryArithmetic::Floor)
    }
}
impl ResultWriter<&mut TensorState<crate::domain::Real>, ThisObject> {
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
impl ResultWriter<&TensorState<crate::domain::Real>, &mut TensorState<crate::domain::Real>> {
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

impl ResultWriter<&TensorState<crate::domain::Real>, NewObject> {
    /// Executes checked ceiling into an independent fixed-binding owner.
    pub fn ceiling(self) -> Result<TensorState<crate::domain::Real>> {
        self.source.unary_operation(UnaryArithmetic::Ceiling)
    }
}
impl ResultWriter<&mut TensorState<crate::domain::Real>, ThisObject> {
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
impl ResultWriter<&TensorState<crate::domain::Real>, &mut TensorState<crate::domain::Real>> {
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

impl ResultWriter<&TensorState<crate::domain::Real>, NewObject> {
    /// Executes checked truncation into an independent fixed-binding owner.
    pub fn truncation(self) -> Result<TensorState<crate::domain::Real>> {
        self.source.unary_operation(UnaryArithmetic::Truncation)
    }
}
impl ResultWriter<&mut TensorState<crate::domain::Real>, ThisObject> {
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
impl ResultWriter<&TensorState<crate::domain::Real>, &mut TensorState<crate::domain::Real>> {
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

impl ResultWriter<&TensorState<crate::domain::Real>, NewObject> {
    /// Executes checked nearest integer into an independent fixed-binding owner.
    pub fn nearest_integer(self) -> Result<TensorState<crate::domain::Real>> {
        self.source.unary_operation(UnaryArithmetic::NearestInteger)
    }
}
impl ResultWriter<&mut TensorState<crate::domain::Real>, ThisObject> {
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
impl ResultWriter<&TensorState<crate::domain::Real>, &mut TensorState<crate::domain::Real>> {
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

impl ResultWriter<&TensorState<crate::domain::Boolean>, NewObject> {
    /// Executes checked logical negation into an independent fixed-binding owner.
    pub fn logical_negation(self) -> Result<TensorState<crate::domain::Boolean>> {
        self.source
            .unary_operation(UnaryArithmetic::LogicalNegation)
    }
}
impl ResultWriter<&mut TensorState<crate::domain::Boolean>, ThisObject> {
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
impl ResultWriter<&TensorState<crate::domain::Boolean>, &mut TensorState<crate::domain::Boolean>> {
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
