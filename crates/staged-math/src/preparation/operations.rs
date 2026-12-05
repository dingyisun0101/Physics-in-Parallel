use super::{element::Element, general::failure, value::ObjectMetadata};
use crate::{
    Error, ErrorKind, Result,
    object::{
        BinaryArithmetic as Binary, BindingRelation, PreparedPrimitive, Primitive,
        UnaryArithmetic as Unary,
    },
    scalar::{ComplexValue, Representation},
};

/// Same-domain entrywise arithmetic, optionally acting by one scalar operand.
#[derive(Debug)]
pub(crate) struct BinaryPrimitive {
    pub(crate) operation: Binary,
    pub(crate) scalar_right: bool,
}
/// Same-domain unary arithmetic, after capability admission by the frontend.
#[derive(Debug)]
pub(crate) struct UnaryPrimitive(pub(crate) Unary);
/// An independent copy preserves the mathematical domain and representation.
#[derive(Debug)]
pub(crate) struct CopyPrimitive;
/// Explicit conversion introduces a new object's independently selected binding.
#[derive(Debug)]
pub(crate) struct CastPrimitive {
    target: &'static str,
    exact: bool,
    preserve_integer_bounds: bool,
}
impl CastPrimitive {
    pub(crate) fn new<T: Representation>(exact: bool) -> Self {
        Self {
            target: std::any::type_name::<T>(),
            exact,
            preserve_integer_bounds: std::any::TypeId::of::<T::Domain>()
                == std::any::TypeId::of::<crate::domain::Integer>(),
        }
    }
}
/// Axis permutation is a regular alias, not a numerical copy.
#[cfg(feature = "tensor")]
#[derive(Debug)]
pub(crate) struct PermutationPrimitive(pub(crate) Vec<usize>);

/// Whole-object representation dispatch; the selected loop is monomorphized.
macro_rules! dispatch_types {($output:ident,$kind:ident,$body:expr; $($native:ty),*)=>{{
    $(if $output.representation==std::any::type_name::<$native>(){type $kind=$native;return $body;})*
    Err(Error::new(ErrorKind::Representation,"unregistered arithmetic representation"))
}};}
macro_rules! dispatch {($output:ident,$kind:ident,$body:expr)=>{
    dispatch_types!($output,$kind,$body; i8,i16,i32,i64,i128,isize,u8,u16,u32,u64,u128,usize,f32,f64,ComplexValue<f32>,ComplexValue<f64>,bool)
};}

impl Primitive for BinaryPrimitive {
    #[cfg(all(feature = "cuda", feature = "tensor"))]
    fn elementwise(&self) -> Option<crate::object::ElementwiseMeaning> {
        self.scalar_right
            .then_some(crate::object::ElementwiseMeaning::ScalarBinary(
                self.operation,
            ))
    }

    #[cfg(feature = "cuda")]
    fn cuda_lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<Option<crate::preparation::PreparedCudaPrimitive>> {
        super::cuda::binary(self.operation, self.scalar_right, output, inputs)
    }

    fn result_domains(&self) -> crate::domain::DomainSet {
        self.operation.domains()
    }

    fn storage(&self) -> crate::object::StorageRule {
        crate::object::StorageRule::Input(0)
    }
    fn integer_bounds(
        &self,
        inputs: &[Option<crate::scalar::IntegerBounds>],
    ) -> Option<crate::scalar::IntegerBounds> {
        inputs[0]?.binary(inputs[1]?, self.operation)
    }
    fn name(&self) -> &'static str {
        match self.operation {
            Binary::Addition => "addition",
            Binary::Subtraction => "subtraction",
            Binary::Multiplication => "multiplication",
            Binary::Division => "division",
            Binary::FloorDivision => "floor division",
            Binary::EuclideanDivision => "Euclidean division",
            Binary::EuclideanRemainder => "Euclidean remainder",
            Binary::Conjunction => "logical conjunction",
            Binary::Disjunction => "logical disjunction",
        }
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        if self.scalar_right {
            if !inputs[1].axes.is_empty() {
                return Err(Error::new(
                    ErrorKind::Indices,
                    "scalar action requires an order-zero right operand",
                ));
            }
        } else {
            crate::domain::compatible_axes(&inputs[0].axes, &inputs[1].axes)?;
        }
        let scalar = self.scalar_right;
        dispatch!(
            output,
            R,
            match self.operation {
                Binary::Addition => binary::<R, { Binary::Addition as u8 }>(output, scalar),
                Binary::Subtraction => binary::<R, { Binary::Subtraction as u8 }>(output, scalar),
                Binary::Multiplication =>
                    binary::<R, { Binary::Multiplication as u8 }>(output, scalar),
                Binary::Division => binary::<R, { Binary::Division as u8 }>(output, scalar),
                Binary::FloorDivision =>
                    binary::<R, { Binary::FloorDivision as u8 }>(output, scalar),
                Binary::EuclideanDivision =>
                    binary::<R, { Binary::EuclideanDivision as u8 }>(output, scalar),
                Binary::EuclideanRemainder =>
                    binary::<R, { Binary::EuclideanRemainder as u8 }>(output, scalar),
                Binary::Conjunction => binary::<R, { Binary::Conjunction as u8 }>(output, scalar),
                Binary::Disjunction => binary::<R, { Binary::Disjunction as u8 }>(output, scalar),
            }
        )
    }
}
/// Selects addressing once; dense loops never interpret logical strides per entry.
fn binary<R: Element, const OP: u8>(
    output: &ObjectMetadata,
    scalar: bool,
) -> Result<PreparedPrimitive> {
    let axes = output.axes.clone();
    let storage = output.storage;
    Ok(Box::new(move |context, inputs| {
        let left = inputs[0].storage.read::<R>(context)?;
        let right = inputs[1].storage.read::<R>(context)?;
        if scalar && OP == Binary::Division as u8 && right.get(0).is_zero() {
            return Err(failure(Error::new(
                ErrorKind::Domain,
                "scalar division requires a nonzero divisor",
            )));
        }
        // A concrete source proof plus a closed scalar range can avoid a scan;
        // otherwise every produced output is checked before publication.
        if R::VALIDATE_REAL_BATCH
            && storage == crate::object::Storage::Dense
            && let Some(left) = left.contiguous()
            && (scalar || right.contiguous().is_some())
        {
            let scalar_value = scalar.then(|| right.get(0));
            let reciprocal = scalar_value
                .filter(|_| OP == Binary::Division as u8)
                .and_then(R::exact_real_reciprocal);
            let check = scalar_value.is_none_or(|value| value.real_scalar_needs_check::<OP>());
            return super::runtime::ResidentStorage::native_with_matching_layout::<R>(
                context,
                &axes,
                &inputs[0].storage,
                |values| {
                    let fused = if let Some(reciprocal) = reciprocal {
                        R::real_binary_batch::<{ Binary::Multiplication as u8 }>(
                            left,
                            &[],
                            Some(reciprocal),
                            values,
                            check,
                        )
                    } else {
                        R::real_binary_batch::<OP>(
                            left,
                            right.contiguous().unwrap_or(&[]),
                            scalar_value,
                            values,
                            check,
                        )
                    };
                    if fused.is_none() {
                        if let Some(right_value) = scalar_value {
                            if let Some(reciprocal) = reciprocal {
                                values.extend(left.iter().map(|value| {
                                    value.real_binary_candidate::<{ Binary::Multiplication as u8 }>(
                                        reciprocal,
                                    )
                                }));
                            } else {
                                values.extend(
                                    left.iter().map(|value| {
                                        value.real_binary_candidate::<OP>(right_value)
                                    }),
                                );
                            }
                        } else {
                            values.extend(
                                left.iter()
                                    .zip(right.contiguous().expect("admitted contiguous operand"))
                                    .map(|(a, b)| a.real_binary_candidate::<OP>(*b)),
                            );
                        }
                    }
                    let valid = fused.unwrap_or_else(|| {
                        !check
                            || values
                                .iter()
                                .fold(true, |valid, value| valid & value.valid_real_candidate())
                    });
                    if !valid {
                        let entry = values
                            .iter()
                            .position(|value| !value.valid_real_candidate())
                            .expect("failed real batch validation");
                        let error = binary_entry::<R, OP>(
                            left[entry],
                            right.get(if scalar { 0 } else { entry }),
                        )
                        .expect_err("nonfinite candidate requires a checked error");
                        return Err(failure(super::diagnostic::at_local_entry::<R>(
                            error,
                            "entrywise arithmetic",
                            entry,
                            &axes,
                        )));
                    }
                    Ok(())
                },
            );
        }
        produce_native!(R, context, storage, &axes, |values| {
            let mut evaluate = |entry, a, b| {
                values.push_checked(binary_entry::<R, OP>(a, b).map_err(|error| {
                    failure(super::diagnostic::at_local_entry::<R>(
                        error,
                        "entrywise arithmetic",
                        entry,
                        &axes,
                    ))
                })?)?;
                Ok::<(), staged_compute::Error>(())
            };
            if scalar {
                let value = right.get(0);
                if let Some(left) = left.contiguous() {
                    for (entry, left) in left.iter().enumerate() {
                        evaluate(entry, *left, value)?;
                    }
                } else {
                    for (entry, left) in left.iter().enumerate() {
                        evaluate(entry, left, value)?;
                    }
                }
            } else if let (Some(left), Some(right)) = (left.contiguous(), right.contiguous()) {
                for (entry, (left, right)) in left.iter().zip(right).enumerate() {
                    evaluate(entry, *left, *right)?;
                }
            } else {
                for (entry, (left, right)) in left.iter().zip(right.iter()).enumerate() {
                    evaluate(entry, left, right)?;
                }
            }
            Ok(())
        })
    }))
}
/// Const operation selection folds out of each monomorphized scalar loop.
#[inline]
fn binary_entry<R: Element, const OP: u8>(left: R, right: R) -> Result<R> {
    if OP == Binary::Addition as u8 {
        left.checked_addition(right)
    } else if OP == Binary::Subtraction as u8 {
        left.subtraction(right)
    } else if OP == Binary::Multiplication as u8 {
        left.multiplication(right)
    } else if OP == Binary::Division as u8 {
        left.division(right)
    } else if OP == Binary::FloorDivision as u8 {
        left.floor_division(right)
    } else if OP == Binary::EuclideanDivision as u8 {
        left.euclidean_division(right)
    } else if OP == Binary::EuclideanRemainder as u8 {
        left.euclidean_remainder(right)
    } else if OP == Binary::Conjunction as u8 {
        left.conjunction(right)
    } else {
        left.disjunction(right)
    }
}
impl Primitive for UnaryPrimitive {
    #[cfg(all(feature = "cuda", feature = "tensor"))]
    fn elementwise(&self) -> Option<crate::object::ElementwiseMeaning> {
        Some(crate::object::ElementwiseMeaning::Unary(self.0))
    }

    #[cfg(feature = "cuda")]
    fn cuda_lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<Option<crate::preparation::PreparedCudaPrimitive>> {
        super::cuda::unary(self.0, output, inputs)
    }

    fn result_domains(&self) -> crate::domain::DomainSet {
        self.0.domains()
    }

    fn storage(&self) -> crate::object::StorageRule {
        crate::object::StorageRule::Input(0)
    }
    fn integer_bounds(
        &self,
        inputs: &[Option<crate::scalar::IntegerBounds>],
    ) -> Option<crate::scalar::IntegerBounds> {
        match self.0 {
            Unary::Negation => inputs[0]?.negation(),
            Unary::AbsoluteValue => inputs[0]?.absolute_value(),
            Unary::SquaredMagnitude => inputs[0]?.squared_magnitude(),
            Unary::Conjugation => inputs[0],
            _ => None,
        }
    }
    fn name(&self) -> &'static str {
        match self.0 {
            Unary::Negation => "negation",
            Unary::Conjugation => "conjugation",
            Unary::AbsoluteValue => "absolute value",
            Unary::SquareRoot => "principal square root",
            Unary::Floor => "floor",
            Unary::Ceiling => "ceiling",
            Unary::Truncation => "truncation",
            Unary::NearestInteger => "nearest integer",
            Unary::LogicalNegation => "logical negation",
            Unary::SquaredMagnitude => "squared magnitude",
        }
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn lower(&self, output: &ObjectMetadata, _: &[ObjectMetadata]) -> Result<PreparedPrimitive> {
        dispatch!(
            output,
            R,
            match self.0 {
                Unary::Negation => unary::<R, { Unary::Negation as u8 }>(output),
                Unary::Conjugation => unary::<R, { Unary::Conjugation as u8 }>(output),
                Unary::AbsoluteValue => unary::<R, { Unary::AbsoluteValue as u8 }>(output),
                Unary::SquareRoot => unary::<R, { Unary::SquareRoot as u8 }>(output),
                Unary::Floor => unary::<R, { Unary::Floor as u8 }>(output),
                Unary::Ceiling => unary::<R, { Unary::Ceiling as u8 }>(output),
                Unary::Truncation => unary::<R, { Unary::Truncation as u8 }>(output),
                Unary::NearestInteger => unary::<R, { Unary::NearestInteger as u8 }>(output),
                Unary::LogicalNegation => unary::<R, { Unary::LogicalNegation as u8 }>(output),
                Unary::SquaredMagnitude => unary::<R, { Unary::SquaredMagnitude as u8 }>(output),
            }
        )
    }
}
fn unary<R: Element, const OP: u8>(output: &ObjectMetadata) -> Result<PreparedPrimitive> {
    let axes = output.axes.clone();
    let storage = output.storage;
    Ok(Box::new(move |context, inputs| {
        let source = inputs[0].storage.read::<R>(context)?;
        #[cfg(all(feature = "tensor", feature = "cpu"))]
        let finite_square_proof =
            OP == Unary::SquaredMagnitude as u8 && source.squares_are_known_finite();
        #[cfg(not(all(feature = "tensor", feature = "cpu")))]
        let finite_square_proof = false;
        if R::VALIDATE_REAL_BATCH
            && storage == crate::object::Storage::Dense
            && let Some(source) = source.contiguous()
        {
            return super::runtime::ResidentStorage::native_with_matching_layout::<R>(
                context,
                &axes,
                &inputs[0].storage,
                |values| {
                    let check = R::real_unary_needs_check::<OP>() && !finite_square_proof;
                    let fused = R::real_unary_batch::<OP>(source, values, check);
                    if fused.is_none() {
                        values.extend(
                            source
                                .iter()
                                .map(|value| value.real_unary_candidate::<OP>()),
                        );
                    }
                    let valid = fused.unwrap_or_else(|| {
                        !check
                            || values
                                .iter()
                                .fold(true, |valid, value| valid & value.valid_real_candidate())
                    });
                    if !valid {
                        let entry = values
                            .iter()
                            .position(|value| !value.valid_real_candidate())
                            .expect("failed real batch validation");
                        let error = unary_entry::<R, OP>(source[entry])
                            .expect_err("nonfinite candidate requires a checked error");
                        return Err(failure(super::diagnostic::at_local_entry::<R>(
                            error,
                            "unary arithmetic",
                            entry,
                            &axes,
                        )));
                    }
                    Ok(())
                },
            );
        }
        #[cfg(all(feature = "tensor", feature = "cpu"))]
        if OP != Unary::LogicalNegation as u8
            && let Some((support, canonical)) = source.canonical_full()
            && let Some(result) = super::packed::map_canonical(
                context,
                storage,
                &axes,
                support,
                canonical,
                |entry, value| {
                    unary_entry::<R, OP>(value).map_err(|error| {
                        failure(super::diagnostic::at_local_entry::<R>(
                            error,
                            "entrywise unary operation",
                            entry,
                            &axes,
                        ))
                    })
                },
            )
        {
            return result;
        }
        #[cfg(all(feature = "tensor", feature = "cpu"))]
        if OP != Unary::LogicalNegation as u8
            && let Some(result) = super::packed::map_structural_zeros(
                context,
                storage,
                &axes,
                &source,
                |entry, value| {
                    unary_entry::<R, OP>(value).map_err(|error| {
                        failure(super::diagnostic::at_local_entry::<R>(
                            error,
                            "entrywise unary operation",
                            entry,
                            &axes,
                        ))
                    })
                },
            )
        {
            return result;
        }
        produce_native!(R, context, storage, &axes, |values| {
            let mut evaluate = |entry, value| {
                values.push_checked(unary_entry::<R, OP>(value).map_err(|error| {
                    failure(super::diagnostic::at_local_entry::<R>(
                        error,
                        "unary arithmetic",
                        entry,
                        &axes,
                    ))
                })?)?;
                Ok::<(), staged_compute::Error>(())
            };
            if let Some(source) = source.contiguous() {
                for (entry, value) in source.iter().enumerate() {
                    evaluate(entry, *value)?;
                }
            } else {
                for (entry, value) in source.iter().enumerate() {
                    evaluate(entry, value)?;
                }
            }
            Ok(())
        })
    }))
}
#[inline]
fn unary_entry<R: Element, const OP: u8>(value: R) -> Result<R> {
    if OP == Unary::Negation as u8 {
        value.negation()
    } else if OP == Unary::Conjugation as u8 {
        value.conjugation()
    } else if OP == Unary::AbsoluteValue as u8 {
        value.absolute_value()
    } else if OP == Unary::SquareRoot as u8 {
        value.square_root()
    } else if OP == Unary::Floor as u8 {
        value.floor_value()
    } else if OP == Unary::Ceiling as u8 {
        value.ceiling_value()
    } else if OP == Unary::Truncation as u8 {
        value.truncation()
    } else if OP == Unary::NearestInteger as u8 {
        value.nearest_integer()
    } else if OP == Unary::SquaredMagnitude as u8 {
        value.multiplication(value)
    } else {
        value.logical_negation()
    }
}
impl Primitive for CopyPrimitive {
    #[cfg(all(feature = "cuda", feature = "tensor"))]
    fn elementwise(&self) -> Option<crate::object::ElementwiseMeaning> {
        Some(crate::object::ElementwiseMeaning::Unary(Unary::Conjugation))
    }

    #[cfg(feature = "cuda")]
    fn cuda_lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<Option<crate::preparation::PreparedCudaPrimitive>> {
        super::cuda::copy(output, inputs)
    }

    fn storage(&self) -> crate::object::StorageRule {
        crate::object::StorageRule::Input(0)
    }
    fn integer_bounds(
        &self,
        inputs: &[Option<crate::scalar::IntegerBounds>],
    ) -> Option<crate::scalar::IntegerBounds> {
        inputs[0]
    }
    fn name(&self) -> &'static str {
        "independent numerical copy"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn lower(&self, output: &ObjectMetadata, _: &[ObjectMetadata]) -> Result<PreparedPrimitive> {
        dispatch!(output, R, copy::<R>(output))
    }
}
fn copy<R: Element>(output: &ObjectMetadata) -> Result<PreparedPrimitive> {
    let axes = output.axes.clone();
    let storage = output.storage;
    Ok(Box::new(move |context, inputs| {
        #[cfg(all(feature = "tensor", feature = "cpu"))]
        if let Some(result) = inputs[0]
            .storage
            .copy_canonical::<R>(context, &axes, storage)
        {
            return result;
        }
        let source = inputs[0].storage.read::<R>(context)?;
        #[cfg(feature = "cpu")]
        if storage == crate::object::Storage::Dense {
            return super::runtime::ResidentStorage::native_with_matching_layout::<R>(
                context,
                &axes,
                &inputs[0].storage,
                |values| {
                    if !source.append_dense_blocks(values) {
                        values.extend(source.iter());
                    }
                    Ok(())
                },
            );
        }
        #[cfg(all(feature = "sparse", feature = "cpu"))]
        if storage == crate::object::Storage::Sparse
            && let Some(entries) = source.sparse_full()
        {
            return super::sparse::produce_sorted::<R>(context, &axes, entries.len(), |values| {
                values.extend_from_slice(entries);
                Ok(())
            });
        }
        produce_native!(R, context, storage, &axes, |values| {
            if let Some(source) = source.contiguous() {
                values.extend_from_slice_checked(source)?;
            } else {
                values.extend_checked(source.iter())?;
            }
            Ok(())
        })
    }))
}
impl Primitive for CastPrimitive {
    fn storage(&self) -> crate::object::StorageRule {
        crate::object::StorageRule::Input(0)
    }
    fn integer_bounds(
        &self,
        inputs: &[Option<crate::scalar::IntegerBounds>],
    ) -> Option<crate::scalar::IntegerBounds> {
        if self.preserve_integer_bounds {
            inputs[0]
        } else {
            None
        }
    }
    fn name(&self) -> &'static str {
        "explicit representation conversion"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::Independent
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        if output.representation != self.target {
            return Err(Error::new(
                ErrorKind::Representation,
                "explicit conversion target conflicts with the result's binding",
            ));
        }
        dispatch!(output, R, cast::<R>(output, &inputs[0], self.exact))
    }
}
/// The concrete target chooses a concrete source once; neither loop uses erased scalar values.
pub(super) trait CastTarget: Element {
    fn lower(
        output: &ObjectMetadata,
        input: &ObjectMetadata,
        exact: bool,
    ) -> Result<PreparedPrimitive>;
}
macro_rules! cast_targets{($($target:ty),*)=>{$(impl CastTarget for $target{
    fn lower(output:&ObjectMetadata,input:&ObjectMetadata,exact:bool)->Result<PreparedPrimitive>{
        dispatch_source!(output,input,exact,$target; i8,i16,i32,i64,i128,isize,u8,u16,u32,u64,u128,usize,f32,f64,ComplexValue<f32>,ComplexValue<f64>,bool)
    }
})*};}
macro_rules! dispatch_source{($output:ident,$input:ident,$exact:ident,$target:ty;$($source:ty),*)=>{{
    $(if $input.representation==std::any::type_name::<$source>(){return cast_entries::<$source,$target>($output,$exact);})*
    Err(Error::new(ErrorKind::Representation,"unregistered conversion source"))
}};}
cast_targets!(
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
pub(super) fn cast<T: CastTarget>(
    output: &ObjectMetadata,
    input: &ObjectMetadata,
    exact: bool,
) -> Result<PreparedPrimitive> {
    T::lower(output, input, exact)
}
fn cast_entries<S, T>(output: &ObjectMetadata, exact: bool) -> Result<PreparedPrimitive>
where
    S: Element + crate::scalar::ExplicitConversion<T>,
    T: Element + crate::scalar::ExplicitConversion<S>,
{
    let axes = output.axes.clone();
    let storage = output.storage;
    Ok(Box::new(move |context, inputs| {
        let source = inputs[0].storage.read::<S>(context)?;
        let convert = |entry, original: S| {
            let converted = T::convert_explicitly(original).map_err(|error| {
                failure(super::diagnostic::at_local_entry::<T>(
                    error,
                    "explicit conversion",
                    entry,
                    &axes,
                ))
            })?;
            if exact && !S::convert_explicitly(converted).is_ok_and(|restored| restored == original)
            {
                return Err(failure(super::diagnostic::at_local_entry::<T>(
                    Error::new(
                        ErrorKind::Inexact,
                        "conversion changes the mathematical value",
                    ),
                    "explicit conversion",
                    entry,
                    &axes,
                )));
            }
            Ok(converted)
        };
        #[cfg(all(feature = "tensor", feature = "cpu"))]
        if let Some((support, canonical)) = source.canonical_full()
            && let Some(result) =
                super::packed::map_canonical(context, storage, &axes, support, canonical, convert)
        {
            return result;
        }
        produce_native!(T, context, storage, &axes, |values| {
            for (entry, original) in source.iter().enumerate() {
                values.push_checked(convert(entry, original)?)?;
            }
            Ok(())
        })
    }))
}
#[cfg(feature = "tensor")]
impl Primitive for PermutationPrimitive {
    fn storage(&self) -> crate::object::StorageRule {
        crate::object::StorageRule::Input(0)
    }
    fn permutation_alias(&self) -> Option<&[usize]> {
        Some(&self.0)
    }
    fn integer_bounds(
        &self,
        inputs: &[Option<crate::scalar::IntegerBounds>],
    ) -> Option<crate::scalar::IntegerBounds> {
        inputs[0]
    }
    fn name(&self) -> &'static str {
        "axis permutation"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn lower(&self, _: &ObjectMetadata, _: &[ObjectMetadata]) -> Result<PreparedPrimitive> {
        let order = self.0.clone();
        Ok(Box::new(move |_, inputs| {
            Ok(inputs[0].storage.permuted(&order))
        }))
    }
}

/// A Kronecker delta matrix, lowered only after its element representation is bound.
#[cfg(feature = "tensor")]
#[derive(Debug)]
pub(crate) struct IdentityMatrix;
#[cfg(feature = "tensor")]
impl Primitive for IdentityMatrix {
    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainSet::NUMERIC
    }

    fn name(&self) -> &'static str {
        "identity matrix initialization"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::Independent
    }
    fn lower(&self, output: &ObjectMetadata, _: &[ObjectMetadata]) -> Result<PreparedPrimitive> {
        if output.axes.len() != 2 || output.axes[0].index_set() != output.axes[1].index_set() {
            return Err(Error::new(
                ErrorKind::Indices,
                "identity matrix requires identical row and column index sets",
            ));
        }
        dispatch!(output, R, identity::<R>(output))
    }
}
#[cfg(feature = "tensor")]
fn identity<R: Element>(output: &ObjectMetadata) -> Result<PreparedPrimitive> {
    let axes = output.axes.clone();
    let storage = output.storage;
    let count = crate::domain::validate_axes(&axes)?;
    let n = axes[0].len();
    Ok(Box::new(move |context, _| {
        produce_native!(R, context, storage, &axes, |values| {
            let zero = R::parse_literal("0").map_err(failure)?;
            let one = R::parse_literal("1").map_err(failure)?;
            values.resize_checked(count, zero)?;
            for entry in 0..n {
                values.set_checked(entry * n + entry, one)?;
            }
            Ok(())
        })
    }))
}

/// Explicit physical conversion creates another owner, preserving the numerical representation.
#[cfg(feature = "tensor")]
#[derive(Debug)]
pub(crate) struct StorageCopyPrimitive(pub(crate) crate::object::Storage);
#[cfg(feature = "tensor")]
impl Primitive for StorageCopyPrimitive {
    fn name(&self) -> &'static str {
        "explicit storage conversion"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn storage(&self) -> crate::object::StorageRule {
        crate::object::StorageRule::Fixed(self.0)
    }
    fn integer_bounds(
        &self,
        inputs: &[Option<crate::scalar::IntegerBounds>],
    ) -> Option<crate::scalar::IntegerBounds> {
        inputs[0]
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        CopyPrimitive.prepare(output, inputs)
    }
}
