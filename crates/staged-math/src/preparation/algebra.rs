//! Explicit-index contractions and reductions, specialized before entry loops.
use super::{element::Element, general::failure, value::ObjectMetadata};
use crate::{
    Error, ErrorKind, Result,
    object::{BindingRelation, PreparedPrimitive, Primitive},
    scalar::{ComplexValue, IntegerBounds},
};
/// Input-axis addresses into free output coordinates followed by contracted coordinates.
#[derive(Debug)]
pub(crate) struct ProductPrimitive {
    pub(crate) native: Option<NativeProduct>,
    pub(crate) preserve_matrix_structure: bool,
    pub(crate) left: Vec<usize>,
    pub(crate) right: Vec<usize>,
    pub(crate) contracted: Vec<usize>,
    pub(crate) conjugate_left: bool,
}
/// Optional typed kernel provider supplied by the mathematical owner.
pub(crate) type NativeProduct =
    fn(&ObjectMetadata, &[ObjectMetadata]) -> Option<Result<PreparedPrimitive>>;
impl Primitive for ProductPrimitive {
    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainSet::NUMERIC
    }

    fn storage(&self) -> crate::object::StorageRule {
        let arguments = self
            .left
            .iter()
            .chain(&self.right)
            .copied()
            .max()
            .map_or(0, |slot| slot + 1);
        if arguments == self.contracted.len() {
            crate::object::StorageRule::Fixed(crate::object::Storage::Dense)
        } else if self.preserve_matrix_structure {
            crate::object::StorageRule::Input(0)
        } else {
            // A free batch/component argument is not the matrix's column space,
            // even if their cardinalities happen to agree. Source storage is unchanged.
            crate::object::StorageRule::InputWithoutMatrixStructure(0)
        }
    }
    fn name(&self) -> &'static str {
        "explicit-axis contraction"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn integer_bounds(&self, inputs: &[Option<IntegerBounds>]) -> Option<IntegerBounds> {
        inputs[0]?
            .binary(inputs[1]?, crate::object::BinaryArithmetic::Multiplication)?
            .summation(
                self.contracted
                    .iter()
                    .try_fold(1usize, |n, k| n.checked_mul(*k))?,
            )
    }
    fn integer_bounds_with_storage(
        &self,
        inputs: &[Option<IntegerBounds>],
        storage: &[crate::object::Storage],
    ) -> Option<IntegerBounds> {
        use crate::object::Storage;
        // Injective selections and permutations of a diagonal owner still have
        // at most one contributing entry per matrix row or column. This proof
        // applies only to matrix products/actions, never a full tensor pairing.
        let matrix_product = self.left == [0, 2] && self.right == [2, 1];
        let matrix_action = self.left == [0, 1] && self.right == [1];
        if self.contracted.len() == 1
            && ((matrix_product || matrix_action) && storage.first() == Some(&Storage::Diagonal)
                || matrix_product && storage.get(1) == Some(&Storage::Diagonal))
        {
            return inputs[0]?
                .binary(inputs[1]?, crate::object::BinaryArithmetic::Multiplication)?
                .summation(usize::from(self.contracted[0] != 0));
        }
        self.integer_bounds(inputs)
    }
    fn intermediate_integer_bounds_with_storage(
        &self,
        inputs: &[Option<IntegerBounds>],
        storage: &[crate::object::Storage],
    ) -> Option<IntegerBounds> {
        self.integer_bounds_with_storage(inputs, storage)
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        if self.left == [0, 2]
            && self.right == [2, 1]
            && self.contracted.len() == 1
            && !self.conjugate_left
            && output.axes.len() == 2
            && let Some(provider) = self.native
            && let Some(kernel) = provider(output, inputs)
        {
            return kernel;
        }
        macro_rules! select {($($r:ty),*)=>{$(if output.representation==std::any::type_name::<$r>(){return product::<$r>(output,self);})*};}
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
            ComplexValue<f64>
        );
        Err(Error::new(
            ErrorKind::Domain,
            "contraction requires a numerical domain",
        ))
    }
}
/// Computes row-major logical strides once, including empty dimensions.
fn strides(lengths: &[usize]) -> Vec<usize> {
    let mut stride = 1usize;
    let mut result = vec![0; lengths.len()];
    for axis in (0..lengths.len()).rev() {
        result[axis] = stride;
        stride = stride.saturating_mul(lengths[axis]);
    }
    result
}
fn offset(
    ordinal: usize,
    lengths: &[usize],
    strides: &[usize],
    input: &[usize],
    input_strides: &[usize],
) -> usize {
    input
        .iter()
        .zip(input_strides)
        .map(|(slot, stride)| ((ordinal / strides[*slot]) % lengths[*slot]) * stride)
        .sum()
}
fn product<R: Element>(
    output: &ObjectMetadata,
    operation: &ProductPrimitive,
) -> Result<PreparedPrimitive> {
    let axes = output.axes.clone();
    let storage = output.storage;
    let free = axes.iter().map(|axis| axis.len()).collect::<Vec<_>>();
    let contraction = operation.contracted.clone();
    let output_len = crate::domain::validate_axes(&axes)?;
    let contraction_len = if output_len == 0 || contraction.contains(&0) {
        0
    } else {
        contraction
            .iter()
            .try_fold(1usize, |size, length| size.checked_mul(*length))
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::Indices,
                    "contraction length exceeds supported metadata",
                )
            })?
    };
    let lengths = free.iter().chain(&contraction).copied().collect::<Vec<_>>();
    let all_strides = strides(&lengths);
    let left = operation.left.clone();
    let right = operation.right.clone();
    let conjugate = operation.conjugate_left;
    let left_lengths = left.iter().map(|slot| lengths[*slot]).collect::<Vec<_>>();
    let left_strides = strides(&left_lengths);
    let right_lengths = right.iter().map(|slot| lengths[*slot]).collect::<Vec<_>>();
    let right_strides = strides(&right_lengths);
    Ok(Box::new(move |context, inputs| {
        let a = inputs[0].storage.read::<R>(context)?;
        let b = inputs[1].storage.read::<R>(context)?;
        #[cfg(feature = "cpu")]
        if !conjugate
            && let Some(result) = super::packed::product::try_product(
                context,
                &axes,
                storage,
                &left,
                &right,
                &contraction,
                &a,
                &b,
            )
        {
            return result;
        }
        produce_native!(R, context, storage, &axes, |values| {
            for output in 0..output_len {
                let mut sum = R::parse_literal("0").map_err(failure)?;
                for contracted in 0..contraction_len {
                    let ordinal = output * contraction_len + contracted;
                    let av = a.get(offset(
                        ordinal,
                        &lengths,
                        &all_strides,
                        &left,
                        &left_strides,
                    ));
                    let av = if conjugate {
                        av.conjugation().map_err(failure)?
                    } else {
                        av
                    };
                    let bv = b.get(offset(
                        ordinal,
                        &lengths,
                        &all_strides,
                        &right,
                        &right_strides,
                    ));
                    let term = av.multiplication(bv).map_err(failure)?;
                    sum = sum.checked_addition(term).map_err(failure)?;
                }
                values.push_checked(sum)?;
            }
            Ok(())
        })
    }))
}
/// Ordered selected-axis sum, retaining the remaining axes in their original order.
#[derive(Debug)]
pub(crate) struct ReductionPrimitive {
    retained: Vec<usize>,
    reduced: Vec<usize>,
    /// Maximum checked additions per output, including every intermediate prefix.
    terms: usize,
    /// A two-axis diagonal owner or injective alias contributes at most once per row/column.
    diagonal_terms: Option<usize>,
}
impl ReductionPrimitive {
    /// Captures shape-only proofs before first representation binding; no values are filled.
    pub(crate) fn new(
        axes: &[crate::domain::Axis],
        retained: Vec<usize>,
        reduced: Vec<usize>,
    ) -> Result<Self> {
        let empty = axes.iter().any(crate::domain::Axis::is_empty);
        let terms = if empty {
            0
        } else {
            reduced
                .iter()
                .try_fold(1usize, |count, axis| count.checked_mul(axes[*axis].len()))
                .ok_or_else(|| {
                    Error::new(
                        ErrorKind::Indices,
                        "summation range proof exceeds supported metadata",
                    )
                })?
        };
        let diagonal_terms = (axes.len() == 2).then(|| {
            if empty {
                0
            } else if reduced.len() == 2 {
                axes[0].len().min(axes[1].len())
            } else {
                1
            }
        });
        Ok(Self {
            retained,
            reduced,
            terms,
            diagonal_terms,
        })
    }
}
impl Primitive for ReductionPrimitive {
    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainSet::NUMERIC
    }

    fn storage(&self) -> crate::object::StorageRule {
        crate::object::StorageRule::Input(0)
    }
    fn name(&self) -> &'static str {
        "selected-axis summation"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn integer_bounds(&self, inputs: &[Option<IntegerBounds>]) -> Option<IntegerBounds> {
        inputs[0]?.summation(self.terms)
    }
    fn integer_bounds_with_storage(
        &self,
        inputs: &[Option<IntegerBounds>],
        storage: &[crate::object::Storage],
    ) -> Option<IntegerBounds> {
        let terms = if storage.first() == Some(&crate::object::Storage::Diagonal) {
            self.diagonal_terms.unwrap_or(self.terms)
        } else {
            self.terms
        };
        inputs[0]?.summation(terms)
    }
    fn intermediate_integer_bounds_with_storage(
        &self,
        inputs: &[Option<IntegerBounds>],
        storage: &[crate::object::Storage],
    ) -> Option<IntegerBounds> {
        self.integer_bounds_with_storage(inputs, storage)
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        macro_rules! select {($($r:ty),*)=>{$(if output.representation==std::any::type_name::<$r>(){return reduction::<$r>(output,&inputs[0],self);})*};}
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
            ComplexValue<f64>
        );
        Err(Error::new(
            ErrorKind::Domain,
            "summation requires a numerical domain",
        ))
    }
}
fn reduction<R: Element>(
    output: &ObjectMetadata,
    input: &ObjectMetadata,
    operation: &ReductionPrimitive,
) -> Result<PreparedPrimitive> {
    let axes = output.axes.clone();
    let storage = output.storage;
    let output_len = crate::domain::validate_axes(&axes)?;
    let order = operation
        .retained
        .iter()
        .chain(&operation.reduced)
        .copied()
        .collect::<Vec<_>>();
    let lengths = order
        .iter()
        .map(|axis| input.axes[*axis].len())
        .collect::<Vec<_>>();
    let all_strides = strides(&lengths);
    let mut inverse = vec![0; order.len()];
    for (slot, source) in order.iter().enumerate() {
        inverse[*source] = slot;
    }
    let input_strides = strides(&input.axes.iter().map(|a| a.len()).collect::<Vec<_>>());
    let input_axes = input.axes.clone();
    let complete = operation.retained.is_empty();
    #[cfg(feature = "cpu")]
    let diagonal_axis = input.axes.len() == 2 && operation.reduced.len() == 1;
    let reduced = if output_len == 0
        || operation
            .reduced
            .iter()
            .any(|axis| input.axes[*axis].is_empty())
    {
        0
    } else {
        operation
            .reduced
            .iter()
            .try_fold(1usize, |size, axis| {
                size.checked_mul(input.axes[*axis].len())
            })
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::Indices,
                    "reduction length exceeds supported metadata",
                )
            })?
    };
    Ok(Box::new(move |context, inputs| {
        let source = inputs[0].storage.read::<R>(context)?;
        produce_native!(R, context, storage, &axes, |values| {
            if complete {
                values.push_checked(super::fold::summation(&source, &input_axes)?)?;
                return Ok(());
            }
            #[cfg(feature = "cpu")]
            if diagonal_axis
                && let Some((support, entries)) = source.canonical_full()
                && support.storage() == crate::object::Storage::Diagonal
            {
                let zero = R::parse_literal("0").map_err(failure)?;
                // Every validated entry plus the additive identity is representable;
                // keep the addition so explicitly stored negative zero follows the fold.
                for &entry in entries {
                    values.push_checked(zero.native_addition(entry))?;
                }
                return Ok(());
            }
            for output in 0..output_len {
                let mut sum = R::parse_literal("0").map_err(failure)?;
                for entry in 0..reduced {
                    let ordinal = offset(
                        output * reduced + entry,
                        &lengths,
                        &all_strides,
                        &inverse,
                        &input_strides,
                    );
                    sum = sum.checked_addition(source.get(ordinal)).map_err(|error| {
                        failure(super::diagnostic::at_local_entry::<R>(
                            error,
                            "summation partial sum",
                            ordinal,
                            &input_axes,
                        ))
                    })?;
                }
                values.push_checked(sum)?;
            }
            Ok(())
        })
    }))
}
/// Explicit broadcasting addresses source axes through declared target slots.
#[derive(Debug)]
pub(crate) struct BroadcastPrimitive(pub(crate) Vec<usize>);
impl Primitive for BroadcastPrimitive {
    fn storage(&self) -> crate::object::StorageRule {
        crate::object::StorageRule::Input(0)
    }
    fn name(&self) -> &'static str {
        "explicit-axis broadcasting"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::SameRepresentation
    }
    fn integer_bounds(&self, inputs: &[Option<IntegerBounds>]) -> Option<IntegerBounds> {
        inputs[0]
    }
    fn lower(&self, output: &ObjectMetadata, _: &[ObjectMetadata]) -> Result<PreparedPrimitive> {
        macro_rules! select {($($r:ty),*)=>{$(if output.representation==std::any::type_name::<$r>(){return broadcast::<$r>(output,&self.0);})*};}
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
        Err(Error::new(
            ErrorKind::Representation,
            "unregistered broadcasting representation",
        ))
    }
}
fn broadcast<R: Element>(output: &ObjectMetadata, slots: &[usize]) -> Result<PreparedPrimitive> {
    let axes = output.axes.clone();
    let storage = output.storage;
    let lengths = axes.iter().map(|a| a.len()).collect::<Vec<_>>();
    let all_strides = strides(&lengths);
    let source_lengths = slots.iter().map(|slot| lengths[*slot]).collect::<Vec<_>>();
    let source_strides = strides(&source_lengths);
    let slots = slots.to_vec();
    let length = crate::domain::validate_axes(&axes)?;
    Ok(Box::new(move |context, inputs| {
        let source = inputs[0].storage.read::<R>(context)?;
        produce_native!(R, context, storage, &axes, |values| {
            for ordinal in 0..length {
                values.push_checked(source.get(offset(
                    ordinal,
                    &lengths,
                    &all_strides,
                    &slots,
                    &source_strides,
                )))?;
            }
            Ok(())
        })
    }))
}
