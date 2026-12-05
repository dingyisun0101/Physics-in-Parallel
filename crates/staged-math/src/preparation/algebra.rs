//! Explicit-index contractions and reductions, specialized before entry loops.
#[cfg(feature = "cpu")]
use super::general::failure;
use super::{element::Element, value::ObjectMetadata};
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
    #[cfg(feature = "cuda")]
    fn cuda_lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<Option<crate::preparation::PreparedCudaPrimitive>> {
        // Every registered contraction/product provider requires a dense
        // result. Reject other storage before constructing provider alternatives.
        if output.storage != crate::object::Storage::Dense {
            return Ok(None);
        }
        if self.native.is_some()
            && !self.conjugate_left
            && self.contracted.len() == 1
            && ((self.left == [0, 2] && self.right == [2, 1] && output.axes.len() == 2)
                || (self.left == [0, 1] && self.right == [1] && output.axes.len() == 1))
            && let Some(provider) = super::cuda::matrix_product(output, inputs, self.contracted[0])?
        {
            return Ok(Some(provider));
        }
        #[cfg(feature = "sparse")]
        if !self.conjugate_left
            && self.contracted.len() == 1
            && ((self.left == [0, 2] && self.right == [2, 1] && output.axes.len() == 2)
                || (self.left == [0, 1] && self.right == [1] && output.axes.len() == 1))
            && let Some(provider) = super::cuda::sparse::prepare(output, inputs)?
        {
            return Ok(Some(provider));
        }
        super::cuda::algebra::contraction(
            output,
            inputs,
            &self.left,
            &self.right,
            &self.contracted,
            self.conjugate_left,
        )
    }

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
        if ((self.left == [0, 2] && self.right == [2, 1] && output.axes.len() == 2)
            || (self.left == [0, 1] && self.right == [1] && output.axes.len() == 1))
            && self.contracted.len() == 1
            && !self.conjugate_left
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
/// Matrix-shaped signatures do not need general Cartesian stride vectors.
/// Storage-specific kernels and logical aliases share this fixed typed closure.
fn product<R: Element>(
    output: &ObjectMetadata,
    operation: &ProductPrimitive,
) -> Result<PreparedPrimitive> {
    #[cfg(feature = "cpu")]
    if !operation.conjugate_left && operation.contracted.len() == 1 {
        let matrix =
            operation.left == [0, 2] && operation.right == [2, 1] && output.axes.len() == 2;
        let vector = operation.left == [0, 1] && operation.right == [1] && output.axes.len() == 1;
        if matrix || vector {
            let output = output.clone();
            let inner = operation.contracted[0];
            let rows = output.axes[0].len();
            let columns = if matrix { output.axes[1].len() } else { 1 };
            let length = crate::domain::validate_axes(&output.axes)?;
            return Ok(Box::new(move |context, inputs| {
                let zero = R::storage_default();
                if length == 0 || inner == 0 {
                    return produce_native!(R, context, output.storage, &output.axes, |values| {
                        values.resize_checked(length, zero)?;
                        Ok(())
                    });
                }
                let a = inputs[0].storage.read::<R>(context)?;
                let b = inputs[1].storage.read::<R>(context)?;
                let (left, right): (&[usize], &[usize]) = if matrix {
                    (&[0, 2], &[2, 1])
                } else {
                    (&[0, 1], &[1])
                };
                if let Some(result) = super::packed::product::try_product(
                    context,
                    &output.axes,
                    output.storage,
                    left,
                    right,
                    &[inner],
                    &a,
                    &b,
                ) {
                    return result;
                }
                if let Some(result) = super::matrix_kernel::try_product(
                    context,
                    &output.axes,
                    output.storage,
                    left,
                    right,
                    &[inner],
                    &a,
                    &b,
                ) {
                    return result;
                }
                // Arbitrary regular aliases use the same logical matrix order,
                // without allocating generic free/contracted stride machinery.
                produce_native!(R, context, output.storage, &output.axes, |values| {
                    for row in 0..rows {
                        for column in 0..columns {
                            let mut sum = zero;
                            for term in 0..inner {
                                sum = super::matrix_kernel::accumulate(
                                    sum,
                                    a.get(row * inner + term),
                                    b.get(if matrix {
                                        term * columns + column
                                    } else {
                                        term
                                    }),
                                )
                                .map_err(failure)?;
                            }
                            values.push_checked(super::matrix_kernel::checked_result(
                                sum,
                                row * columns + column,
                                &output.axes,
                            )?)?;
                        }
                    }
                    Ok(())
                })
            }));
        }
    }
    #[cfg(feature = "cpu")]
    if let Some(shape) = super::contraction_shape::ContractionShape::new(output, operation) {
        let output = output.clone();
        return Ok(Box::new(move |context, inputs| {
            let a = inputs[0].storage.read::<R>(context)?;
            let b = inputs[1].storage.read::<R>(context)?;
            if output.storage == crate::object::Storage::Dense
                && let (Some(a), Some(b)) = (a.contiguous(), b.contiguous())
            {
                return super::dense_contraction::product(context, &output.axes, a, b, shape);
            }
            let zero = R::storage_default();
            produce_native!(R, context, output.storage, &output.axes, |values| {
                for batch in 0..shape.batches {
                    for row in 0..shape.rows {
                        for column in 0..shape.columns {
                            let mut sum = zero;
                            for term in 0..shape.inner {
                                let a = a.get((batch * shape.rows + row) * shape.inner + term);
                                let b =
                                    b.get((batch * shape.inner + term) * shape.columns + column);
                                sum = sum
                                    .checked_addition(a.multiplication(b).map_err(failure)?)
                                    .map_err(failure)?;
                            }
                            values.push_checked(sum)?;
                        }
                    }
                }
                Ok(())
            })
        }));
    }
    general_product::<R>(output, operation)
}
fn general_product<R: Element>(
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
    let left = operation.left.clone();
    let right = operation.right.clone();
    let conjugate = operation.conjugate_left;
    let plan = super::index_iteration::IndexPlan::new(&free, &contraction, &left, &right)?;
    Ok(Box::new(move |context, inputs| {
        if output_len == 0 || contraction_len == 0 {
            return produce_native!(R, context, storage, &axes, |values| {
                values.resize_checked(output_len, R::storage_default())?;
                Ok(())
            });
        }
        let a = inputs[0].storage.read::<R>(context)?;
        let b = inputs[1].storage.read::<R>(context)?;
        #[cfg(feature = "cpu")]
        if !conjugate
            && contraction.is_empty()
            && super::dense_algebra::dense(storage)
            && left.iter().copied().eq(0..left.len())
            && right
                .iter()
                .copied()
                .eq(left.len()..left.len() + right.len())
            && let (Some(a), Some(b)) = (a.contiguous(), b.contiguous())
        {
            return super::dense_algebra::tensor_product(context, &axes, a, b);
        }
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
        #[cfg(feature = "cpu")]
        if !conjugate
            && let Some(result) = super::matrix_kernel::try_product(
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
            if let (Some(a), Some(b)) = (a.contiguous(), b.contiguous()) {
                plan.product::<R, _>(
                    |index| a[index],
                    |index| b[index],
                    output_len,
                    conjugate,
                    &axes,
                    values,
                )
            } else {
                plan.product::<R, _>(
                    |index| a.get(index),
                    |index| b.get(index),
                    output_len,
                    conjugate,
                    &axes,
                    values,
                )
            }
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
    #[cfg(feature = "cuda")]
    fn cuda_lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<Option<crate::preparation::PreparedCudaPrimitive>> {
        super::cuda::algebra::reduction(output, inputs, &self.retained, &self.reduced, self.terms)
    }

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
    let mut inverse = vec![0; order.len()];
    for (slot, source) in order.iter().enumerate() {
        inverse[*source] = slot;
    }
    let free_lengths = axes
        .iter()
        .map(crate::domain::Axis::len)
        .collect::<Vec<_>>();
    let contracted_lengths = operation
        .reduced
        .iter()
        .map(|axis| input.axes[*axis].len())
        .collect::<Vec<_>>();
    let plan =
        super::index_iteration::IndexPlan::new(&free_lengths, &contracted_lengths, &inverse, &[])?;
    let input_axes = input.axes.clone();
    #[cfg(feature = "cpu")]
    let suffix = operation
        .reduced
        .last()
        .filter(|_| {
            operation
                .reduced
                .windows(2)
                .all(|pair| pair[1] == pair[0] + 1)
        })
        .and_then(|last| {
            input.axes[last + 1..]
                .iter()
                .try_fold(1usize, |n, axis| n.checked_mul(axis.len()))
        });
    let complete = operation.retained.is_empty();
    #[cfg(feature = "cpu")]
    let diagonal_axis = input.axes.len() == 2 && operation.reduced.len() == 1;
    #[cfg(feature = "cpu")]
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
        #[cfg(feature = "cpu")]
        if !complete
            && output_len > 0
            && suffix.is_some()
            && super::dense_algebra::dense(storage)
            && let Some(source) = source.contiguous()
        {
            return super::dense_algebra::reduction(
                context,
                &axes,
                &input_axes,
                source,
                output_len,
                reduced,
                suffix.expect("consecutive contracted arguments"),
            );
        }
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
                let zero = R::storage_default();
                // Every validated entry plus the additive identity is representable;
                // keep the addition so explicitly stored negative zero follows the fold.
                for &entry in entries {
                    values.push_checked(zero.native_addition(entry))?;
                }
                return Ok(());
            }
            if let Some(source) = source.contiguous() {
                plan.dense_summation::<R, _>(source, output_len, &input_axes, values)
            } else {
                plan.summation::<R, _>(|index| source.get(index), output_len, &input_axes, values)
            }
        })
    }))
}
/// Explicit broadcasting addresses source axes through declared target slots.
#[derive(Debug)]
pub(crate) struct BroadcastPrimitive(pub(crate) Vec<usize>);
impl Primitive for BroadcastPrimitive {
    #[cfg(feature = "cuda")]
    fn cuda_lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<Option<crate::preparation::PreparedCudaPrimitive>> {
        super::cuda::algebra::broadcast(output, inputs, &self.0)
    }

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
    let plan = super::index_iteration::IndexPlan::new(&lengths, &[], slots, &[])?;
    let length = crate::domain::validate_axes(&axes)?;
    #[cfg(feature = "cpu")]
    let consecutive = slots.windows(2).all(|pair| pair[1] == pair[0] + 1);
    #[cfg(feature = "cpu")]
    let prefix = if consecutive && length != 0 {
        lengths[..slots.first().copied().unwrap_or(0)]
            .iter()
            .product()
    } else {
        0
    };
    #[cfg(feature = "cpu")]
    let suffix = if consecutive && length != 0 {
        lengths[slots.last().map_or(0, |slot| slot + 1)..]
            .iter()
            .product()
    } else {
        0
    };
    Ok(Box::new(move |context, inputs| {
        let source = inputs[0].storage.read::<R>(context)?;
        #[cfg(feature = "cpu")]
        if consecutive
            && super::dense_algebra::dense(storage)
            && let Some(source) = source.contiguous()
        {
            return super::dense_algebra::broadcast(context, &axes, source, prefix, suffix);
        }
        produce_native!(R, context, storage, &axes, |values| {
            if let Some(source) = source.contiguous() {
                plan.broadcasting(|index| source[index], length, values)
            } else {
                plan.broadcasting(|index| source.get(index), length, values)
            }
        })
    }))
}
