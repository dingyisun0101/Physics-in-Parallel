//! Labels and counts bind independently; neither passes through floating-point arithmetic.
use crate::{
    Error, ErrorKind, NewObject, Result, ResultWriter,
    domain::{Axis, Index, IndexSet, Integer},
    object::{BindingRelation, ObjectDefinition, PreparedPrimitive, Primitive},
    preparation::{
        CapturedObject, KernelElement, kernel_failure as failure, value::ObjectMetadata,
    },
    scalar::IntegerBounds,
    tensor::{Tensor, TensorState, Vector, VectorState, VectorUpdate},
};
use num_traits::PrimInt;
use std::sync::Arc;
#[derive(Clone, Debug)]
struct Histogram {
    categories: Axis,
    population: usize,
}
impl Histogram {
    fn new(source: &[Axis], categories: Axis) -> Result<Self> {
        if matches!(categories.index_set(), IndexSet::Labels(_)) {
            return Err(Error::new(
                ErrorKind::Indices,
                "integer category values require an integer-labelled category axis; relabel the result explicitly for named categories",
            ));
        }
        Ok(Self {
            categories,
            population: crate::domain::validate_axes(source)?,
        })
    }
}
fn definition(source: &Tensor<Integer>, categories: Axis) -> Result<Vector<Integer>> {
    let operation = Histogram::new(source.axes(), categories)?;
    Vector::from_tensor(&Tensor::from_definition(ObjectDefinition::primitive(
        Arc::from([operation.categories.clone()]),
        vec![CapturedObject::new(source.definition.clone())],
        operation,
    )?))
}
fn ready(source: &TensorState<Integer>, categories: Axis) -> Result<VectorState<Integer>> {
    let operation = Histogram::new(source.axes(), categories)?;
    // Result cardinality, not the label representation, determines minimal count storage.
    let bounds = IntegerBounds::inclusive(0usize..=operation.population)?;
    let representation = bounds.representation_name();
    VectorState::from_tensor_state(source.derived(
        vec![operation.categories.clone()],
        representation,
        operation,
    )?)
}
impl ResultWriter<&Tensor<Integer>, NewObject> {
    /// Counts exact integer category values in the declared axis order.
    /// Category labels are mathematical values (one-based by default), not native ordinals.
    /// Labels and counts may have different widths; counts bind from the proven 0..=population bound.
    pub fn category_counts(self, categories: Axis) -> Result<Vector<Integer>> {
        definition(self.source, categories)
    }
}
impl ResultWriter<&TensorState<Integer>, NewObject> {
    /// Counts an initialized field into an independent, minimally represented histogram.
    pub fn category_counts(self, categories: Axis) -> Result<VectorState<Integer>> {
        ready(self.source, categories)
    }
}
impl ResultWriter<&Tensor<Integer>, &mut Vector<Integer>> {
    /// Defines a checked retained histogram assignment; count and label widths remain independent.
    pub fn category_counts(self, categories: Axis) -> Result<VectorUpdate<Integer>> {
        VectorUpdate::from_assignment(self.destination, definition(self.source, categories)?)
    }
}
impl ResultWriter<&TensorState<Integer>, &mut VectorState<Integer>> {
    /// Validates every category before publishing into the supplied count binding.
    pub fn category_counts(self, categories: Axis) -> Result<()> {
        // Bind the temporary to the destination, without widening or changing the input.
        let operation = Histogram::new(self.source.axes(), categories)?;
        let result = VectorState::from_tensor_state(self.source.derived(
            vec![operation.categories.clone()],
            self.destination.representation_name(),
            operation,
        )?)?;
        self.destination.assign_result(&result)
    }
}
macro_rules! consuming {
    ($kind:ident,$output:ident,$function:ident) => {
        impl ResultWriter<$kind<Integer>, NewObject> {
            /// Consumes the field on success; an invalid category returns the unchanged source owner.
            pub fn category_counts(
                self,
                categories: Axis,
            ) -> std::result::Result<$output<Integer>, Box<crate::OperationFailure<$kind<Integer>>>>
            {
                $function(&self.source, categories)
                    .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
    };
}
consuming!(Tensor, Vector, definition);
consuming!(TensorState, VectorState, ready);
impl Primitive for Histogram {
    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainKind::Integer.admissible()
    }
    fn operand_domains(&self, _: usize) -> crate::domain::DomainSet {
        crate::domain::DomainKind::Integer.admissible()
    }

    fn name(&self) -> &'static str {
        "categorical histogram"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::Independent
    }
    fn integer_bounds(&self, _: &[Option<IntegerBounds>]) -> Option<IntegerBounds> {
        IntegerBounds::inclusive(0usize..=self.population).ok()
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        if inputs.len() != 1 || output.axes.as_ref() != [self.categories.clone()] {
            return Err(Error::new(
                ErrorKind::Indices,
                "categorical histogram requires one field and the declared category axis",
            ));
        }
        macro_rules! select {($($native:ty),*)=>{$(if output.representation==std::any::type_name::<$native>() {
            return input::<$native>(self,output,&inputs[0]);
        })*};}
        select!(
            i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
        );
        Err(Error::new(
            ErrorKind::Representation,
            "categorical counts require an Integer representation",
        ))
    }
}
fn input<C: PrimInt + KernelElement>(
    operation: &Histogram,
    output: &ObjectMetadata,
    source: &ObjectMetadata,
) -> Result<PreparedPrimitive> {
    if C::from(operation.population).is_none() {
        return Err(Error::new(
            ErrorKind::Representation,
            "count representation cannot hold the conserved population; choose a wider count object",
        ));
    }
    macro_rules! select {($($native:ty),*)=>{$(if source.representation==std::any::type_name::<$native>() {return kernel::<$native,C>(operation,output,source);})*};}
    select!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
    Err(Error::new(
        ErrorKind::Representation,
        "categorical labels require an Integer representation",
    ))
}
fn kernel<L: PrimInt + KernelElement, C: PrimInt + KernelElement>(
    operation: &Histogram,
    output: &ObjectMetadata,
    source: &ObjectMetadata,
) -> Result<PreparedPrimitive> {
    let categories = operation.categories.clone();
    let axes = output.axes.clone();
    let storage = output.storage;
    let input_axes = source.axes.clone();
    let bytes = categories
        .len()
        .checked_mul(size_of::<C>())
        .ok_or_else(|| {
            Error::new(
                ErrorKind::Overflow,
                "histogram workspace overflows metadata",
            )
        })?;
    Ok(Box::new(move |context, inputs| {
        let _scratch = crate::preparation::host_allocation(context, bytes, || Ok(()))?;
        let mut counts = vec![C::zero(); categories.len()];
        let labels = inputs[0].storage.read::<L>(context)?;
        for (ordinal, label) in labels.iter().enumerate() {
            let category = label
                .to_i128()
                .and_then(|label| categories.index_set().position(&Index::Integer(label)).ok());
            let Some(category) = category else {
                let mut remaining = ordinal;
                let mut indices = Vec::with_capacity(input_axes.len());
                for axis in input_axes.iter().rev() {
                    indices.push(
                        axis.index_set()
                            .at_position(remaining % axis.len())
                            .map_err(failure)?,
                    );
                    remaining /= axis.len();
                }
                indices.reverse();
                return Err(failure(Error::new(
                    ErrorKind::Indices,
                    format!(
                        "category value {label:?} at mathematical indices {indices:?} is outside {:?}",
                        categories.index_set()
                    ),
                )));
            };
            // Every partial count is at most population, proved to fit C during preparation.
            counts[category] = counts[category] + C::one();
        }
        crate::preparation::produce_values(context, storage, &axes, |ordinal| Ok(counts[ordinal]))
    }))
}
