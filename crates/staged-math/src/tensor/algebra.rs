//! Named-axis tensor algebra with explicit output ownership.
use super::Tensor;
use crate::{
    Error, ErrorKind, NewObject, Result, ResultWriter,
    domain::{Axis, Real},
    object::InferredDefinition,
    preparation::{BroadcastPrimitive, CapturedObject, ProductPrimitive, ReductionPrimitive},
};
/// Resolves a local mathematical axis name, never a storage offset.
fn axis(axes: &[Axis], selector: impl Into<crate::domain::AxisSelector>) -> Result<usize> {
    selector.into().resolve(axes)
}
impl ResultWriter<&Tensor, NewObject> {
    /// Broadcasts into explicit target axes, naming one target argument per source argument in source order.
    /// Names never align arguments automatically; the mapped ordered index sets must agree.
    pub fn broadcasting(
        self,
        axes: impl IntoIterator<Item = Axis>,
        target_arguments: impl IntoIterator<Item = impl Into<crate::domain::AxisSelector>>,
    ) -> Result<Tensor> {
        let axes = axes.into_iter().collect::<Vec<_>>();
        let slots = broadcasting_slots(self.source.axes(), &axes, target_arguments)?;
        Ok(Tensor::from_definition(InferredDefinition::primitive(
            axes.into(),
            vec![CapturedObject::new(self.source.definition.clone())],
            BroadcastPrimitive(slots),
        )?))
    }
}

/// Shared metadata proof for every deferred and ready broadcasting destination.
pub(super) fn broadcasting_slots(
    source: &[Axis],
    target: &[Axis],
    target_arguments: impl IntoIterator<Item = impl Into<crate::domain::AxisSelector>>,
) -> Result<Vec<usize>> {
    crate::domain::validate_axes(target)?;
    let slots = target_arguments
        .into_iter()
        .map(|argument| argument.into().resolve(target))
        .collect::<Result<Vec<_>>>()?;
    if slots.len() != source.len() {
        return Err(Error::new(
            ErrorKind::Indices,
            "broadcasting requires one explicit target argument per source argument",
        ));
    }
    for (position, (&slot, source)) in slots.iter().zip(source).enumerate() {
        if slots[..position].contains(&slot) {
            return Err(Error::new(
                ErrorKind::Indices,
                "broadcasting maps two source arguments onto the same target argument",
            ));
        }
        if source.index_set() != target[slot].index_set() {
            return Err(Error::new(
                ErrorKind::Indices,
                format!(
                    "broadcasting source argument {} and target argument {} have different ordered index sets",
                    position + 1,
                    slot + 1
                ),
            ));
        }
    }
    Ok(slots)
}
impl ResultWriter<&Tensor, NewObject> {
    /// Multiplies tensors and sums the explicitly paired axes in left-to-right logical order.
    pub fn contraction(
        self,
        right: &Tensor,
        pairs: impl IntoIterator<
            Item = (
                impl Into<crate::domain::AxisSelector>,
                impl Into<crate::domain::AxisSelector>,
            ),
        >,
    ) -> Result<Tensor> {
        contraction(self.source, right, pairs, false, [] as [(&str, &str); 0])
    }
    /// Forms a tensor product, preserving left free axes followed by right free axes.
    pub fn tensor_product(self, right: &Tensor) -> Result<Tensor> {
        contraction(
            self.source,
            right,
            [] as [(&str, &str); 0],
            false,
            [] as [(&str, &str); 0],
        )
    }
    /// Contracts axes while matching explicit batch axes without summing them.
    pub fn batched_contraction(
        self,
        right: &Tensor,
        contracted: impl IntoIterator<
            Item = (
                impl Into<crate::domain::AxisSelector>,
                impl Into<crate::domain::AxisSelector>,
            ),
        >,
        batches: impl IntoIterator<
            Item = (
                impl Into<crate::domain::AxisSelector>,
                impl Into<crate::domain::AxisSelector>,
            ),
        >,
    ) -> Result<Tensor> {
        contraction(self.source, right, contracted, false, batches)
    }
    /// Sums named axes; reduced axes accumulate in their declared mathematical order.
    pub fn axis_summation(
        self,
        names: impl IntoIterator<Item = impl Into<crate::domain::AxisSelector>>,
    ) -> Result<Tensor> {
        let mut reduced = Vec::new();
        for name in names {
            let position = axis(self.source.axes(), name)?;
            if reduced.contains(&position) {
                return Err(Error::new(
                    ErrorKind::Indices,
                    "summation names an axis twice",
                ));
            }
            reduced.push(position);
        }
        reduced.sort_unstable();
        let retained = (0..self.source.axes().len())
            .filter(|a| !reduced.contains(a))
            .collect::<Vec<_>>();
        let axes = retained
            .iter()
            .map(|a| self.source.axes()[*a].clone())
            .collect::<Vec<_>>();
        Ok(Tensor::from_definition(InferredDefinition::primitive(
            axes.into(),
            vec![CapturedObject::new(self.source.definition.clone())],
            ReductionPrimitive::new(self.source.axes(), retained, reduced)?,
        )?))
    }
    /// Applies multiplication by a mathematical scalar, without changing representation.
    pub fn scalar_multiplication(self, right: impl crate::scalar::ScalarOperand) -> Result<Tensor> {
        let right = crate::scalar::scalar_operand(right)?;
        Ok(Tensor::from_definition(self.source.definition.binary(
            &right.definition,
            crate::object::BinaryArithmetic::Multiplication,
            true,
        )?))
    }
    /// Applies addition by a mathematical scalar with checked arithmetic.
    pub fn scalar_addition(self, right: impl crate::scalar::ScalarOperand) -> Result<Tensor> {
        let scalar = Tensor::from_initializer(
            self.source.axes().to_vec(),
            crate::initialization::constant(right),
        )?;
        Ok(Tensor::from_definition(
            self.source.definition.addition(&scalar.definition)?,
        ))
    }
}
impl ResultWriter<&Tensor, NewObject> {
    /// Divides by a nonzero mathematical scalar in the unchanged field domain.
    pub fn scalar_division(self, right: impl crate::scalar::ScalarOperand) -> Result<Tensor> {
        let right = crate::scalar::scalar_operand(right)?;
        Ok(Tensor::from_definition(self.source.definition.binary(
            &right.definition,
            crate::object::BinaryArithmetic::Division,
            true,
        )?))
    }
}
/// Constructs unambiguous free and contracted axis addresses before binding.
pub(super) fn contraction(
    left: &Tensor,
    right: &Tensor,
    pairs: impl IntoIterator<
        Item = (
            impl Into<crate::domain::AxisSelector>,
            impl Into<crate::domain::AxisSelector>,
        ),
    >,
    conjugate_left: bool,
    batches: impl IntoIterator<
        Item = (
            impl Into<crate::domain::AxisSelector>,
            impl Into<crate::domain::AxisSelector>,
        ),
    >,
) -> Result<Tensor> {
    let (axes, operation) =
        contraction_signature(left.axes(), right.axes(), pairs, conjugate_left, batches)?;
    Ok(Tensor::from_definition(InferredDefinition::primitive(
        axes.into(),
        vec![
            CapturedObject::new(left.definition.clone()),
            CapturedObject::new(right.definition.clone()),
        ],
        operation,
    )?))
}

/// Resolves all pairing and free-index relationships once for deferred and ready products.
pub(super) fn contraction_signature(
    left: &[Axis],
    right: &[Axis],
    pairs: impl IntoIterator<
        Item = (
            impl Into<crate::domain::AxisSelector>,
            impl Into<crate::domain::AxisSelector>,
        ),
    >,
    conjugate_left: bool,
    batches: impl IntoIterator<
        Item = (
            impl Into<crate::domain::AxisSelector>,
            impl Into<crate::domain::AxisSelector>,
        ),
    >,
) -> Result<(Vec<Axis>, ProductPrimitive)> {
    let mut paired = Vec::new();
    let mut batch = Vec::new();
    for (a, b) in pairs {
        paired.push((axis(left, a)?, axis(right, b)?));
    }
    for (a, b) in batches {
        batch.push((axis(left, a)?, axis(right, b)?));
    }
    let mut used_left = std::collections::HashSet::new();
    let mut used_right = std::collections::HashSet::new();
    for (a, b) in paired.iter().chain(&batch) {
        if !used_left.insert(*a) || !used_right.insert(*b) {
            return Err(Error::new(
                ErrorKind::Indices,
                "each contracted or batch axis must occur exactly once",
            ));
        }
        if left[*a].index_set() != right[*b].index_set() {
            return Err(Error::new(
                ErrorKind::Indices,
                "contracted and batch index sets must agree exactly",
            ));
        }
    }
    let mut axes = Vec::new();
    let mut left_map = vec![usize::MAX; left.len()];
    let mut right_map = vec![usize::MAX; right.len()];
    for (a, axis) in left.iter().enumerate() {
        if !paired.iter().any(|(p, _)| *p == a) {
            left_map[a] = axes.len();
            axes.push(axis.clone());
        }
    }
    for (a, b) in &batch {
        right_map[*b] = left_map[*a];
    }
    for (b, axis) in right.iter().enumerate() {
        if !used_right.contains(&b) {
            right_map[b] = axes.len();
            axes.push(axis.clone());
        }
    }
    let mut contracted = Vec::new();
    for (a, b) in paired {
        left_map[a] = axes.len() + contracted.len();
        right_map[b] = axes.len() + contracted.len();
        contracted.push(left[a].len());
    }
    crate::domain::validate_axes(&axes)?;
    Ok((
        axes,
        ProductPrimitive {
            native: crate::tensor::product_provider(),
            preserve_matrix_structure: false,
            left: left_map,
            right: right_map,
            contracted,
            conjugate_left,
        },
    ))
}

impl
    crate::ResultWriter<
        &Tensor,
        crate::destination::CodomainDestination<crate::NewObject, crate::domain::Real>,
    >
{
    /// Takes entrywise magnitude with the unchanged real component precision.
    pub fn absolute_value(self) -> crate::Result<Tensor> {
        Ok(Tensor::from_definition(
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
    pub fn squared_magnitude(self) -> crate::Result<Tensor> {
        Ok(Tensor::from_definition(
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

impl
    crate::ResultWriter<
        &Tensor,
        crate::destination::CodomainDestination<crate::NewObject, crate::domain::Real>,
    >
{
    /// Computes the Euclidean norm in the unchanged real component precision; an empty tensor has norm zero.
    pub fn euclidean_norm(self) -> crate::Result<crate::scalar::Scalar> {
        Ok(crate::scalar::Scalar::from_definition(
            crate::object::InferredDefinition::primitive(
                std::sync::Arc::from([]),
                vec![crate::preparation::CapturedObject::new(
                    self.source.definition.clone(),
                )],
                crate::preparation::MetricPrimitive {
                    reduction: true,
                    squared: false,
                    maximum: false,
                },
            )?,
        ))
    }
}

impl
    crate::ResultWriter<
        &Tensor,
        crate::destination::CodomainDestination<crate::NewObject, crate::domain::Real>,
    >
{
    /// Computes the squared Euclidean norm; overflow is an error and an empty tensor returns zero.
    pub fn squared_euclidean_norm(self) -> crate::Result<crate::scalar::Scalar> {
        Ok(crate::scalar::Scalar::from_definition(
            crate::object::InferredDefinition::primitive(
                std::sync::Arc::from([]),
                vec![crate::preparation::CapturedObject::new(
                    self.source.definition.clone(),
                )],
                crate::preparation::MetricPrimitive {
                    reduction: true,
                    squared: true,
                    maximum: false,
                },
            )?,
        ))
    }
}

impl
    crate::ResultWriter<
        &Tensor,
        crate::destination::CodomainDestination<crate::NewObject, crate::domain::Real>,
    >
{
    /// Computes the largest entry magnitude in the real component domain; an empty tensor reports a domain error.
    pub fn maximum_absolute_magnitude(self) -> crate::Result<crate::scalar::Scalar> {
        Ok(crate::scalar::Scalar::from_definition(
            crate::object::InferredDefinition::primitive(
                std::sync::Arc::from([]),
                vec![crate::preparation::CapturedObject::new(
                    self.source.definition.clone(),
                )],
                crate::preparation::MetricPrimitive {
                    reduction: true,
                    squared: false,
                    maximum: true,
                },
            )?,
        ))
    }
}

impl ResultWriter<&Tensor, NewObject> {
    /// Normalizes the tensor's complete component collection; zero norm is an error.
    pub fn euclidean_normalization(self) -> Result<Tensor> {
        Ok(Tensor::from_definition(InferredDefinition::primitive(
            self.source.axes().to_vec().into(),
            vec![CapturedObject::new(self.source.definition.clone())],
            crate::preparation::Normalization(None),
        )?))
    }
    /// Normalizes each vector along the named component axis; any zero vector is an error.
    pub fn axis_euclidean_normalization(
        self,
        name: impl Into<crate::domain::AxisSelector>,
    ) -> Result<Tensor> {
        let selected = axis(self.source.axes(), name)?;
        Ok(Tensor::from_definition(InferredDefinition::primitive(
            self.source.axes().to_vec().into(),
            vec![CapturedObject::new(self.source.definition.clone())],
            crate::preparation::Normalization(Some(selected)),
        )?))
    }
}
impl ResultWriter<&Tensor, crate::destination::CodomainDestination<NewObject, Real>> {
    /// Computes independent Euclidean norms along one explicitly named component axis.
    pub fn axis_euclidean_norms(
        self,
        name: impl Into<crate::domain::AxisSelector>,
    ) -> Result<Tensor> {
        self.axis_metrics(name, false)
    }
    /// Computes independent squared norms in the unchanged real component precision.
    pub fn axis_squared_euclidean_norms(
        self,
        name: impl Into<crate::domain::AxisSelector>,
    ) -> Result<Tensor> {
        self.axis_metrics(name, true)
    }
    fn axis_metrics(
        self,
        name: impl Into<crate::domain::AxisSelector>,
        squared: bool,
    ) -> Result<Tensor> {
        let selected = axis(self.source.axes(), name)?;
        let axes = self
            .source
            .axes()
            .iter()
            .enumerate()
            .filter(|(position, _)| *position != selected)
            .map(|(_, axis)| axis.clone())
            .collect::<Vec<_>>();
        Ok(Tensor::from_definition(InferredDefinition::primitive(
            axes.into(),
            vec![CapturedObject::new(self.source.definition.clone())],
            crate::preparation::AxisMetric {
                axis: selected,
                squared,
            },
        )?))
    }
}

/// Selects a tensor-owned optional product provider outside numerical loops.
pub(crate) fn product_provider() -> Option<crate::preparation::NativeProduct> {
    #[cfg(feature = "algorithms")]
    {
        Some(super::native_product::matrix_contraction)
    }
    #[cfg(not(feature = "algorithms"))]
    {
        None
    }
}
