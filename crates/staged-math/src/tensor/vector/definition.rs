use super::ranked::{container_axis, ranked_container};
use crate::{Result, domain::Axis};

ranked_container!(
    Vector,
    PreparedVector,
    VectorState,
    VectorObservation,
    VectorUpdate,
    1
);

impl Vector {
    /// Declares a component axis and an optional deferred initializer without choosing dtype.
    pub fn declare(
        axis: Axis,
        initializer: Option<crate::initialization::Initializer>,
    ) -> Result<Self> {
        Self::from_tensor(&super::Tensor::declare([axis], initializer)?)
    }
    /// Describes a vector on one declared component index set, without filling values.
    #[cfg(feature = "structures")]
    pub(crate) fn from_initializer(
        component_axis: Axis,
        initializer: impl crate::initialization::InitializerRecipe<Vector>,
    ) -> Result<Self> {
        let axes = [component_axis];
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
}
container_axis!(component_axis, 0, "Borrows the vector's declared component indices."; Vector, VectorState, VectorObservation);

super::ranked_operations::ranked_operations!(Vector, VectorState, VectorUpdate);

impl crate::ResultWriter<&Vector, crate::NewObject> {
    /// Contracts components without conjugation, in declared component order.
    pub fn bilinear_inner_product(self, right: &Vector) -> Result<crate::scalar::Scalar> {
        crate::ResultWriter {
            source: self.source.as_tensor(),
            destination: crate::NewObject,
        }
        .bilinear_inner_product(right.as_tensor())
    }
    /// Contracts the conjugated left components against right components.
    pub fn hermitian_inner_product(self, right: &Vector) -> Result<crate::scalar::Scalar> {
        crate::ResultWriter {
            source: self.source.as_tensor(),
            destination: crate::NewObject,
        }
        .hermitian_inner_product(right.as_tensor())
    }
    /// Computes the oriented three-component cross product in declared component order.
    pub fn cross_product(self, right: &Vector) -> Result<Vector> {
        crate::domain::compatible_axes(self.source.axes(), right.axes())?;
        if self.source.component_axis().len() != 3 {
            return Err(crate::Error::new(
                crate::ErrorKind::Indices,
                "cross product requires exactly three components",
            ));
        }
        let definition = crate::object::InferredDefinition::primitive(
            self.source.axes().to_vec().into(),
            vec![
                crate::preparation::CapturedObject::new(self.source.tensor.definition.clone()),
                crate::preparation::CapturedObject::new(right.tensor.definition.clone()),
            ],
            crate::preparation::VectorProduct::Cross,
        )?;
        Ok(Vector {
            tensor: super::Tensor::from_definition(definition),
        })
    }
    /// Forms the antisymmetric components a_i b_j minus a_j b_i with explicit local axis names.
    pub fn exterior_product(self, right: &Vector) -> Result<super::Matrix> {
        crate::domain::compatible_axes(self.source.axes(), right.axes())?;
        let component = self.source.component_axis();
        let axes = vec![component.without_name(), component.without_name()];
        let definition = crate::object::InferredDefinition::primitive(
            axes.into(),
            vec![
                crate::preparation::CapturedObject::new(self.source.tensor.definition.clone()),
                crate::preparation::CapturedObject::new(right.tensor.definition.clone()),
            ],
            crate::preparation::VectorProduct::Exterior,
        )?;
        super::Matrix::from_tensor(&super::Tensor::from_definition(definition))
    }
}

impl
    crate::ResultWriter<
        &Vector,
        crate::destination::CodomainDestination<crate::NewObject, crate::domain::Real>,
    >
{
    /// Describes a stable Euclidean norm in the source's unchanged real component precision.
    pub fn euclidean_norm(self) -> Result<crate::scalar::Scalar> {
        use crate::WriteResultTo;
        (&self.source.tensor)
            .write_result_to(crate::NewObject.codomain::<crate::domain::Real>())
            .euclidean_norm()
    }
    /// Describes the squared Euclidean norm in the source's real component domain.
    pub fn squared_euclidean_norm(self) -> Result<crate::scalar::Scalar> {
        use crate::WriteResultTo;
        (&self.source.tensor)
            .write_result_to(crate::NewObject.codomain::<crate::domain::Real>())
            .squared_euclidean_norm()
    }
}

crate::object::host_mappings!(
    Vector,
    VectorState,
    VectorUpdate,
    entrywise_mapping,
    binary_entrywise_mapping,
    tensor
);

super::ranked_operations::ranked_method!(Vector,VectorState,VectorUpdate;[] crate::domain::Inferred;euclidean_normalization());
