use super::ranked::{container_axis, ranked_container};
use crate::{
    Result,
    domain::{Axis, Domain},
};

ranked_container!(
    Vector,
    PreparedVector,
    VectorState,
    VectorObservation,
    VectorUpdate,
    1
);

impl<D: Domain> Vector<D> {
    /// Describes a vector on one declared component index set, without filling values.
    pub fn from_initializer(
        component_axis: Axis,
        initializer: impl crate::initialization::InitializerRecipe<Vector<D>>,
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
container_axis!(component_axis, 0, "Borrows the vector's declared component indices."; Vector<D>, VectorState<D>, VectorObservation);

super::ranked_operations::ranked_operations!(Vector, VectorState, VectorUpdate);

impl<D: crate::domain::NumericDomain> crate::ResultWriter<&Vector<D>, crate::NewObject> {
    /// Contracts components without conjugation, in declared component order.
    pub fn bilinear_inner_product(self, right: &Vector<D>) -> Result<crate::scalar::Scalar<D>> {
        let result = super::algebra::contraction(
            self.source.as_tensor(),
            right.as_tensor(),
            [(
                self.source.component_axis().name(),
                right.component_axis().name(),
            )],
            false,
            [] as [(&str, &str); 0],
        )?;
        Ok(crate::scalar::Scalar::from_definition(result.definition))
    }
    /// Contracts the conjugated left components against right components.
    pub fn hermitian_inner_product(self, right: &Vector<D>) -> Result<crate::scalar::Scalar<D>> {
        let result = super::algebra::contraction(
            self.source.as_tensor(),
            right.as_tensor(),
            [(
                self.source.component_axis().name(),
                right.component_axis().name(),
            )],
            true,
            [] as [(&str, &str); 0],
        )?;
        Ok(crate::scalar::Scalar::from_definition(result.definition))
    }
    /// Computes the oriented three-component cross product in declared component order.
    pub fn cross_product(self, right: &Vector<D>) -> Result<Vector<D>> {
        crate::domain::compatible_axes(self.source.axes(), right.axes())?;
        if self.source.component_axis().len() != 3 {
            return Err(crate::Error::new(
                crate::ErrorKind::Indices,
                "cross product requires exactly three components",
            ));
        }
        let definition = crate::object::ObjectDefinition::primitive(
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
    pub fn exterior_product(
        self,
        right: &Vector<D>,
        row_name: &str,
        column_name: &str,
    ) -> Result<super::Matrix<D>> {
        crate::domain::compatible_axes(self.source.axes(), right.axes())?;
        let component = self.source.component_axis();
        let axes = vec![
            component.renamed(row_name)?,
            component.renamed(column_name)?,
        ];
        let definition = crate::object::ObjectDefinition::primitive(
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

impl<D: crate::domain::FieldDomain> crate::ResultWriter<&Vector<D>, crate::NewObject> {
    /// Describes a unit vector in the same field; zero vectors report a domain error.
    pub fn euclidean_normalization(self) -> Result<Vector<D>> {
        use crate::WriteResultTo;
        Vector::from_tensor(
            &(&self.source.tensor)
                .write_result_to(crate::NewObject)
                .euclidean_normalization()?,
        )
    }
}
impl<D: crate::domain::FieldDomain>
    crate::ResultWriter<
        &Vector<D>,
        crate::destination::CodomainDestination<crate::NewObject, crate::domain::Real>,
    >
{
    /// Describes a stable Euclidean norm in the source's unchanged real component precision.
    pub fn euclidean_norm(self) -> Result<crate::scalar::Scalar<crate::domain::Real>> {
        use crate::WriteResultTo;
        (&self.source.tensor)
            .write_result_to(crate::NewObject.codomain::<crate::domain::Real>())
            .euclidean_norm()
    }
    /// Describes the squared Euclidean norm in the source's real component domain.
    pub fn squared_euclidean_norm(self) -> Result<crate::scalar::Scalar<crate::domain::Real>> {
        use crate::WriteResultTo;
        (&self.source.tensor)
            .write_result_to(crate::NewObject.codomain::<crate::domain::Real>())
            .squared_euclidean_norm()
    }
}
