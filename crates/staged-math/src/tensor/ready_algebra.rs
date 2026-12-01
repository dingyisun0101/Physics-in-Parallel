//! Ready tensor reductions and normalization use the same prepared native primitives.
use super::{MatrixState, TensorState, VectorState};
use crate::{
    Error, ErrorKind, NewObject, Result, ResultWriter, ThisObject,
    domain::{FieldDomain, NumericDomain, Real},
    preparation::{
        AxisMetric, MetricPrimitive, Normalization, ProductPrimitive, TracePrimitive, VectorProduct,
    },
};
fn real_component(representation: &'static str) -> &'static str {
    if representation == "f64"
        || representation == std::any::type_name::<crate::scalar::ComplexValue<f64>>()
    {
        "f64"
    } else {
        "f32"
    }
}
impl<D: FieldDomain> ResultWriter<&TensorState<D>, NewObject> {
    /// Executes stable same-domain normalization; a zero norm reports a domain error.
    pub fn euclidean_normalization(self) -> Result<TensorState<D>> {
        self.source.derived(
            self.source.axes().to_vec(),
            self.source.representation_name(),
            Normalization(None),
        )
    }
    /// Normalizes vectors along one named axis; zero vectors cause an error before publication.
    pub fn axis_euclidean_normalization(self, name: &str) -> Result<TensorState<D>> {
        let selected = self
            .source
            .axes()
            .iter()
            .position(|axis| axis.name() == name)
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::Indices,
                    format!("unknown component axis {name:?}"),
                )
            })?;
        self.source.derived(
            self.source.axes().to_vec(),
            self.source.representation_name(),
            Normalization(Some(selected)),
        )
    }
}
impl<D: FieldDomain> ResultWriter<&mut TensorState<D>, ThisObject> {
    /// Normalizes in place after computing and validating the complete result.
    pub fn euclidean_normalization(self) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .euclidean_normalization()?;
        self.source.assign_result(&result)
    }
    /// Normalizes selected-axis vectors in place; numerical failure preserves the owner.
    pub fn axis_euclidean_normalization(self, name: &str) -> Result<()> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .axis_euclidean_normalization(name)?;
        self.source.assign_result(&result)
    }
}
impl<D: FieldDomain> ResultWriter<&TensorState<D>, &mut TensorState<D>> {
    /// Writes unit components into a supplied destination without changing its binding.
    pub fn euclidean_normalization(self) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .euclidean_normalization()?;
        self.destination.assign_result(&result)
    }
    /// Writes per-axis unit vectors into a compatible existing destination.
    pub fn axis_euclidean_normalization(self, name: &str) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .axis_euclidean_normalization(name)?;
        self.destination.assign_result(&result)
    }
}
impl<D: FieldDomain>
    ResultWriter<&TensorState<D>, crate::destination::CodomainDestination<NewObject, Real>>
{
    /// Computes a stable Euclidean norm in the source's real component precision.
    pub fn euclidean_norm(self) -> Result<crate::scalar::ScalarState<Real>> {
        self.source
            .derived::<Real>(
                Vec::new(),
                real_component(self.source.representation_name()),
                MetricPrimitive {
                    reduction: true,
                    squared: false,
                    maximum: false,
                },
            )?
            .into_scalar()
    }
    /// Computes the squared Euclidean norm, reporting unrepresentable results.
    pub fn squared_euclidean_norm(self) -> Result<crate::scalar::ScalarState<Real>> {
        self.source
            .derived::<Real>(
                Vec::new(),
                real_component(self.source.representation_name()),
                MetricPrimitive {
                    reduction: true,
                    squared: true,
                    maximum: false,
                },
            )?
            .into_scalar()
    }
    /// Computes the maximum entry magnitude; an empty object reports a domain error.
    pub fn maximum_absolute_magnitude(self) -> Result<crate::scalar::ScalarState<Real>> {
        self.source
            .derived::<Real>(
                Vec::new(),
                real_component(self.source.representation_name()),
                MetricPrimitive {
                    reduction: true,
                    squared: false,
                    maximum: true,
                },
            )?
            .into_scalar()
    }
    /// Computes norms along one named axis and retains all other logical axes.
    pub fn axis_euclidean_norms(self, name: &str) -> Result<TensorState<Real>> {
        self.axis_metrics(name, false)
    }
    /// Computes squared norms along one named component axis.
    pub fn axis_squared_euclidean_norms(self, name: &str) -> Result<TensorState<Real>> {
        self.axis_metrics(name, true)
    }
    fn axis_metrics(self, name: &str, squared: bool) -> Result<TensorState<Real>> {
        let selected = self
            .source
            .axes()
            .iter()
            .position(|axis| axis.name() == name)
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::Indices,
                    format!("unknown component axis {name:?}"),
                )
            })?;
        let axes = self
            .source
            .axes()
            .iter()
            .enumerate()
            .filter(|(position, _)| *position != selected)
            .map(|(_, axis)| axis.clone())
            .collect();
        self.source.derived::<Real>(
            axes,
            real_component(self.source.representation_name()),
            AxisMetric {
                axis: selected,
                squared,
            },
        )
    }
    /// Computes independent real entry magnitudes without changing component precision.
    pub fn absolute_value(self) -> Result<TensorState<Real>> {
        self.source.derived(
            self.source.axes().to_vec(),
            real_component(self.source.representation_name()),
            MetricPrimitive {
                reduction: false,
                squared: false,
                maximum: false,
            },
        )
    }
    /// Computes independent squared magnitudes in the source's real component precision.
    pub fn squared_magnitude(self) -> Result<TensorState<Real>> {
        self.source.derived(
            self.source.axes().to_vec(),
            real_component(self.source.representation_name()),
            MetricPrimitive {
                reduction: false,
                squared: true,
                maximum: false,
            },
        )
    }
}
impl<D: NumericDomain> ResultWriter<&VectorState<D>, NewObject> {
    /// Contracts components bilinearly in declared order without conjugation.
    pub fn bilinear_inner_product(
        self,
        right: &VectorState<D>,
    ) -> Result<crate::scalar::ScalarState<D>> {
        self.inner_product(right, false)
    }
    /// Contracts conjugated left components against right components.
    pub fn hermitian_inner_product(
        self,
        right: &VectorState<D>,
    ) -> Result<crate::scalar::ScalarState<D>> {
        self.inner_product(right, true)
    }
    fn inner_product(
        self,
        right: &VectorState<D>,
        conjugate_left: bool,
    ) -> Result<crate::scalar::ScalarState<D>> {
        crate::domain::compatible_axes(self.source.axes(), right.axes())?;
        self.source
            .tensor
            .derived_with(
                &right.tensor,
                Vec::new(),
                ProductPrimitive {
                    native: crate::tensor::product_provider(),
                    left: vec![0],
                    right: vec![0],
                    contracted: vec![self.source.component_axis().len()],
                    conjugate_left,
                },
            )?
            .into_scalar()
    }
    /// Computes the oriented three-component cross product in the unchanged domain.
    pub fn cross_product(self, right: &VectorState<D>) -> Result<VectorState<D>> {
        crate::domain::compatible_axes(self.source.axes(), right.axes())?;
        if self.source.component_axis().len() != 3 {
            return Err(Error::new(
                ErrorKind::Indices,
                "cross product requires exactly three components",
            ));
        }
        Ok(VectorState {
            tensor: self.source.tensor.derived_with(
                &right.tensor,
                self.source.axes().to_vec(),
                VectorProduct::Cross,
            )?,
        })
    }
    /// Computes antisymmetric exterior components with explicitly named output axes.
    pub fn exterior_product(
        self,
        right: &VectorState<D>,
        row_name: &str,
        column_name: &str,
    ) -> Result<MatrixState<D>> {
        crate::domain::compatible_axes(self.source.axes(), right.axes())?;
        let component = self.source.component_axis();
        Ok(MatrixState {
            tensor: self.source.tensor.derived_with(
                &right.tensor,
                vec![
                    component.renamed(row_name)?,
                    component.renamed(column_name)?,
                ],
                VectorProduct::Exterior,
            )?,
        })
    }
}
impl<D: NumericDomain> ResultWriter<&MatrixState<D>, NewObject> {
    /// Sums a square operator's diagonal in declared index order.
    pub fn trace(self) -> Result<crate::scalar::ScalarState<D>> {
        if self.source.row_axis().index_set() != self.source.column_axis().index_set() {
            return Err(Error::new(
                ErrorKind::Indices,
                "trace requires identical row and column index sets",
            ));
        }
        self.source
            .tensor
            .derived::<D>(
                Vec::new(),
                self.source.representation_name(),
                TracePrimitive(self.source.row_axis().len()),
            )?
            .into_scalar()
    }
}
impl<D: FieldDomain> ResultWriter<&VectorState<D>, NewObject> {
    /// Computes independent unit components in the same field domain.
    pub fn euclidean_normalization(self) -> Result<VectorState<D>> {
        Ok(VectorState {
            tensor: ResultWriter {
                source: &self.source.tensor,
                destination: NewObject,
            }
            .euclidean_normalization()?,
        })
    }
}
impl<D: FieldDomain>
    ResultWriter<&VectorState<D>, crate::destination::CodomainDestination<NewObject, Real>>
{
    /// Computes the stable Euclidean norm of a ready vector.
    pub fn euclidean_norm(self) -> Result<crate::scalar::ScalarState<Real>> {
        ResultWriter {
            source: &self.source.tensor,
            destination: NewObject.codomain::<Real>(),
        }
        .euclidean_norm()
    }
    /// Computes the squared norm in the source's real component precision.
    pub fn squared_euclidean_norm(self) -> Result<crate::scalar::ScalarState<Real>> {
        ResultWriter {
            source: &self.source.tensor,
            destination: NewObject.codomain::<Real>(),
        }
        .squared_euclidean_norm()
    }
}
