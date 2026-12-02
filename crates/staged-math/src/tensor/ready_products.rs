//! Ready products and structural operations share definition-time index contracts.
use super::{MatrixState, TensorState, VectorState};
use crate::{
    NewObject, Result, ResultWriter,
    domain::{Axis, Domain, NumericDomain},
};

impl<D: NumericDomain> ResultWriter<&TensorState<D>, NewObject> {
    /// Contracts explicitly paired axes, preserving free-index order.
    pub fn contraction(
        self,
        right: &TensorState<D>,
        pairs: impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<str>)>,
    ) -> Result<TensorState<D>> {
        self.batched_contraction(right, pairs, [] as [(&str, &str); 0])
    }
    /// Forms the tensor product with all left axes followed by all right axes.
    pub fn tensor_product(self, right: &TensorState<D>) -> Result<TensorState<D>> {
        self.contraction(right, [] as [(&str, &str); 0])
    }
    /// Matches batch indices without summing them, and sums only explicit contracted pairs.
    pub fn batched_contraction(
        self,
        right: &TensorState<D>,
        contracted: impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<str>)>,
        batches: impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<str>)>,
    ) -> Result<TensorState<D>> {
        let (axes, operation) = super::algebra::contraction_signature(
            self.source.axes(),
            right.axes(),
            contracted,
            false,
            batches,
        )?;
        self.source.derived_with(right, axes, operation)
    }
    /// Sums named axes in declared logical order, retaining every unmentioned argument.
    pub fn axis_summation(
        self,
        names: impl IntoIterator<Item = impl AsRef<str>>,
    ) -> Result<TensorState<D>> {
        let mut reduced = Vec::new();
        for name in names {
            let selected = axis(self.source.axes(), name.as_ref())?;
            if reduced.contains(&selected) {
                return Err(crate::Error::new(
                    crate::ErrorKind::Indices,
                    "summation names an axis twice",
                ));
            }
            reduced.push(selected);
        }
        reduced.sort_unstable();
        let retained = (0..self.source.axes().len())
            .filter(|axis| !reduced.contains(axis))
            .collect::<Vec<_>>();
        let axes = retained
            .iter()
            .map(|axis| self.source.axes()[*axis].clone())
            .collect();
        self.source.derived(
            axes,
            self.source.representation_name(),
            crate::preparation::ReductionPrimitive::new(self.source.axes(), retained, reduced)?,
        )
    }
    /// Sums every entry into an order-zero scalar, preserving accumulation precision.
    pub fn summation(self) -> Result<crate::scalar::ScalarState<D>> {
        let names = self.source.axes().iter().map(Axis::name);
        self.axis_summation(names)?.into_scalar()
    }
}
impl<D: Domain> ResultWriter<&TensorState<D>, NewObject> {
    /// Makes an independent numerical copy with unchanged logical indices and binding.
    pub fn independent_copy(self) -> Result<TensorState<D>> {
        self.source.try_clone()
    }
    /// Copies an explicit axis permutation; labels are preserved without rebasing.
    pub fn axis_permutation(
        self,
        names: impl IntoIterator<Item = impl AsRef<str>>,
    ) -> Result<TensorState<D>> {
        let mut order = Vec::new();
        for name in names {
            let selected = axis(self.source.axes(), name.as_ref())?;
            if order.contains(&selected) {
                return Err(crate::Error::new(
                    crate::ErrorKind::Indices,
                    "axis permutation contains a repeated axis",
                ));
            }
            order.push(selected);
        }
        if order.len() != self.source.axes().len() {
            return Err(crate::Error::new(
                crate::ErrorKind::Indices,
                "axis permutation must name every axis exactly once",
            ));
        }
        let axes = order
            .iter()
            .map(|axis| self.source.axes()[*axis].clone())
            .collect();
        let alias = self.source.derived::<D>(
            axes,
            self.source.representation_name(),
            crate::preparation::PermutationPrimitive(order),
        )?;
        alias.try_clone()
    }
    /// Broadcasts by explicit axis names and equal source index sets, without implicit alignment.
    pub fn broadcasting(self, axes: impl IntoIterator<Item = Axis>) -> Result<TensorState<D>> {
        let axes = axes.into_iter().collect::<Vec<_>>();
        crate::domain::validate_axes(&axes)?;
        let mut slots = Vec::new();
        for source in self.source.axes() {
            let selected = axis(&axes, source.name())?;
            if source.index_set() != axes[selected].index_set() {
                return Err(crate::Error::new(
                    crate::ErrorKind::Indices,
                    "broadcasting cannot alter a source index set",
                ));
            }
            slots.push(selected);
        }
        self.source.derived(
            axes,
            self.source.representation_name(),
            crate::preparation::BroadcastPrimitive(slots),
        )
    }
}
/// Resolves a mathematical argument name outside all entry loops.
fn axis(axes: &[Axis], name: &str) -> Result<usize> {
    axes.iter()
        .position(|axis| axis.name() == name)
        .ok_or_else(|| {
            crate::Error::new(crate::ErrorKind::Indices, format!("unknown axis {name:?}"))
        })
}

impl<D: Domain> ResultWriter<&MatrixState<D>, NewObject> {
    /// Copies the transpose with the original row and column labels exchanged.
    pub fn transpose(self) -> Result<MatrixState<D>> {
        Ok(MatrixState {
            tensor: ResultWriter {
                source: &self.source.tensor,
                destination: NewObject,
            }
            .axis_permutation([
                self.source.column_axis().name(),
                self.source.row_axis().name(),
            ])?,
        })
    }
}
impl<D: NumericDomain> ResultWriter<&MatrixState<D>, NewObject> {
    /// Conjugates and transposes into an independent matrix.
    pub fn hermitian_transpose(self) -> Result<MatrixState<D>> {
        let transposed = self.transpose()?;
        Ok(MatrixState {
            tensor: ResultWriter {
                source: &transposed.tensor,
                destination: NewObject,
            }
            .conjugation()?,
        })
    }
    /// Applies a ready matrix to matching vector component indices.
    pub fn matrix_vector_multiplication(self, right: &VectorState<D>) -> Result<VectorState<D>> {
        Ok(VectorState {
            tensor: ResultWriter {
                source: &self.source.tensor,
                destination: NewObject,
            }
            .contraction(
                &right.tensor,
                [(
                    self.source.column_axis().name(),
                    right.component_axis().name(),
                )],
            )?,
        })
    }
}

impl<D: crate::domain::NumericDomain> ResultWriter<&TensorState<D>, NewObject> {
    /// Adds one scalar to each entry in the unchanged representation.
    pub fn scalar_addition(self, right: &crate::scalar::ScalarState<D>) -> Result<TensorState<D>> {
        self.source
            .scalar_action(right, crate::object::BinaryArithmetic::Addition)
    }
    /// Multiplies each entry by a scalar in the same admitted environment.
    pub fn scalar_multiplication(
        self,
        right: &crate::scalar::ScalarState<D>,
    ) -> Result<TensorState<D>> {
        self.source
            .scalar_action(right, crate::object::BinaryArithmetic::Multiplication)
    }
}
impl<D: crate::domain::FieldDomain> ResultWriter<&TensorState<D>, NewObject> {
    /// Divides each entry by a nonzero same-representation scalar.
    pub fn scalar_division(self, right: &crate::scalar::ScalarState<D>) -> Result<TensorState<D>> {
        self.source
            .scalar_action(right, crate::object::BinaryArithmetic::Division)
    }
}
impl<D: Domain> TensorState<D> {
    /// Reuses the object-boundary scalar kernel without materializing a broadcast array.
    fn scalar_action(
        &self,
        right: &crate::scalar::ScalarState<D>,
        operation: crate::object::BinaryArithmetic,
    ) -> Result<Self> {
        let source = self.instance()?;
        let right = right.instance()?;
        Ok(Self::from_instance(crate::preparation::ready_binary(
            &source,
            &self.metadata,
            right,
            &right.metadata(),
            self.metadata.clone(),
            crate::preparation::BinaryPrimitive {
                operation,
                scalar_right: true,
            },
        )?))
    }
}
