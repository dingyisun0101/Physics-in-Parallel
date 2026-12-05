//! Ready products and structural operations share definition-time index contracts.
use super::{MatrixState, TensorState, VectorState};
use crate::{NewObject, Result, ResultWriter, domain::Axis};

impl ResultWriter<&TensorState, NewObject> {
    /// Contracts explicitly paired axes, preserving free-index order.
    pub fn contraction(
        self,
        right: &TensorState,
        pairs: impl IntoIterator<
            Item = (
                impl Into<crate::domain::AxisSelector>,
                impl Into<crate::domain::AxisSelector>,
            ),
        >,
    ) -> Result<TensorState> {
        self.batched_contraction(right, pairs, [] as [(&str, &str); 0])
    }
    /// Forms the tensor product with all left axes followed by all right axes.
    pub fn tensor_product(self, right: &TensorState) -> Result<TensorState> {
        self.contraction(right, [] as [(&str, &str); 0])
    }
    /// Matches batch indices without summing them, and sums only explicit contracted pairs.
    pub fn batched_contraction(
        self,
        right: &TensorState,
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
    ) -> Result<TensorState> {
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
        names: impl IntoIterator<Item = impl Into<crate::domain::AxisSelector>>,
    ) -> Result<TensorState> {
        let mut reduced = Vec::new();
        for name in names {
            let selected = axis(self.source.axes(), name)?;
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
    pub fn summation(self) -> Result<crate::scalar::ScalarState> {
        let names = 1..=self.source.axes().len();
        self.axis_summation(names)?.into_scalar()
    }
}
impl ResultWriter<&TensorState, NewObject> {
    /// Makes an independent numerical copy with unchanged logical indices and binding.
    pub fn independent_copy(self) -> Result<TensorState> {
        self.source.try_clone()
    }
    /// Copies an explicit axis permutation; labels are preserved without rebasing.
    pub fn axis_permutation(
        self,
        names: impl IntoIterator<Item = impl Into<crate::domain::AxisSelector>>,
    ) -> Result<TensorState> {
        let mut order = Vec::new();
        for name in names {
            let selected = axis(self.source.axes(), name)?;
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
        #[cfg(feature = "algorithms")]
        if order == [1, 0] && !self.source.storage().is_packed() {
            return self.source.derived(
                axes,
                self.source.representation_name(),
                super::native_transpose::Transpose { conjugate: false },
            );
        }
        let alias = self.source.derived(
            axes,
            self.source.representation_name(),
            crate::preparation::PermutationPrimitive(order),
        )?;
        alias.try_clone()
    }
    /// Broadcasts using one explicit target selector per source argument; names never imply alignment.
    pub fn broadcasting(
        self,
        axes: impl IntoIterator<Item = Axis>,
        target_arguments: impl IntoIterator<Item = impl Into<crate::domain::AxisSelector>>,
    ) -> Result<TensorState> {
        let axes = axes.into_iter().collect::<Vec<_>>();
        let slots =
            super::algebra::broadcasting_slots(self.source.axes(), &axes, target_arguments)?;
        self.source.derived(
            axes,
            self.source.representation_name(),
            crate::preparation::BroadcastPrimitive(slots),
        )
    }
}
/// Resolves a mathematical argument name outside all entry loops.
fn axis(axes: &[Axis], selector: impl Into<crate::domain::AxisSelector>) -> Result<usize> {
    selector.into().resolve(axes)
}

impl ResultWriter<&MatrixState, NewObject> {
    /// Copies the transpose with the original row and column labels exchanged.
    pub fn transpose(self) -> Result<MatrixState> {
        #[cfg(feature = "algorithms")]
        {
            Ok(MatrixState {
                tensor: self.source.tensor.derived(
                    vec![
                        self.source.column_axis().clone(),
                        self.source.row_axis().clone(),
                    ],
                    self.source.tensor.representation_name(),
                    super::native_transpose::Transpose { conjugate: false },
                )?,
            })
        }
        #[cfg(not(feature = "algorithms"))]
        {
            Ok(MatrixState {
                tensor: ResultWriter {
                    source: &self.source.tensor,
                    destination: NewObject,
                }
                .axis_permutation([2_usize, 1_usize])?,
            })
        }
    }
}
impl ResultWriter<&MatrixState, NewObject> {
    /// Conjugates and transposes into an independent matrix.
    pub fn hermitian_transpose(self) -> Result<MatrixState> {
        #[cfg(feature = "algorithms")]
        {
            Ok(MatrixState {
                tensor: self.source.tensor.derived(
                    vec![
                        self.source.column_axis().clone(),
                        self.source.row_axis().clone(),
                    ],
                    self.source.tensor.representation_name(),
                    super::native_transpose::Transpose { conjugate: true },
                )?,
            })
        }
        #[cfg(not(feature = "algorithms"))]
        {
            let transposed = self.transpose()?;
            Ok(MatrixState {
                tensor: ResultWriter {
                    source: &transposed.tensor,
                    destination: NewObject,
                }
                .conjugation()?,
            })
        }
    }
    /// Applies a ready matrix to matching vector component indices.
    pub fn matrix_vector_multiplication(self, right: &VectorState) -> Result<VectorState> {
        Ok(VectorState {
            tensor: ResultWriter {
                source: &self.source.tensor,
                destination: NewObject,
            }
            .contraction(&right.tensor, [(2_usize, 1_usize)])?,
        })
    }
}

impl ResultWriter<&TensorState, NewObject> {
    /// Adds one scalar to each entry in the unchanged representation.
    pub fn scalar_addition(self, right: &crate::scalar::ScalarState) -> Result<TensorState> {
        self.source
            .scalar_action(right, crate::object::BinaryArithmetic::Addition)
    }
    /// Multiplies each entry by a scalar in the same admitted environment.
    pub fn scalar_multiplication(self, right: &crate::scalar::ScalarState) -> Result<TensorState> {
        self.source
            .scalar_action(right, crate::object::BinaryArithmetic::Multiplication)
    }
}
impl ResultWriter<&TensorState, NewObject> {
    /// Divides each entry by a nonzero same-representation scalar.
    pub fn scalar_division(self, right: &crate::scalar::ScalarState) -> Result<TensorState> {
        self.source
            .scalar_action(right, crate::object::BinaryArithmetic::Division)
    }
}
impl TensorState {
    /// Reuses the object-boundary scalar kernel without materializing a broadcast array.
    fn scalar_action(
        &self,
        right: &crate::scalar::ScalarState,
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
