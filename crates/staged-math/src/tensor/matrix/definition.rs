use super::ranked::{container_axis, ranked_container};
use crate::{Result, domain::Axis};

ranked_container!(
    Matrix,
    PreparedMatrix,
    MatrixState,
    MatrixObservation,
    MatrixUpdate,
    2
);

impl Matrix {
    /// Declares row and column axes and an optional deferred initializer without choosing dtype.
    pub fn declare(
        row: Axis,
        column: Axis,
        initializer: Option<crate::initialization::Initializer>,
    ) -> Result<Self> {
        Self::from_tensor(&super::Tensor::declare([row, column], initializer)?)
    }
    /// Describes row-then-column indices; tensor order is distinct from algebraic rank.
    #[cfg(feature = "algorithms")]
    pub(crate) fn from_initializer(
        row_axis: Axis,
        column_axis: Axis,
        initializer: impl crate::initialization::InitializerRecipe<Matrix>,
    ) -> Result<Self> {
        let axes = [row_axis, column_axis];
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
container_axis!(row_axis, 0, "Borrows the matrix's declared row indices."; Matrix, MatrixState, MatrixObservation);
container_axis!(column_axis, 1, "Borrows the matrix's declared column indices."; Matrix, MatrixState, MatrixObservation);

impl crate::ResultWriter<&Matrix, crate::NewObject> {
    /// Swaps row and column arguments into an independent numerical result.
    pub fn transpose(self) -> Result<Matrix> {
        #[cfg(feature = "algorithms")]
        {
            Ok(Matrix {
                tensor: super::Tensor::from_definition(
                    crate::object::InferredDefinition::primitive(
                        vec![
                            self.source.column_axis().clone(),
                            self.source.row_axis().clone(),
                        ]
                        .into(),
                        vec![crate::preparation::CapturedObject::new(
                            self.source.tensor.definition.clone(),
                        )],
                        super::native_transpose::Transpose { conjugate: false },
                    )?,
                ),
            })
        }
        #[cfg(not(feature = "algorithms"))]
        {
            use crate::WriteResultTo;
            let transposed = (&self.source.tensor)
                .write_result_to(crate::NewObject)
                .axis_permutation([2_usize, 1_usize])?;
            Ok(Matrix { tensor: transposed })
        }
    }
}
impl crate::ResultWriter<&Matrix, crate::NewObject> {
    /// Conjugates while swapping row and column arguments.
    pub fn hermitian_transpose(self) -> Result<Matrix> {
        #[cfg(feature = "algorithms")]
        {
            Ok(Matrix {
                tensor: super::Tensor::from_definition(
                    crate::object::InferredDefinition::primitive(
                        vec![
                            self.source.column_axis().clone(),
                            self.source.row_axis().clone(),
                        ]
                        .into(),
                        vec![crate::preparation::CapturedObject::new(
                            self.source.tensor.definition.clone(),
                        )],
                        super::native_transpose::Transpose { conjugate: true },
                    )?,
                ),
            })
        }
        #[cfg(not(feature = "algorithms"))]
        {
            use crate::WriteResultTo;
            let transposed = crate::ResultWriter {
                source: self.source,
                destination: crate::NewObject,
            }
            .transpose()?;
            Ok(Matrix {
                tensor: (&transposed.tensor)
                    .write_result_to(crate::NewObject)
                    .conjugation()?,
            })
        }
    }
    /// Contracts the left column indices with the right row indices in logical order.
    pub fn matrix_multiplication(self, right: &Matrix) -> Result<Matrix> {
        let (axes, mut operation) = super::algebra::contraction_signature(
            self.source.axes(),
            right.axes(),
            [(2_usize, 1_usize)],
            false,
            [] as [(&str, &str); 0],
        )?;
        operation.preserve_matrix_structure = true;
        Ok(Matrix {
            tensor: super::Tensor::from_definition(crate::object::InferredDefinition::primitive(
                axes.into(),
                vec![
                    crate::preparation::CapturedObject::new(self.source.tensor.definition.clone()),
                    crate::preparation::CapturedObject::new(right.tensor.definition.clone()),
                ],
                operation,
            )?),
        })
    }
    /// Applies a matrix to a vector with the same column/component index set.
    /// Dense fields use the qualified native CPU product algorithm when enabled;
    /// its reduction order can differ from the general logical tensor fold.
    pub fn matrix_vector_multiplication(self, right: &super::Vector) -> Result<super::Vector> {
        use crate::WriteResultTo;
        super::Vector::from_tensor(
            &(&self.source.tensor)
                .write_result_to(crate::NewObject)
                .contraction(right.as_tensor(), [(2_usize, 1_usize)])?,
        )
    }
}

super::ranked_operations::ranked_operations!(Matrix, MatrixState, MatrixUpdate);

impl crate::ResultWriter<&MatrixState, crate::NewObject> {
    /// Multiplies ready matrices without host observations or implicit conversions.
    pub fn matrix_multiplication(self, right: &MatrixState) -> Result<MatrixState> {
        if self.source.column_axis().index_set() != right.row_axis().index_set() {
            return Err(crate::Error::new(
                crate::ErrorKind::Indices,
                "matrix product contracted index sets differ",
            ));
        }
        let operation = crate::preparation::ProductPrimitive {
            native: crate::tensor::product_provider(),
            preserve_matrix_structure: true,
            left: vec![0, 2],
            right: vec![2, 1],
            contracted: vec![self.source.column_axis().len()],
            conjugate_left: false,
        };
        Ok(MatrixState {
            tensor: self.source.tensor.derived_with(
                &right.tensor,
                vec![self.source.row_axis().clone(), right.column_axis().clone()],
                operation,
            )?,
        })
    }
}
impl crate::ResultWriter<&MatrixState, &mut MatrixState> {
    /// Writes a complete checked matrix product into a compatible existing matrix.
    pub fn matrix_multiplication(self, right: &MatrixState) -> Result<()> {
        let result = crate::ResultWriter {
            source: self.source,
            destination: crate::NewObject,
        }
        .matrix_multiplication(right)?;
        self.destination.tensor.assign_result(&result.tensor)
    }
}
impl crate::ResultWriter<&mut MatrixState, crate::ThisObject> {
    /// Replaces the receiver with its checked product while retaining its shape and type.
    pub fn matrix_multiplication(self, right: &MatrixState) -> Result<()> {
        let result = crate::ResultWriter {
            source: &*self.source,
            destination: crate::NewObject,
        }
        .matrix_multiplication(right)?;
        self.source.tensor.assign_result(&result.tensor)
    }
}

impl crate::ResultWriter<&Matrix, crate::NewObject> {
    /// Sums diagonal values of a square operator in the unchanged representation.
    pub fn trace(self) -> Result<crate::scalar::Scalar> {
        if self.source.row_axis().index_set() != self.source.column_axis().index_set() {
            return Err(crate::Error::new(
                crate::ErrorKind::Indices,
                "trace requires identical row and column index sets",
            ));
        }
        Ok(crate::scalar::Scalar::from_definition(
            crate::object::InferredDefinition::primitive(
                std::sync::Arc::from([]),
                vec![crate::preparation::CapturedObject::new(
                    self.source.tensor.definition.clone(),
                )],
                crate::preparation::TracePrimitive(self.source.row_axis().len()),
            )?,
        ))
    }
}

#[cfg(feature = "algorithms")]
impl MatrixState {
    /// Assigns an algorithm result without exposing mutable shape replacement to other layers.
    pub(crate) fn assign_state(&mut self, result: &Self) -> Result<()> {
        self.tensor.assign_result(&result.tensor)
    }
}

impl MatrixUpdate {
    /// Accepts an algorithm's update only after checking the ranked destination invariant.
    pub(crate) fn from_assignment(destination: &Matrix, values: Matrix) -> Result<Self> {
        crate::domain::compatible_axes(destination.axes(), values.axes())?;
        Ok(Self {
            tensor: super::TensorUpdate {
                destination: destination.tensor.clone(),
                values: values.tensor,
            },
        })
    }
}

crate::object::host_mappings!(
    Matrix,
    MatrixState,
    MatrixUpdate,
    entrywise_mapping,
    binary_entrywise_mapping,
    tensor
);

super::ranked_operations::ranked_method!(@forward Matrix,MatrixState,MatrixUpdate;[] crate::domain::Inferred;frobenius_normalization=>euclidean_normalization());

super::ranked_operations::ranked_method!(Matrix,MatrixState,MatrixUpdate;[] crate::domain::Inferred;axis_scalar_multiplication(component_axis:impl Into<crate::domain::AxisSelector> => impl Into<crate::domain::AxisSelector>;component_axis,scales:&crate::tensor::Vector => &crate::tensor::VectorState;&scales.tensor));
