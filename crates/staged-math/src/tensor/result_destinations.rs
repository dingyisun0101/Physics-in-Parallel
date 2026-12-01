//! Operation-specific ownership adapters, including reductions into lower-order objects.
use super::{
    Matrix, MatrixState, MatrixUpdate, Tensor, TensorState, Vector, VectorState, VectorUpdate,
};
use crate::{
    NewObject, Result, ResultWriter, ThisObject,
    domain::{Domain, NumericDomain},
    scalar::{Scalar, ScalarState, ScalarUpdate},
};

impl<D: Domain> VectorUpdate<D> {
    /// Preserves the vector's one-axis contract without exposing a mutable tensor handle.
    pub(crate) fn from_assignment(destination: &Vector<D>, values: Vector<D>) -> Result<Self> {
        Ok(Self {
            tensor: super::TensorUpdate::from_assignment(&destination.tensor, values.tensor)?,
        })
    }
}

/// Adds definition writes and consuming results where ready writes already exist.
macro_rules! definition_destinations {($bound:path;$source:ident,$state:ident=>$output:ident,$output_state:ident,$update:ident;$method:ident($($argument:ident:$definition_type:ty=>$state_type:ty),*))=>{
    impl<D:$bound> ResultWriter<&$source<D>,&mut $output<D>> {
        /// Defines an owned update into an existing compatible destination, without executing it.
        pub fn $method(self,$($argument:$definition_type),*)->Result<$update<D>> {
            let result=ResultWriter{source:self.source,destination:NewObject}.$method($($argument),*)?;
            $update::from_assignment(self.destination,result)
        }
    }
    impl<D:$bound> ResultWriter<$source<D>,NewObject> {
        /// Consumes the definition on success; construction failure recovers the original source.
        pub fn $method(self,$($argument:$definition_type),*)->std::result::Result<$output<D>,Box<crate::OperationFailure<$source<D>>>> {
            ResultWriter{source:&self.source,destination:NewObject}.$method($($argument),*).map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
        }
    }
    impl<D:$bound> ResultWriter<$state<D>,NewObject> {
        /// Consumes on success; numerical/index/binding failures retain the original owner.
        pub fn $method(self,$($argument:$state_type),*)->std::result::Result<$output_state<D>,Box<crate::OperationFailure<$state<D>>>> {
            ResultWriter{source:&self.source,destination:NewObject}.$method($($argument),*).map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
        }
    }
};}

/// Adds supplied ready results of the correct rank; no resizing or rebinding occurs.
macro_rules! result_destinations {($bound:path;$source:ident,$state:ident=>$output:ident,$output_state:ident,$update:ident;$method:ident($($argument:ident:$definition_type:ty=>$state_type:ty),*))=>{
    definition_destinations!($bound;$source,$state=>$output,$output_state,$update;$method($($argument:$definition_type=>$state_type),*));
    impl<D:$bound> ResultWriter<&$state<D>,&mut $output_state<D>> {
        /// Computes the complete result before writing supplied storage; numerical failure preserves it.
        pub fn $method(self,$($argument:$state_type),*)->Result<()> {
            let result=ResultWriter{source:self.source,destination:NewObject}.$method($($argument),*)?;
            self.destination.assign_result(&result)
        }
    }
};}

/// In-place operations are admitted only when the mathematical result has the receiver's role.
macro_rules! in_place {($bound:path;$source:ident,$state:ident,$update:ident;$method:ident($($argument:ident:$definition_type:ty=>$state_type:ty),*))=>{
    impl<D:$bound> ResultWriter<&mut $source<D>,ThisObject> {
        /// Defines a future write into this object while preserving its logical/numerical binding.
        pub fn $method(self,$($argument:$definition_type),*)->Result<$update<D>> {
            let result=ResultWriter{source:&*self.source,destination:NewObject}.$method($($argument),*)?;
            $update::from_assignment(self.source,result)
        }
    }
    impl<D:$bound> ResultWriter<&mut $state<D>,ThisObject> {
        /// Writes a fully checked result in place; shape or numerical errors preserve the source.
        pub fn $method(self,$($argument:$state_type),*)->Result<()> {
            let result=ResultWriter{source:&*self.source,destination:NewObject}.$method($($argument),*)?;
            self.source.assign_result(&result)
        }
    }
};}

result_destinations!(Domain;Matrix,MatrixState=>Matrix,MatrixState,MatrixUpdate;transpose());
in_place!(Domain;Matrix,MatrixState,MatrixUpdate;transpose());
result_destinations!(NumericDomain;Matrix,MatrixState=>Matrix,MatrixState,MatrixUpdate;hermitian_transpose());
in_place!(NumericDomain;Matrix,MatrixState,MatrixUpdate;hermitian_transpose());
definition_destinations!(NumericDomain;Matrix,MatrixState=>Matrix,MatrixState,MatrixUpdate;matrix_multiplication(right:&Matrix<D> =>&MatrixState<D>));
impl<D: NumericDomain> ResultWriter<&mut Matrix<D>, ThisObject> {
    /// Defines an in-place matrix product when its result fits the fixed destination signature.
    pub fn matrix_multiplication(self, right: &Matrix<D>) -> Result<MatrixUpdate<D>> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .matrix_multiplication(right)?;
        MatrixUpdate::from_assignment(self.source, result)
    }
}
result_destinations!(NumericDomain;Matrix,MatrixState=>Vector,VectorState,VectorUpdate;matrix_vector_multiplication(right:&Vector<D> =>&VectorState<D>));
result_destinations!(NumericDomain;Vector,VectorState=>Vector,VectorState,VectorUpdate;cross_product(right:&Vector<D> =>&VectorState<D>));
in_place!(NumericDomain;Vector,VectorState,VectorUpdate;cross_product(right:&Vector<D> =>&VectorState<D>));
result_destinations!(NumericDomain;Vector,VectorState=>Scalar,ScalarState,ScalarUpdate;bilinear_inner_product(right:&Vector<D> =>&VectorState<D>));
result_destinations!(NumericDomain;Vector,VectorState=>Scalar,ScalarState,ScalarUpdate;hermitian_inner_product(right:&Vector<D> =>&VectorState<D>));
result_destinations!(NumericDomain;Matrix,MatrixState=>Scalar,ScalarState,ScalarUpdate;trace());
result_destinations!(NumericDomain;Tensor,TensorState=>Scalar,ScalarState,ScalarUpdate;summation());
result_destinations!(NumericDomain;Tensor,TensorState=>Scalar,ScalarState,ScalarUpdate;bilinear_inner_product(right:&Tensor<D> =>&TensorState<D>));
result_destinations!(NumericDomain;Tensor,TensorState=>Scalar,ScalarState,ScalarUpdate;hermitian_inner_product(right:&Tensor<D> =>&TensorState<D>));

impl<D: NumericDomain> ResultWriter<&Vector<D>, &mut Matrix<D>> {
    /// Defines a wedge-product update using the destination's declared row and column names.
    pub fn exterior_product(self, right: &Vector<D>) -> Result<MatrixUpdate<D>> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .exterior_product(
            right,
            self.destination.row_axis().name(),
            self.destination.column_axis().name(),
        )?;
        MatrixUpdate::from_assignment(self.destination, result)
    }
}
impl<D: NumericDomain> ResultWriter<&VectorState<D>, &mut MatrixState<D>> {
    /// Writes the complete checked wedge product; destination axes and representation stay fixed.
    pub fn exterior_product(self, right: &VectorState<D>) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .exterior_product(
            right,
            self.destination.row_axis().name(),
            self.destination.column_axis().name(),
        )?;
        self.destination.assign_result(&result)
    }
}
impl<D: NumericDomain> ResultWriter<Vector<D>, NewObject> {
    /// Consumes on success; construction failure returns the original vector definition.
    pub fn exterior_product(
        self,
        right: &Vector<D>,
        row_name: &str,
        column_name: &str,
    ) -> std::result::Result<Matrix<D>, Box<crate::OperationFailure<Vector<D>>>> {
        ResultWriter {
            source: &self.source,
            destination: NewObject,
        }
        .exterior_product(right, row_name, column_name)
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl<D: NumericDomain> ResultWriter<VectorState<D>, NewObject> {
    /// Consumes on success; numerical or index failure returns the unchanged vector owner.
    pub fn exterior_product(
        self,
        right: &VectorState<D>,
        row_name: &str,
        column_name: &str,
    ) -> std::result::Result<MatrixState<D>, Box<crate::OperationFailure<VectorState<D>>>> {
        ResultWriter {
            source: &self.source,
            destination: NewObject,
        }
        .exterior_product(right, row_name, column_name)
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
