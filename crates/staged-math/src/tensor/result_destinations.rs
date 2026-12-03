//! Operation-specific ownership adapters, including reductions into lower-order objects.
use super::{
    Matrix, MatrixState, MatrixUpdate, Tensor, TensorState, Vector, VectorState, VectorUpdate,
};
use crate::{
    NewObject, Result, ResultWriter, ThisObject,
    scalar::{Scalar, ScalarState, ScalarUpdate},
};

impl VectorUpdate {
    /// Preserves the vector's one-axis contract without exposing a mutable tensor handle.
    pub(crate) fn from_assignment(destination: &Vector, values: Vector) -> Result<Self> {
        Ok(Self {
            tensor: super::TensorUpdate::from_assignment(&destination.tensor, values.tensor)?,
        })
    }
}

/// Adds definition writes and consuming results where ready writes already exist.
macro_rules! definition_destinations {($bound:path;$source:ident,$state:ident=>$output:ident,$output_state:ident,$update:ident;$method:ident($($argument:ident:$definition_type:ty=>$state_type:ty),*))=>{
    impl ResultWriter<&$source,&mut $output> {
        /// Defines an owned update into an existing compatible destination, without executing it.
        pub fn $method(self,$($argument:$definition_type),*)->Result<$update> {
            let result=ResultWriter{source:self.source,destination:NewObject}.$method($($argument),*)?;
            $update::from_assignment(self.destination,result)
        }
    }
    impl ResultWriter<$source,NewObject> {
        /// Consumes the definition on success; construction failure recovers the original source.
        pub fn $method(self,$($argument:$definition_type),*)->std::result::Result<$output,Box<crate::OperationFailure<$source>>> {
            ResultWriter{source:&self.source,destination:NewObject}.$method($($argument),*).map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
        }
    }
    impl ResultWriter<$state,NewObject> {
        /// Consumes on success; numerical/index/binding failures retain the original owner.
        pub fn $method(self,$($argument:$state_type),*)->std::result::Result<$output_state,Box<crate::OperationFailure<$state>>> {
            ResultWriter{source:&self.source,destination:NewObject}.$method($($argument),*).map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
        }
    }
};}

/// Adds supplied ready results of the correct rank; no resizing or rebinding occurs.
macro_rules! result_destinations {($bound:path;$source:ident,$state:ident=>$output:ident,$output_state:ident,$update:ident;$method:ident($($argument:ident:$definition_type:ty=>$state_type:ty),*))=>{
    definition_destinations!($bound;$source,$state=>$output,$output_state,$update;$method($($argument:$definition_type=>$state_type),*));
    impl ResultWriter<&$state,&mut $output_state> {
        /// Computes the complete result before writing supplied storage; numerical failure preserves it.
        pub fn $method(self,$($argument:$state_type),*)->Result<()> {
            let result=ResultWriter{source:self.source,destination:NewObject}.$method($($argument),*)?;
            self.destination.assign_result(&result)
        }
    }
};}

/// In-place operations are admitted only when the mathematical result has the receiver's role.
macro_rules! in_place {($bound:path;$source:ident,$state:ident,$update:ident;$method:ident($($argument:ident:$definition_type:ty=>$state_type:ty),*))=>{
    impl ResultWriter<&mut $source,ThisObject> {
        /// Defines a future write into this object while preserving its logical/numerical binding.
        pub fn $method(self,$($argument:$definition_type),*)->Result<$update> {
            let result=ResultWriter{source:&*self.source,destination:NewObject}.$method($($argument),*)?;
            $update::from_assignment(self.source,result)
        }
    }
    impl ResultWriter<&mut $state,ThisObject> {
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
definition_destinations!(NumericDomain;Matrix,MatrixState=>Matrix,MatrixState,MatrixUpdate;matrix_multiplication(right:&Matrix =>&MatrixState));
impl ResultWriter<&mut Matrix, ThisObject> {
    /// Defines an in-place matrix product when its result fits the fixed destination signature.
    pub fn matrix_multiplication(self, right: &Matrix) -> Result<MatrixUpdate> {
        let result = ResultWriter {
            source: &*self.source,
            destination: NewObject,
        }
        .matrix_multiplication(right)?;
        MatrixUpdate::from_assignment(self.source, result)
    }
}
result_destinations!(NumericDomain;Matrix,MatrixState=>Vector,VectorState,VectorUpdate;matrix_vector_multiplication(right:&Vector =>&VectorState));
result_destinations!(NumericDomain;Vector,VectorState=>Vector,VectorState,VectorUpdate;cross_product(right:&Vector =>&VectorState));
in_place!(NumericDomain;Vector,VectorState,VectorUpdate;cross_product(right:&Vector =>&VectorState));
result_destinations!(NumericDomain;Vector,VectorState=>Scalar,ScalarState,ScalarUpdate;bilinear_inner_product(right:&Vector =>&VectorState));
result_destinations!(NumericDomain;Vector,VectorState=>Scalar,ScalarState,ScalarUpdate;hermitian_inner_product(right:&Vector =>&VectorState));
result_destinations!(NumericDomain;Matrix,MatrixState=>Scalar,ScalarState,ScalarUpdate;trace());
result_destinations!(NumericDomain;Tensor,TensorState=>Scalar,ScalarState,ScalarUpdate;summation());
result_destinations!(NumericDomain;Tensor,TensorState=>Scalar,ScalarState,ScalarUpdate;bilinear_inner_product(right:&Tensor =>&TensorState));
result_destinations!(NumericDomain;Tensor,TensorState=>Scalar,ScalarState,ScalarUpdate;hermitian_inner_product(right:&Tensor =>&TensorState));

impl ResultWriter<&Vector, &mut Matrix> {
    /// Defines a wedge-product update using the destination's declared row and column names.
    pub fn exterior_product(self, right: &Vector) -> Result<MatrixUpdate> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .exterior_product(right)?;
        MatrixUpdate::from_assignment(self.destination, result)
    }
}
impl ResultWriter<&VectorState, &mut MatrixState> {
    /// Writes the complete checked wedge product; destination axes and representation stay fixed.
    pub fn exterior_product(self, right: &VectorState) -> Result<()> {
        let result = ResultWriter {
            source: self.source,
            destination: NewObject,
        }
        .exterior_product(right)?;
        self.destination.assign_result(&result)
    }
}
impl ResultWriter<Vector, NewObject> {
    /// Consumes on success; construction failure returns the original vector definition.
    pub fn exterior_product(
        self,
        right: &Vector,
    ) -> std::result::Result<Matrix, Box<crate::OperationFailure<Vector>>> {
        ResultWriter {
            source: &self.source,
            destination: NewObject,
        }
        .exterior_product(right)
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl ResultWriter<VectorState, NewObject> {
    /// Consumes on success; numerical or index failure returns the unchanged vector owner.
    pub fn exterior_product(
        self,
        right: &VectorState,
    ) -> std::result::Result<MatrixState, Box<crate::OperationFailure<VectorState>>> {
        ResultWriter {
            source: &self.source,
            destination: NewObject,
        }
        .exterior_product(right)
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
