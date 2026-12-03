//! The compute boundary converts failures into the mathematical API's common error.
impl From<staged_compute::Error> for crate::Error {
    fn from(error: staged_compute::Error) -> Self {
        crate::preparation::execution_error(error)
    }
}
