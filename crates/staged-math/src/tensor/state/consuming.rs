//! Consuming operations retain the source owner when an operation fails.
use super::TensorState;
impl<D: crate::domain::NumericDomain> crate::ResultWriter<TensorState<D>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn tensor_addition(
        self,
        right: &TensorState<D>,
    ) -> std::result::Result<TensorState<D>, Box<crate::OperationFailure<TensorState<D>>>> {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .tensor_addition(right)
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl<D: crate::domain::NumericDomain> crate::ResultWriter<TensorState<D>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn tensor_subtraction(
        self,
        right: &TensorState<D>,
    ) -> std::result::Result<TensorState<D>, Box<crate::OperationFailure<TensorState<D>>>> {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .tensor_subtraction(right)
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl<D: crate::domain::NumericDomain> crate::ResultWriter<TensorState<D>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn tensor_multiplication(
        self,
        right: &TensorState<D>,
    ) -> std::result::Result<TensorState<D>, Box<crate::OperationFailure<TensorState<D>>>> {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .tensor_multiplication(right)
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl<D: crate::domain::FieldDomain> crate::ResultWriter<TensorState<D>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn tensor_division(
        self,
        right: &TensorState<D>,
    ) -> std::result::Result<TensorState<D>, Box<crate::OperationFailure<TensorState<D>>>> {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .tensor_division(right)
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl crate::ResultWriter<TensorState<crate::domain::Integer>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn floor_division(
        self,
        right: &TensorState<crate::domain::Integer>,
    ) -> std::result::Result<
        TensorState<crate::domain::Integer>,
        Box<crate::OperationFailure<TensorState<crate::domain::Integer>>>,
    > {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .floor_division(right)
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl crate::ResultWriter<TensorState<crate::domain::Integer>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn euclidean_division(
        self,
        right: &TensorState<crate::domain::Integer>,
    ) -> std::result::Result<
        TensorState<crate::domain::Integer>,
        Box<crate::OperationFailure<TensorState<crate::domain::Integer>>>,
    > {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .euclidean_division(right)
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl crate::ResultWriter<TensorState<crate::domain::Integer>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn euclidean_remainder(
        self,
        right: &TensorState<crate::domain::Integer>,
    ) -> std::result::Result<
        TensorState<crate::domain::Integer>,
        Box<crate::OperationFailure<TensorState<crate::domain::Integer>>>,
    > {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .euclidean_remainder(right)
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl crate::ResultWriter<TensorState<crate::domain::Boolean>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn logical_conjunction(
        self,
        right: &TensorState<crate::domain::Boolean>,
    ) -> std::result::Result<
        TensorState<crate::domain::Boolean>,
        Box<crate::OperationFailure<TensorState<crate::domain::Boolean>>>,
    > {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .logical_conjunction(right)
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl crate::ResultWriter<TensorState<crate::domain::Boolean>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn logical_disjunction(
        self,
        right: &TensorState<crate::domain::Boolean>,
    ) -> std::result::Result<
        TensorState<crate::domain::Boolean>,
        Box<crate::OperationFailure<TensorState<crate::domain::Boolean>>>,
    > {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .logical_disjunction(right)
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl<D: crate::domain::NumericDomain> crate::ResultWriter<TensorState<D>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn negation(
        self,
    ) -> std::result::Result<TensorState<D>, Box<crate::OperationFailure<TensorState<D>>>> {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .negation()
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl<D: crate::domain::NumericDomain> crate::ResultWriter<TensorState<D>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn conjugation(
        self,
    ) -> std::result::Result<TensorState<D>, Box<crate::OperationFailure<TensorState<D>>>> {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .conjugation()
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl<D: crate::domain::OrderedNumericDomain> crate::ResultWriter<TensorState<D>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn absolute_value(
        self,
    ) -> std::result::Result<TensorState<D>, Box<crate::OperationFailure<TensorState<D>>>> {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .absolute_value()
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl<D: crate::domain::FieldDomain> crate::ResultWriter<TensorState<D>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn square_root(
        self,
    ) -> std::result::Result<TensorState<D>, Box<crate::OperationFailure<TensorState<D>>>> {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .square_root()
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl crate::ResultWriter<TensorState<crate::domain::Real>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn floor(
        self,
    ) -> std::result::Result<
        TensorState<crate::domain::Real>,
        Box<crate::OperationFailure<TensorState<crate::domain::Real>>>,
    > {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .floor()
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl crate::ResultWriter<TensorState<crate::domain::Real>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn ceiling(
        self,
    ) -> std::result::Result<
        TensorState<crate::domain::Real>,
        Box<crate::OperationFailure<TensorState<crate::domain::Real>>>,
    > {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .ceiling()
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl crate::ResultWriter<TensorState<crate::domain::Real>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn truncation(
        self,
    ) -> std::result::Result<
        TensorState<crate::domain::Real>,
        Box<crate::OperationFailure<TensorState<crate::domain::Real>>>,
    > {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .truncation()
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl crate::ResultWriter<TensorState<crate::domain::Real>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn nearest_integer(
        self,
    ) -> std::result::Result<
        TensorState<crate::domain::Real>,
        Box<crate::OperationFailure<TensorState<crate::domain::Real>>>,
    > {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .nearest_integer()
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl crate::ResultWriter<TensorState<crate::domain::Boolean>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn logical_negation(
        self,
    ) -> std::result::Result<
        TensorState<crate::domain::Boolean>,
        Box<crate::OperationFailure<TensorState<crate::domain::Boolean>>>,
    > {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .logical_negation()
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
