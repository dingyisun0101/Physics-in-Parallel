//! Consuming operations retain the source owner when an operation fails.
use super::Scalar;
impl<D: crate::domain::NumericDomain> crate::ResultWriter<Scalar<D>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn scalar_addition(
        self,
        right: &Scalar<D>,
    ) -> std::result::Result<Scalar<D>, Box<crate::OperationFailure<Scalar<D>>>> {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .scalar_addition(right)
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl<D: crate::domain::NumericDomain> crate::ResultWriter<Scalar<D>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn scalar_subtraction(
        self,
        right: &Scalar<D>,
    ) -> std::result::Result<Scalar<D>, Box<crate::OperationFailure<Scalar<D>>>> {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .scalar_subtraction(right)
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl<D: crate::domain::NumericDomain> crate::ResultWriter<Scalar<D>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn scalar_multiplication(
        self,
        right: &Scalar<D>,
    ) -> std::result::Result<Scalar<D>, Box<crate::OperationFailure<Scalar<D>>>> {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .scalar_multiplication(right)
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl<D: crate::domain::FieldDomain> crate::ResultWriter<Scalar<D>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn scalar_division(
        self,
        right: &Scalar<D>,
    ) -> std::result::Result<Scalar<D>, Box<crate::OperationFailure<Scalar<D>>>> {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .scalar_division(right)
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl crate::ResultWriter<Scalar<crate::domain::Integer>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn floor_division(
        self,
        right: &Scalar<crate::domain::Integer>,
    ) -> std::result::Result<
        Scalar<crate::domain::Integer>,
        Box<crate::OperationFailure<Scalar<crate::domain::Integer>>>,
    > {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .floor_division(right)
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl crate::ResultWriter<Scalar<crate::domain::Integer>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn euclidean_division(
        self,
        right: &Scalar<crate::domain::Integer>,
    ) -> std::result::Result<
        Scalar<crate::domain::Integer>,
        Box<crate::OperationFailure<Scalar<crate::domain::Integer>>>,
    > {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .euclidean_division(right)
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl crate::ResultWriter<Scalar<crate::domain::Integer>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn euclidean_remainder(
        self,
        right: &Scalar<crate::domain::Integer>,
    ) -> std::result::Result<
        Scalar<crate::domain::Integer>,
        Box<crate::OperationFailure<Scalar<crate::domain::Integer>>>,
    > {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .euclidean_remainder(right)
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl crate::ResultWriter<Scalar<crate::domain::Boolean>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn logical_conjunction(
        self,
        right: &Scalar<crate::domain::Boolean>,
    ) -> std::result::Result<
        Scalar<crate::domain::Boolean>,
        Box<crate::OperationFailure<Scalar<crate::domain::Boolean>>>,
    > {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .logical_conjunction(right)
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl crate::ResultWriter<Scalar<crate::domain::Boolean>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn logical_disjunction(
        self,
        right: &Scalar<crate::domain::Boolean>,
    ) -> std::result::Result<
        Scalar<crate::domain::Boolean>,
        Box<crate::OperationFailure<Scalar<crate::domain::Boolean>>>,
    > {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .logical_disjunction(right)
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl<D: crate::domain::NumericDomain> crate::ResultWriter<Scalar<D>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn negation(
        self,
    ) -> std::result::Result<Scalar<D>, Box<crate::OperationFailure<Scalar<D>>>> {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .negation()
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl<D: crate::domain::NumericDomain> crate::ResultWriter<Scalar<D>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn conjugation(
        self,
    ) -> std::result::Result<Scalar<D>, Box<crate::OperationFailure<Scalar<D>>>> {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .conjugation()
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl<D: crate::domain::OrderedNumericDomain> crate::ResultWriter<Scalar<D>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn absolute_value(
        self,
    ) -> std::result::Result<Scalar<D>, Box<crate::OperationFailure<Scalar<D>>>> {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .absolute_value()
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl<D: crate::domain::FieldDomain> crate::ResultWriter<Scalar<D>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn square_root(
        self,
    ) -> std::result::Result<Scalar<D>, Box<crate::OperationFailure<Scalar<D>>>> {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .square_root()
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl crate::ResultWriter<Scalar<crate::domain::Real>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn floor(
        self,
    ) -> std::result::Result<
        Scalar<crate::domain::Real>,
        Box<crate::OperationFailure<Scalar<crate::domain::Real>>>,
    > {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .floor()
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl crate::ResultWriter<Scalar<crate::domain::Real>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn ceiling(
        self,
    ) -> std::result::Result<
        Scalar<crate::domain::Real>,
        Box<crate::OperationFailure<Scalar<crate::domain::Real>>>,
    > {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .ceiling()
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl crate::ResultWriter<Scalar<crate::domain::Real>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn truncation(
        self,
    ) -> std::result::Result<
        Scalar<crate::domain::Real>,
        Box<crate::OperationFailure<Scalar<crate::domain::Real>>>,
    > {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .truncation()
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl crate::ResultWriter<Scalar<crate::domain::Real>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn nearest_integer(
        self,
    ) -> std::result::Result<
        Scalar<crate::domain::Real>,
        Box<crate::OperationFailure<Scalar<crate::domain::Real>>>,
    > {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .nearest_integer()
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
impl crate::ResultWriter<Scalar<crate::domain::Boolean>, crate::NewObject> {
    /// Consumes the receiver on success; failure retains its source owner.
    pub fn logical_negation(
        self,
    ) -> std::result::Result<
        Scalar<crate::domain::Boolean>,
        Box<crate::OperationFailure<Scalar<crate::domain::Boolean>>>,
    > {
        crate::ResultWriter {
            source: &self.source,
            destination: crate::NewObject,
        }
        .logical_negation()
        .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
    }
}
