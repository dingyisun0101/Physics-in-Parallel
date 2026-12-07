//! Typed destination completion for this layer; numerical work stays in its existing implementation.
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::Scalar, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::Scalar, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::Scalar, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::scalar::Scalar, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::scalar::ScalarState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    [] (crate::scalar::Scalar, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    [] (crate::scalar::Scalar, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    [] (crate::scalar::ScalarState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    [] (crate::scalar::ScalarState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::Scalar, crate::destination::markers::Assignment, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.assignment()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::Assignment, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.assignment()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::scalar::Scalar, crate::destination::markers::BinaryFunctionApplication<R>, (&'binding2 crate::scalar::Scalar,Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_function_application::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::scalar::Scalar, crate::destination::markers::BinaryFunctionApplication<R>, (&'binding1 crate::scalar::Scalar,Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_function_application::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::BinaryFunctionApplication<R>, (&'binding2 crate::scalar::ScalarState,Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_function_application::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::BinaryFunctionApplication<R>, (&'binding1 crate::scalar::ScalarState,Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_function_application::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 mut crate::scalar::Scalar, crate::destination::markers::BinaryFunctionApplication<R>, (&'binding1 crate::scalar::Scalar,Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_function_application::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 mut crate::scalar::ScalarState, crate::destination::markers::BinaryFunctionApplication<R>, (&'binding1 crate::scalar::ScalarState,Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_function_application::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (crate::scalar::Scalar, crate::destination::markers::BinaryFunctionApplication<R>, (&'binding0 crate::scalar::Scalar,Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_function_application::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (crate::scalar::ScalarState, crate::destination::markers::BinaryFunctionApplication<R>, (&'binding0 crate::scalar::ScalarState,Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_function_application::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::Scalar, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::Scalar, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::scalar::Scalar, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::scalar::ScalarState, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    [] (crate::scalar::Scalar, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    [] (crate::scalar::ScalarState, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::Scalar, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::Scalar, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::scalar::Scalar, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::scalar::ScalarState, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    [] (crate::scalar::Scalar, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    [] (crate::scalar::ScalarState, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0, T: crate::scalar::Representation] (&'binding0 crate::scalar::Scalar, crate::destination::markers::Conversion<T>, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conversion::<T>()
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (&'binding0 crate::scalar::Scalar, crate::destination::markers::DomainEmbedding, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.domain_embedding()
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::DomainEmbedding, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.domain_embedding()
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain] (crate::scalar::Scalar, crate::destination::markers::DomainEmbedding, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.domain_embedding()
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain] (crate::scalar::ScalarState, crate::destination::markers::DomainEmbedding, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.domain_embedding()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::scalar::Scalar, crate::destination::markers::EuclideanDivision, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::scalar::Scalar, crate::destination::markers::EuclideanDivision, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::EuclideanDivision, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::EuclideanDivision, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 mut crate::scalar::Scalar, crate::destination::markers::EuclideanDivision, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::scalar::ScalarState, crate::destination::markers::EuclideanDivision, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(right)
    }
}
crate::destination::completion! {
    [Argument0: crate::scalar::ScalarOperand] (crate::scalar::Scalar, crate::destination::markers::EuclideanDivision, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::scalar::ScalarState, crate::destination::markers::EuclideanDivision, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::scalar::Scalar, crate::destination::markers::EuclideanRemainder, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::scalar::Scalar, crate::destination::markers::EuclideanRemainder, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::EuclideanRemainder, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::EuclideanRemainder, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 mut crate::scalar::Scalar, crate::destination::markers::EuclideanRemainder, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::scalar::ScalarState, crate::destination::markers::EuclideanRemainder, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(right)
    }
}
crate::destination::completion! {
    [Argument0: crate::scalar::ScalarOperand] (crate::scalar::Scalar, crate::destination::markers::EuclideanRemainder, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::scalar::ScalarState, crate::destination::markers::EuclideanRemainder, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(right)
    }
}
crate::destination::completion! {
    ['binding0, T: crate::scalar::Representation] (&'binding0 crate::scalar::Scalar, crate::destination::markers::ExactConversion<T>, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.exact_conversion::<T>()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::Scalar, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::Scalar, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::scalar::Scalar, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::scalar::ScalarState, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    [] (crate::scalar::Scalar, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    [] (crate::scalar::ScalarState, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::scalar::Scalar, crate::destination::markers::FloorDivision, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::scalar::Scalar, crate::destination::markers::FloorDivision, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::FloorDivision, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::FloorDivision, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 mut crate::scalar::Scalar, crate::destination::markers::FloorDivision, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::scalar::ScalarState, crate::destination::markers::FloorDivision, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(right)
    }
}
crate::destination::completion! {
    [Argument0: crate::scalar::ScalarOperand] (crate::scalar::Scalar, crate::destination::markers::FloorDivision, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::scalar::ScalarState, crate::destination::markers::FloorDivision, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::scalar::Scalar, crate::destination::markers::FunctionApplication<R>, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.function_application::<R>(function)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::scalar::Scalar, crate::destination::markers::FunctionApplication<R>, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.function_application::<R>(function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::FunctionApplication<R>, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.function_application::<R>(function)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::FunctionApplication<R>, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.function_application::<R>(function)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 mut crate::scalar::Scalar, crate::destination::markers::FunctionApplication<R>, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.function_application::<R>(function)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 mut crate::scalar::ScalarState, crate::destination::markers::FunctionApplication<R>, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.function_application::<R>(function)
    }
}
crate::destination::completion! {
    [R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (crate::scalar::Scalar, crate::destination::markers::FunctionApplication<R>, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.function_application::<R>(function)
    }
}
crate::destination::completion! {
    [R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (crate::scalar::ScalarState, crate::destination::markers::FunctionApplication<R>, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.function_application::<R>(function)
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::Scalar, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::scalar::Scalar, crate::destination::markers::LogicalConjunction, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::scalar::Scalar, crate::destination::markers::LogicalConjunction, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::LogicalConjunction, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::LogicalConjunction, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 mut crate::scalar::Scalar, crate::destination::markers::LogicalConjunction, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::scalar::ScalarState, crate::destination::markers::LogicalConjunction, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(right)
    }
}
crate::destination::completion! {
    [Argument0: crate::scalar::ScalarOperand] (crate::scalar::Scalar, crate::destination::markers::LogicalConjunction, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::scalar::ScalarState, crate::destination::markers::LogicalConjunction, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::scalar::Scalar, crate::destination::markers::LogicalDisjunction, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::scalar::Scalar, crate::destination::markers::LogicalDisjunction, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::LogicalDisjunction, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::LogicalDisjunction, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 mut crate::scalar::Scalar, crate::destination::markers::LogicalDisjunction, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::scalar::ScalarState, crate::destination::markers::LogicalDisjunction, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(right)
    }
}
crate::destination::completion! {
    [Argument0: crate::scalar::ScalarOperand] (crate::scalar::Scalar, crate::destination::markers::LogicalDisjunction, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::scalar::ScalarState, crate::destination::markers::LogicalDisjunction, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::Scalar, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::Scalar, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::scalar::Scalar, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::scalar::ScalarState, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    [] (crate::scalar::Scalar, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    [] (crate::scalar::ScalarState, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::Scalar, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::Scalar, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::scalar::Scalar, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::scalar::ScalarState, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    [] (crate::scalar::Scalar, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    [] (crate::scalar::ScalarState, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::Scalar, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::Scalar, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::scalar::Scalar, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::scalar::ScalarState, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    [] (crate::scalar::Scalar, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    [] (crate::scalar::ScalarState, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::scalar::Scalar, crate::destination::markers::ScalarAddition, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::scalar::Scalar, crate::destination::markers::ScalarAddition, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::ScalarAddition, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::ScalarAddition, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 mut crate::scalar::Scalar, crate::destination::markers::ScalarAddition, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::scalar::ScalarState, crate::destination::markers::ScalarAddition, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    [Argument0: crate::scalar::ScalarOperand] (crate::scalar::Scalar, crate::destination::markers::ScalarAddition, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::scalar::ScalarState, crate::destination::markers::ScalarAddition, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::scalar::Scalar, crate::destination::markers::ScalarAddition, (Argument0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::scalar::Scalar>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, E: crate::domain::NumericDomain] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::ScalarAddition, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::scalar::ScalarState>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain, Argument0: crate::scalar::ScalarOperand] (crate::scalar::Scalar, crate::destination::markers::ScalarAddition, (Argument0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (crate::scalar::ScalarState, crate::destination::markers::ScalarAddition, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::scalar::Scalar, crate::destination::markers::ScalarDivision, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::scalar::Scalar, crate::destination::markers::ScalarDivision, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::ScalarDivision, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::ScalarDivision, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 mut crate::scalar::Scalar, crate::destination::markers::ScalarDivision, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::scalar::ScalarState, crate::destination::markers::ScalarDivision, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    [Argument0: crate::scalar::ScalarOperand] (crate::scalar::Scalar, crate::destination::markers::ScalarDivision, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::scalar::ScalarState, crate::destination::markers::ScalarDivision, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::scalar::Scalar, crate::destination::markers::ScalarDivision, (Argument0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::scalar::Scalar>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, E: crate::domain::NumericDomain] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::ScalarDivision, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::scalar::ScalarState>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain, Argument0: crate::scalar::ScalarOperand] (crate::scalar::Scalar, crate::destination::markers::ScalarDivision, (Argument0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (crate::scalar::ScalarState, crate::destination::markers::ScalarDivision, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::scalar::Scalar, crate::destination::markers::ScalarMultiplication, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::scalar::Scalar, crate::destination::markers::ScalarMultiplication, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::ScalarMultiplication, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::ScalarMultiplication, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 mut crate::scalar::Scalar, crate::destination::markers::ScalarMultiplication, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::scalar::ScalarState, crate::destination::markers::ScalarMultiplication, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    [Argument0: crate::scalar::ScalarOperand] (crate::scalar::Scalar, crate::destination::markers::ScalarMultiplication, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::scalar::ScalarState, crate::destination::markers::ScalarMultiplication, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::scalar::Scalar, crate::destination::markers::ScalarMultiplication, (Argument0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::scalar::Scalar>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, E: crate::domain::NumericDomain] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::ScalarMultiplication, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::scalar::ScalarState>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain, Argument0: crate::scalar::ScalarOperand] (crate::scalar::Scalar, crate::destination::markers::ScalarMultiplication, (Argument0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (crate::scalar::ScalarState, crate::destination::markers::ScalarMultiplication, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::scalar::Scalar, crate::destination::markers::ScalarSubtraction, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::scalar::Scalar, crate::destination::markers::ScalarSubtraction, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::ScalarSubtraction, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::ScalarSubtraction, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 mut crate::scalar::Scalar, crate::destination::markers::ScalarSubtraction, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::scalar::ScalarState, crate::destination::markers::ScalarSubtraction, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_subtraction(right)
    }
}
crate::destination::completion! {
    [Argument0: crate::scalar::ScalarOperand] (crate::scalar::Scalar, crate::destination::markers::ScalarSubtraction, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::scalar::ScalarState, crate::destination::markers::ScalarSubtraction, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::scalar::Scalar, crate::destination::markers::ScalarSubtraction, (Argument0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::scalar::Scalar>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, E: crate::domain::NumericDomain] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::ScalarSubtraction, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::scalar::ScalarState>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_subtraction(right)
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain, Argument0: crate::scalar::ScalarOperand] (crate::scalar::Scalar, crate::destination::markers::ScalarSubtraction, (Argument0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (crate::scalar::ScalarState, crate::destination::markers::ScalarSubtraction, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::Scalar, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::Scalar, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::scalar::Scalar, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::scalar::ScalarState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    [] (crate::scalar::Scalar, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    [] (crate::scalar::ScalarState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (&'binding0 crate::scalar::Scalar, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::scalar::Scalar>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::scalar::ScalarState>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain] (crate::scalar::Scalar, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain] (crate::scalar::ScalarState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::Scalar, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::Scalar, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::Scalar, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::scalar::Scalar, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::scalar::ScalarState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::scalar::Scalar, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::scalar::Scalar, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::scalar::ScalarState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::scalar::ScalarState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::Scalar, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::Scalar, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::scalar::ScalarState, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::scalar::Scalar, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::scalar::ScalarState, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    [] (crate::scalar::Scalar, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::scalar::Scalar>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    [] (crate::scalar::ScalarState, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::scalar::ScalarState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
impl crate::destination::source::Source for crate::scalar::Scalar {}
impl crate::destination::source::Source for crate::scalar::ScalarState {}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for &crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for &crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for &mut crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for &mut crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Assignment>
    for &crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::Assignment>
    for &crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for &crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for &crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for &mut crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for &mut crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for &crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for &crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for &mut crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for &mut crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::DomainEmbedding>
    for &crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::DomainEmbedding>
    for &crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::DomainEmbedding>
    for crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::DomainEmbedding>
    for crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for &crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for &crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for &mut crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for &mut crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for &crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for &crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for &mut crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for &mut crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for &crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for &crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for &mut crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for &mut crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for &crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for &crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for &mut crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for &mut crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for &crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for &crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for &crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for &mut crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for &mut crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for &crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for &crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for &mut crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for &mut crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for &crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for &crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for &mut crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for &mut crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for &crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for &crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for &mut crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for &mut crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for &crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for &crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for &mut crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for &mut crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for &crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for &crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for &mut crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for &mut crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for &crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for &crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for &mut crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for &mut crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for &crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for &crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for &mut crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for &mut crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarSubtraction>
    for &crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarSubtraction>
    for &crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarSubtraction>
    for &mut crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarSubtraction>
    for &mut crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarSubtraction>
    for crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarSubtraction>
    for crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for &crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for &crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for &mut crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for &mut crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for &crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for &crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for &mut crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for &mut crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for &crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for &crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for &mut crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for &mut crate::scalar::ScalarState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for crate::scalar::Scalar
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for crate::scalar::ScalarState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::BinaryFunctionApplication<Parameter0>,
    > for &crate::scalar::Scalar
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::BinaryFunctionApplication<Parameter0>,
    > for &crate::scalar::ScalarState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::BinaryFunctionApplication<Parameter0>,
    > for &mut crate::scalar::Scalar
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::BinaryFunctionApplication<Parameter0>,
    > for &mut crate::scalar::ScalarState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::BinaryFunctionApplication<Parameter0>,
    > for crate::scalar::Scalar
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::BinaryFunctionApplication<Parameter0>,
    > for crate::scalar::ScalarState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<crate::destination::markers::Conversion<Parameter0>>
    for &crate::scalar::Scalar
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<crate::destination::markers::ExactConversion<Parameter0>>
    for &crate::scalar::Scalar
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::FunctionApplication<Parameter0>,
    > for &crate::scalar::Scalar
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::FunctionApplication<Parameter0>,
    > for &crate::scalar::ScalarState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::FunctionApplication<Parameter0>,
    > for &mut crate::scalar::Scalar
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::FunctionApplication<Parameter0>,
    > for &mut crate::scalar::ScalarState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::FunctionApplication<Parameter0>,
    > for crate::scalar::Scalar
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::FunctionApplication<Parameter0>,
    > for crate::scalar::ScalarState
{
}
