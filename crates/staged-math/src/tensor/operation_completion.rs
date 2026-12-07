//! Typed destination completion for this layer; numerical work stays in its existing implementation.
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Matrix, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Tensor, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Tensor, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Tensor, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::TensorState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::TensorState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Vector, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Vector, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Vector, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::VectorState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::VectorState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Tensor, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Tensor, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    [] (crate::tensor::TensorState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    [] (crate::tensor::TensorState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Vector, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Vector, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    [] (crate::tensor::VectorState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    [] (crate::tensor::VectorState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Matrix, crate::destination::markers::Assignment, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.assignment()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::Assignment, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.assignment()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Tensor, crate::destination::markers::Assignment, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.assignment()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::Assignment, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.assignment()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Vector, crate::destination::markers::Assignment, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.assignment()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::Assignment, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.assignment()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::AxisEuclideanNormalization, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (name,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_euclidean_normalization(name)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::AxisEuclideanNormalization, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (name,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_euclidean_normalization(name)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::AxisEuclideanNormalization, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (name,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_euclidean_normalization(name)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::AxisEuclideanNormalization, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (name,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_euclidean_normalization(name)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::AxisEuclideanNormalization, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (name,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_euclidean_normalization(name)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::AxisEuclideanNormalization, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (name,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_euclidean_normalization(name)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::Tensor, crate::destination::markers::AxisEuclideanNormalization, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (name,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_euclidean_normalization(name)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::TensorState, crate::destination::markers::AxisEuclideanNormalization, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (name,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_euclidean_normalization(name)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::AxisEuclideanNorms, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (name,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_euclidean_norms(name)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::AxisEuclideanNorms, (Argument0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (name,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_euclidean_norms(name)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::AxisEuclideanNorms, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (name,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_euclidean_norms(name)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::AxisEuclideanNorms, (Argument0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (name,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_euclidean_norms(name)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::Tensor, crate::destination::markers::AxisEuclideanNorms, (Argument0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (name,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_euclidean_norms(name)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::TensorState, crate::destination::markers::AxisEuclideanNorms, (Argument0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (name,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_euclidean_norms(name)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: IntoIterator<Item = Argument1>, Argument1: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::AxisPermutation, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (names,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_permutation(names)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = Argument1>, Argument1: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::AxisPermutation, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (names,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_permutation(names)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: IntoIterator<Item = Argument1>, Argument1: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::AxisPermutation, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (names,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_permutation(names)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = Argument1>, Argument1: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::AxisPermutation, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (names,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_permutation(names)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = Argument1>, Argument1: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::AxisPermutation, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (names,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_permutation(names)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = Argument1>, Argument1: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::AxisPermutation, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (names,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_permutation(names)
    }
}
crate::destination::completion! {
    [Argument0: IntoIterator<Item = Argument1>, Argument1: Into<crate::domain::AxisSelector>] (crate::tensor::Tensor, crate::destination::markers::AxisPermutation, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (names,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_permutation(names)
    }
}
crate::destination::completion! {
    [Argument0: IntoIterator<Item = Argument1>, Argument1: Into<crate::domain::AxisSelector>] (crate::tensor::TensorState, crate::destination::markers::AxisPermutation, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (names,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_permutation(names)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = crate::domain::Axis>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::AxisReindexing, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (axes,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_reindexing(axes)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = crate::domain::Axis>] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::AxisReindexing, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (axes,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_reindexing(axes)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = crate::domain::Axis>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::AxisReindexing, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (axes,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_reindexing(axes)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = crate::domain::Axis>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::AxisReindexing, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (axes,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_reindexing(axes)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = crate::domain::Axis>] (&'binding0 crate::tensor::Vector, crate::destination::markers::AxisReindexing, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (axes,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_reindexing(axes)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = crate::domain::Axis>] (&'binding0 crate::tensor::VectorState, crate::destination::markers::AxisReindexing, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (axes,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_reindexing(axes)
    }
}
crate::destination::completion! {
    [Argument0: IntoIterator<Item = crate::domain::Axis>] (crate::tensor::Matrix, crate::destination::markers::AxisReindexing, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (axes,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_reindexing(axes)
    }
}
crate::destination::completion! {
    [Argument0: IntoIterator<Item = crate::domain::Axis>] (crate::tensor::MatrixState, crate::destination::markers::AxisReindexing, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (axes,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_reindexing(axes)
    }
}
crate::destination::completion! {
    [Argument0: IntoIterator<Item = crate::domain::Axis>] (crate::tensor::Tensor, crate::destination::markers::AxisReindexing, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (axes,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_reindexing(axes)
    }
}
crate::destination::completion! {
    [Argument0: IntoIterator<Item = crate::domain::Axis>] (crate::tensor::TensorState, crate::destination::markers::AxisReindexing, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (axes,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_reindexing(axes)
    }
}
crate::destination::completion! {
    [Argument0: IntoIterator<Item = crate::domain::Axis>] (crate::tensor::Vector, crate::destination::markers::AxisReindexing, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (axes,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_reindexing(axes)
    }
}
crate::destination::completion! {
    [Argument0: IntoIterator<Item = crate::domain::Axis>] (crate::tensor::VectorState, crate::destination::markers::AxisReindexing, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (axes,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_reindexing(axes)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: AsRef<str>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::AxisRenaming, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (renamings,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_renaming(renamings)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: AsRef<str>] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::AxisRenaming, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (renamings,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_renaming(renamings)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: AsRef<str>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::AxisRenaming, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (renamings,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_renaming(renamings)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: AsRef<str>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::AxisRenaming, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (renamings,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_renaming(renamings)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: AsRef<str>] (&'binding0 crate::tensor::Vector, crate::destination::markers::AxisRenaming, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (renamings,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_renaming(renamings)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: AsRef<str>] (&'binding0 crate::tensor::VectorState, crate::destination::markers::AxisRenaming, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (renamings,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_renaming(renamings)
    }
}
crate::destination::completion! {
    [Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: AsRef<str>] (crate::tensor::Matrix, crate::destination::markers::AxisRenaming, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (renamings,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_renaming(renamings)
    }
}
crate::destination::completion! {
    [Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: AsRef<str>] (crate::tensor::MatrixState, crate::destination::markers::AxisRenaming, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (renamings,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_renaming(renamings)
    }
}
crate::destination::completion! {
    [Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: AsRef<str>] (crate::tensor::Tensor, crate::destination::markers::AxisRenaming, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (renamings,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_renaming(renamings)
    }
}
crate::destination::completion! {
    [Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: AsRef<str>] (crate::tensor::TensorState, crate::destination::markers::AxisRenaming, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (renamings,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_renaming(renamings)
    }
}
crate::destination::completion! {
    [Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: AsRef<str>] (crate::tensor::Vector, crate::destination::markers::AxisRenaming, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (renamings,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_renaming(renamings)
    }
}
crate::destination::completion! {
    [Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: AsRef<str>] (crate::tensor::VectorState, crate::destination::markers::AxisRenaming, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (renamings,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_renaming(renamings)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand1: crate::initialization::InitializerRecipe<crate::tensor::Vector>, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::AxisScalarMultiplication, (Argument0,Operand1,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (component_axis,scales,) = self.arguments;
        let component_axis: crate::domain::AxisSelector = component_axis.into();
let selected_axis = component_axis.resolve(self.source.axes())?;
let scalar_axes: Vec<_> = self.source.axes().iter().enumerate().filter(|(position, _)| *position != selected_axis).map(|(_, axis)| axis.clone()).collect();
let scales = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(scales, &scalar_axes)?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_scalar_multiplication(component_axis,&scales)
    }
}
crate::destination::completion! {
    ['binding0, Operand1: crate::initialization::InitializerRecipe<crate::tensor::Vector>, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::AxisScalarMultiplication, (Argument0,Operand1,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (component_axis,scales,) = self.arguments;
        let component_axis: crate::domain::AxisSelector = component_axis.into();
let selected_axis = component_axis.resolve(self.source.axes())?;
let scalar_axes: Vec<_> = self.source.axes().iter().enumerate().filter(|(position, _)| *position != selected_axis).map(|(_, axis)| axis.clone()).collect();
let scales = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(scales, &scalar_axes)?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_scalar_multiplication(component_axis,&scales)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::AxisScalarMultiplication, (Argument0,&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (component_axis,scales,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_scalar_multiplication(component_axis,scales)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::AxisScalarMultiplication, (Argument0,&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (component_axis,scales,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_scalar_multiplication(component_axis,scales)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, 'binding3, Argument0: Into<crate::domain::AxisSelector>] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::AxisScalarMultiplication, (Argument0,&'binding3 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (component_axis,scales,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_scalar_multiplication(component_axis,scales)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, Argument0: Into<crate::domain::AxisSelector>] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::AxisScalarMultiplication, (Argument0,&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (component_axis,scales,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_scalar_multiplication(component_axis,scales)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand1: crate::initialization::InitializerRecipe<crate::tensor::Tensor>, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::AxisScalarMultiplication, (Argument0,Operand1,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (component_axis,scales,) = self.arguments;
        let component_axis: crate::domain::AxisSelector = component_axis.into();
let selected_axis = component_axis.resolve(self.source.axes())?;
let scalar_axes: Vec<_> = self.source.axes().iter().enumerate().filter(|(position, _)| *position != selected_axis).map(|(_, axis)| axis.clone()).collect();
let scales = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(scales, &scalar_axes)?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_scalar_multiplication(component_axis,&scales)
    }
}
crate::destination::completion! {
    ['binding0, Operand1: crate::initialization::InitializerRecipe<crate::tensor::Tensor>, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::AxisScalarMultiplication, (Argument0,Operand1,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (component_axis,scales,) = self.arguments;
        let component_axis: crate::domain::AxisSelector = component_axis.into();
let selected_axis = component_axis.resolve(self.source.axes())?;
let scalar_axes: Vec<_> = self.source.axes().iter().enumerate().filter(|(position, _)| *position != selected_axis).map(|(_, axis)| axis.clone()).collect();
let scales = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(scales, &scalar_axes)?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_scalar_multiplication(component_axis,&scales)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::AxisScalarMultiplication, (Argument0,&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (component_axis,scales,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_scalar_multiplication(component_axis,scales)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::AxisScalarMultiplication, (Argument0,&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (component_axis,scales,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_scalar_multiplication(component_axis,scales)
    }
}
crate::destination::completion! {
    ['binding0, Operand1: crate::initialization::InitializerRecipe<crate::tensor::Vector>, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::AxisScalarMultiplication, (Argument0,Operand1,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (component_axis,scales,) = self.arguments;
        let component_axis: crate::domain::AxisSelector = component_axis.into();
let selected_axis = component_axis.resolve(self.source.axes())?;
let scalar_axes: Vec<_> = self.source.axes().iter().enumerate().filter(|(position, _)| *position != selected_axis).map(|(_, axis)| axis.clone()).collect();
let scales = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(scales, &scalar_axes)?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_scalar_multiplication(component_axis,&scales)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::AxisScalarMultiplication, (Argument0,&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (component_axis,scales,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_scalar_multiplication(component_axis,scales)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, Argument0: Into<crate::domain::AxisSelector>] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::AxisScalarMultiplication, (Argument0,&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (component_axis,scales,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_scalar_multiplication(component_axis,scales)
    }
}
crate::destination::completion! {
    ['binding0, Operand1: crate::initialization::InitializerRecipe<crate::tensor::Tensor>, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::AxisScalarMultiplication, (Argument0,Operand1,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (component_axis,scales,) = self.arguments;
        let component_axis: crate::domain::AxisSelector = component_axis.into();
let selected_axis = component_axis.resolve(self.source.axes())?;
let scalar_axes: Vec<_> = self.source.axes().iter().enumerate().filter(|(position, _)| *position != selected_axis).map(|(_, axis)| axis.clone()).collect();
let scales = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(scales, &scalar_axes)?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_scalar_multiplication(component_axis,&scales)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::AxisScalarMultiplication, (Argument0,&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (component_axis,scales,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_scalar_multiplication(component_axis,scales)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand1: crate::initialization::InitializerRecipe<crate::tensor::Tensor>, Argument0: Into<crate::domain::AxisSelector>] (&'binding1 mut crate::tensor::TensorViewMut<'binding0>, crate::destination::markers::AxisScalarMultiplication, (Argument0,Operand1,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (component_axis,scales,) = self.arguments;
        let component_axis: crate::domain::AxisSelector = component_axis.into();
let selected_axis = component_axis.resolve(self.source.operand_axes())?;
let scalar_axes: Vec<_> = self.source.operand_axes().iter().enumerate().filter(|(position, _)| *position != selected_axis).map(|(_, axis)| axis.clone()).collect();
let scales = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(scales, &scalar_axes)?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_scalar_multiplication(component_axis,&scales)
    }
}
crate::destination::completion! {
    [Operand1: crate::initialization::InitializerRecipe<crate::tensor::Vector>, Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::Matrix, crate::destination::markers::AxisScalarMultiplication, (Argument0,Operand1,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (component_axis,scales,) = self.arguments;
        let component_axis: crate::domain::AxisSelector = component_axis.into();
let selected_axis = match component_axis.resolve(self.source.axes()) { Ok(index) => index, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
let scalar_axes: Vec<_> = self.source.axes().iter().enumerate().filter(|(position, _)| *position != selected_axis).map(|(_, axis)| axis.clone()).collect();
let scales = match crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(scales, &scalar_axes) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_scalar_multiplication(component_axis,&scales)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::MatrixState, crate::destination::markers::AxisScalarMultiplication, (Argument0,&'binding0 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (component_axis,scales,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_scalar_multiplication(component_axis,scales)
    }
}
crate::destination::completion! {
    [Operand1: crate::initialization::InitializerRecipe<crate::tensor::Tensor>, Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::Tensor, crate::destination::markers::AxisScalarMultiplication, (Argument0,Operand1,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (component_axis,scales,) = self.arguments;
        let component_axis: crate::domain::AxisSelector = component_axis.into();
let selected_axis = match component_axis.resolve(self.source.axes()) { Ok(index) => index, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
let scalar_axes: Vec<_> = self.source.axes().iter().enumerate().filter(|(position, _)| *position != selected_axis).map(|(_, axis)| axis.clone()).collect();
let scales = match crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(scales, &scalar_axes) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_scalar_multiplication(component_axis,&scales)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::TensorState, crate::destination::markers::AxisScalarMultiplication, (Argument0,&'binding0 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (component_axis,scales,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_scalar_multiplication(component_axis,scales)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::AxisSquaredEuclideanNorms, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (name,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_squared_euclidean_norms(name)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::AxisSquaredEuclideanNorms, (Argument0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (name,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_squared_euclidean_norms(name)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::AxisSquaredEuclideanNorms, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (name,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_squared_euclidean_norms(name)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::AxisSquaredEuclideanNorms, (Argument0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (name,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_squared_euclidean_norms(name)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::Tensor, crate::destination::markers::AxisSquaredEuclideanNorms, (Argument0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (name,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_squared_euclidean_norms(name)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::TensorState, crate::destination::markers::AxisSquaredEuclideanNorms, (Argument0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (name,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_squared_euclidean_norms(name)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: IntoIterator<Item = Argument1>, Argument1: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::AxisSummation, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (names,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_summation(names)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = Argument1>, Argument1: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::AxisSummation, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (names,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_summation(names)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: IntoIterator<Item = Argument1>, Argument1: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::AxisSummation, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (names,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_summation(names)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = Argument1>, Argument1: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::AxisSummation, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (names,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_summation(names)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = Argument1>, Argument1: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::AxisSummation, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (names,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_summation(names)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = Argument1>, Argument1: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::AxisSummation, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (names,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_summation(names)
    }
}
crate::destination::completion! {
    [Argument0: IntoIterator<Item = Argument1>, Argument1: Into<crate::domain::AxisSelector>] (crate::tensor::Tensor, crate::destination::markers::AxisSummation, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (names,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_summation(names)
    }
}
crate::destination::completion! {
    [Argument0: IntoIterator<Item = Argument1>, Argument1: Into<crate::domain::AxisSelector>] (crate::tensor::TensorState, crate::destination::markers::AxisSummation, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (names,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.axis_summation(names)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: Into<crate::domain::AxisSelector>, Argument3: IntoIterator<Item = (Argument4, Argument5)>, Argument4: Into<crate::domain::AxisSelector>, Argument5: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::BatchedContraction, (&'binding2 crate::tensor::Tensor,Argument0,Argument3,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,contracted,batches,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.batched_contraction(right,contracted,batches)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: Into<crate::domain::AxisSelector>, Argument3: IntoIterator<Item = (Argument4, Argument5)>, Argument4: Into<crate::domain::AxisSelector>, Argument5: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::BatchedContraction, (&'binding1 crate::tensor::Tensor,Argument0,Argument3,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (right,contracted,batches,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.batched_contraction(right,contracted,batches)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: Into<crate::domain::AxisSelector>, Argument3: IntoIterator<Item = (Argument4, Argument5)>, Argument4: Into<crate::domain::AxisSelector>, Argument5: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::BatchedContraction, (&'binding2 crate::tensor::TensorState,Argument0,Argument3,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,contracted,batches,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.batched_contraction(right,contracted,batches)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: Into<crate::domain::AxisSelector>, Argument3: IntoIterator<Item = (Argument4, Argument5)>, Argument4: Into<crate::domain::AxisSelector>, Argument5: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::BatchedContraction, (&'binding1 crate::tensor::TensorState,Argument0,Argument3,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,contracted,batches,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.batched_contraction(right,contracted,batches)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: Into<crate::domain::AxisSelector>, Argument3: IntoIterator<Item = (Argument4, Argument5)>, Argument4: Into<crate::domain::AxisSelector>, Argument5: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::BatchedContraction, (&'binding1 crate::tensor::Tensor,Argument0,Argument3,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,contracted,batches,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.batched_contraction(right,contracted,batches)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: Into<crate::domain::AxisSelector>, Argument3: IntoIterator<Item = (Argument4, Argument5)>, Argument4: Into<crate::domain::AxisSelector>, Argument5: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::BatchedContraction, (&'binding1 crate::tensor::TensorState,Argument0,Argument3,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,contracted,batches,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.batched_contraction(right,contracted,batches)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: Into<crate::domain::AxisSelector>, Argument3: IntoIterator<Item = (Argument4, Argument5)>, Argument4: Into<crate::domain::AxisSelector>, Argument5: Into<crate::domain::AxisSelector>] (crate::tensor::Tensor, crate::destination::markers::BatchedContraction, (&'binding0 crate::tensor::Tensor,Argument0,Argument3,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (right,contracted,batches,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.batched_contraction(right,contracted,batches)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: Into<crate::domain::AxisSelector>, Argument3: IntoIterator<Item = (Argument4, Argument5)>, Argument4: Into<crate::domain::AxisSelector>, Argument5: Into<crate::domain::AxisSelector>] (crate::tensor::TensorState, crate::destination::markers::BatchedContraction, (&'binding0 crate::tensor::TensorState,Argument0,Argument3,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (right,contracted,batches,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.batched_contraction(right,contracted,batches)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::BilinearInnerProduct, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.bilinear_inner_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::BilinearInnerProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.bilinear_inner_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::TensorState, crate::destination::markers::BilinearInnerProduct, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.bilinear_inner_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::BilinearInnerProduct, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.bilinear_inner_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::BilinearInnerProduct, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.bilinear_inner_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::BilinearInnerProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.bilinear_inner_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::VectorState, crate::destination::markers::BilinearInnerProduct, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.bilinear_inner_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::BilinearInnerProduct, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.bilinear_inner_product(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (crate::tensor::Tensor, crate::destination::markers::BilinearInnerProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.bilinear_inner_product(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::TensorState, crate::destination::markers::BilinearInnerProduct, (&'binding0 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.bilinear_inner_product(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (crate::tensor::Vector, crate::destination::markers::BilinearInnerProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.bilinear_inner_product(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::VectorState, crate::destination::markers::BilinearInnerProduct, (&'binding0 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.bilinear_inner_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::tensor::Matrix, crate::destination::markers::BinaryEntrywiseMapping<R>, (&'binding2 crate::tensor::Matrix,Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_entrywise_mapping::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::tensor::Matrix, crate::destination::markers::BinaryEntrywiseMapping<R>, (&'binding1 crate::tensor::Matrix,Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_entrywise_mapping::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::BinaryEntrywiseMapping<R>, (&'binding2 crate::tensor::MatrixState,Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_entrywise_mapping::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::BinaryEntrywiseMapping<R>, (&'binding1 crate::tensor::MatrixState,Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_entrywise_mapping::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::tensor::Tensor, crate::destination::markers::BinaryEntrywiseMapping<R>, (&'binding2 crate::tensor::Tensor,Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_entrywise_mapping::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::tensor::Tensor, crate::destination::markers::BinaryEntrywiseMapping<R>, (&'binding1 crate::tensor::Tensor,Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_entrywise_mapping::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::tensor::TensorState, crate::destination::markers::BinaryEntrywiseMapping<R>, (&'binding2 crate::tensor::TensorState,Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_entrywise_mapping::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::tensor::TensorState, crate::destination::markers::BinaryEntrywiseMapping<R>, (&'binding1 crate::tensor::TensorState,Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_entrywise_mapping::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::tensor::Vector, crate::destination::markers::BinaryEntrywiseMapping<R>, (&'binding2 crate::tensor::Vector,Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_entrywise_mapping::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::tensor::Vector, crate::destination::markers::BinaryEntrywiseMapping<R>, (&'binding1 crate::tensor::Vector,Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_entrywise_mapping::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::tensor::VectorState, crate::destination::markers::BinaryEntrywiseMapping<R>, (&'binding2 crate::tensor::VectorState,Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_entrywise_mapping::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::tensor::VectorState, crate::destination::markers::BinaryEntrywiseMapping<R>, (&'binding1 crate::tensor::VectorState,Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_entrywise_mapping::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::BinaryEntrywiseMapping<R>, (&'binding1 crate::tensor::Matrix,Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_entrywise_mapping::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::BinaryEntrywiseMapping<R>, (&'binding1 crate::tensor::MatrixState,Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_entrywise_mapping::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::BinaryEntrywiseMapping<R>, (&'binding1 crate::tensor::Tensor,Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_entrywise_mapping::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::BinaryEntrywiseMapping<R>, (&'binding1 crate::tensor::TensorState,Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_entrywise_mapping::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::BinaryEntrywiseMapping<R>, (&'binding1 crate::tensor::Vector,Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_entrywise_mapping::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::BinaryEntrywiseMapping<R>, (&'binding1 crate::tensor::VectorState,Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_entrywise_mapping::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (crate::tensor::Matrix, crate::destination::markers::BinaryEntrywiseMapping<R>, (&'binding0 crate::tensor::Matrix,Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_entrywise_mapping::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (crate::tensor::MatrixState, crate::destination::markers::BinaryEntrywiseMapping<R>, (&'binding0 crate::tensor::MatrixState,Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_entrywise_mapping::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (crate::tensor::Tensor, crate::destination::markers::BinaryEntrywiseMapping<R>, (&'binding0 crate::tensor::Tensor,Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_entrywise_mapping::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (crate::tensor::TensorState, crate::destination::markers::BinaryEntrywiseMapping<R>, (&'binding0 crate::tensor::TensorState,Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_entrywise_mapping::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (crate::tensor::Vector, crate::destination::markers::BinaryEntrywiseMapping<R>, (&'binding0 crate::tensor::Vector,Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_entrywise_mapping::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::Representation, Argument0: Fn(R, R) -> crate::Result<R> + Send + Sync + 'static] (crate::tensor::VectorState, crate::destination::markers::BinaryEntrywiseMapping<R>, (&'binding0 crate::tensor::VectorState,Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (right,function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.binary_entrywise_mapping::<R>(right,function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: IntoIterator<Item = crate::domain::Axis>, Argument1: IntoIterator<Item = Argument2>, Argument2: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::Broadcasting, (Argument0,Argument1,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (axes,target_arguments,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.broadcasting(axes,target_arguments)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = crate::domain::Axis>, Argument1: IntoIterator<Item = Argument2>, Argument2: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::Broadcasting, (Argument0,Argument1,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (axes,target_arguments,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.broadcasting(axes,target_arguments)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: IntoIterator<Item = crate::domain::Axis>, Argument1: IntoIterator<Item = Argument2>, Argument2: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::Broadcasting, (Argument0,Argument1,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (axes,target_arguments,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.broadcasting(axes,target_arguments)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = crate::domain::Axis>, Argument1: IntoIterator<Item = Argument2>, Argument2: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::Broadcasting, (Argument0,Argument1,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (axes,target_arguments,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.broadcasting(axes,target_arguments)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = crate::domain::Axis>, Argument1: IntoIterator<Item = Argument2>, Argument2: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::Broadcasting, (Argument0,Argument1,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (axes,target_arguments,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.broadcasting(axes,target_arguments)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = crate::domain::Axis>, Argument1: IntoIterator<Item = Argument2>, Argument2: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::Broadcasting, (Argument0,Argument1,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (axes,target_arguments,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.broadcasting(axes,target_arguments)
    }
}
crate::destination::completion! {
    [Argument0: IntoIterator<Item = crate::domain::Axis>, Argument1: IntoIterator<Item = Argument2>, Argument2: Into<crate::domain::AxisSelector>] (crate::tensor::Tensor, crate::destination::markers::Broadcasting, (Argument0,Argument1,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (axes,target_arguments,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.broadcasting(axes,target_arguments)
    }
}
crate::destination::completion! {
    [Argument0: IntoIterator<Item = crate::domain::Axis>, Argument1: IntoIterator<Item = Argument2>, Argument2: Into<crate::domain::AxisSelector>] (crate::tensor::TensorState, crate::destination::markers::Broadcasting, (Argument0,Argument1,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (axes,target_arguments,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.broadcasting(axes,target_arguments)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Matrix, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Tensor, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Tensor, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::TensorState, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Vector, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Vector, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::VectorState, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Tensor, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    [] (crate::tensor::TensorState, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Vector, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    [] (crate::tensor::VectorState, crate::destination::markers::Ceiling, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.ceiling()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Matrix, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Tensor, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Tensor, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::TensorState, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Vector, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Vector, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::VectorState, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Tensor, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::TensorState, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Vector, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::VectorState, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::tensor::Matrix, crate::destination::markers::ConstantAssignment, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::tensor::Matrix, crate::destination::markers::ConstantAssignment, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::ConstantAssignment, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::ConstantAssignment, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, 'binding3] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::ConstantAssignment, (&'binding3 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::ConstantAssignment, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::tensor::Tensor, crate::destination::markers::ConstantAssignment, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::tensor::Tensor, crate::destination::markers::ConstantAssignment, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::TensorState, crate::destination::markers::ConstantAssignment, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::ConstantAssignment, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::tensor::Vector, crate::destination::markers::ConstantAssignment, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::tensor::Vector, crate::destination::markers::ConstantAssignment, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::VectorState, crate::destination::markers::ConstantAssignment, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::ConstantAssignment, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::ConstantAssignment, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::ConstantAssignment, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::ConstantAssignment, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::ConstantAssignment, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::ConstantAssignment, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding1 mut crate::tensor::TensorViewMut<'binding0>, crate::destination::markers::ConstantAssignment, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::ConstantAssignment, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::ConstantAssignment, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    [Argument0: crate::scalar::ScalarOperand] (crate::tensor::Matrix, crate::destination::markers::ConstantAssignment, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::MatrixState, crate::destination::markers::ConstantAssignment, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    [Argument0: crate::scalar::ScalarOperand] (crate::tensor::Tensor, crate::destination::markers::ConstantAssignment, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::TensorState, crate::destination::markers::ConstantAssignment, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    [Argument0: crate::scalar::ScalarOperand] (crate::tensor::Vector, crate::destination::markers::ConstantAssignment, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::VectorState, crate::destination::markers::ConstantAssignment, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (value,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.constant_assignment(value)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::Contraction, (&'binding2 crate::tensor::Tensor,Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,pairs,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.contraction(right,pairs)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::Contraction, (&'binding1 crate::tensor::Tensor,Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (right,pairs,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.contraction(right,pairs)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::Contraction, (&'binding2 crate::tensor::TensorState,Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,pairs,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.contraction(right,pairs)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::Contraction, (&'binding1 crate::tensor::TensorState,Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,pairs,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.contraction(right,pairs)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::Contraction, (&'binding1 crate::tensor::Tensor,Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,pairs,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.contraction(right,pairs)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::Contraction, (&'binding1 crate::tensor::TensorState,Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,pairs,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.contraction(right,pairs)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: Into<crate::domain::AxisSelector>] (crate::tensor::Tensor, crate::destination::markers::Contraction, (&'binding0 crate::tensor::Tensor,Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (right,pairs,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.contraction(right,pairs)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: IntoIterator<Item = (Argument1, Argument2)>, Argument1: Into<crate::domain::AxisSelector>, Argument2: Into<crate::domain::AxisSelector>] (crate::tensor::TensorState, crate::destination::markers::Contraction, (&'binding0 crate::tensor::TensorState,Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (right,pairs,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.contraction(right,pairs)
    }
}
crate::destination::completion! {
    ['binding0, T: crate::scalar::Representation] (&'binding0 crate::tensor::Tensor, crate::destination::markers::Conversion<T>, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conversion::<T>()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::CrossProduct, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.cross_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::CrossProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.cross_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::VectorState, crate::destination::markers::CrossProduct, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.cross_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::CrossProduct, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.cross_product(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::CrossProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.cross_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::CrossProduct, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.cross_product(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (crate::tensor::Vector, crate::destination::markers::CrossProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.cross_product(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::VectorState, crate::destination::markers::CrossProduct, (&'binding0 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.cross_product(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::Matrix, crate::destination::markers::DomainEmbedding, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.domain_embedding()
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::DomainEmbedding, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.domain_embedding()
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::Tensor, crate::destination::markers::DomainEmbedding, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.domain_embedding()
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::TensorState, crate::destination::markers::DomainEmbedding, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.domain_embedding()
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::Vector, crate::destination::markers::DomainEmbedding, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.domain_embedding()
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::VectorState, crate::destination::markers::DomainEmbedding, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.domain_embedding()
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain] (crate::tensor::Matrix, crate::destination::markers::DomainEmbedding, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.domain_embedding()
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain] (crate::tensor::MatrixState, crate::destination::markers::DomainEmbedding, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.domain_embedding()
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain] (crate::tensor::Tensor, crate::destination::markers::DomainEmbedding, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.domain_embedding()
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain] (crate::tensor::TensorState, crate::destination::markers::DomainEmbedding, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.domain_embedding()
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain] (crate::tensor::Vector, crate::destination::markers::DomainEmbedding, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.domain_embedding()
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain] (crate::tensor::VectorState, crate::destination::markers::DomainEmbedding, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.domain_embedding()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::EntrywiseDivision, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::EntrywiseDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::EntrywiseDivision, (&'binding2 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::EntrywiseDivision, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, 'binding3] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::EntrywiseDivision, (&'binding3 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::EntrywiseDivision, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::EntrywiseDivision, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::EntrywiseDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::TensorState, crate::destination::markers::EntrywiseDivision, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::EntrywiseDivision, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::EntrywiseDivision, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::EntrywiseDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::VectorState, crate::destination::markers::EntrywiseDivision, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::EntrywiseDivision, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::EntrywiseDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::EntrywiseDivision, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::EntrywiseDivision, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::EntrywiseDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::EntrywiseDivision, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::EntrywiseDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::EntrywiseDivision, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (crate::tensor::Matrix, crate::destination::markers::EntrywiseDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::MatrixState, crate::destination::markers::EntrywiseDivision, (&'binding0 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (crate::tensor::Tensor, crate::destination::markers::EntrywiseDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::TensorState, crate::destination::markers::EntrywiseDivision, (&'binding0 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (crate::tensor::Vector, crate::destination::markers::EntrywiseDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::VectorState, crate::destination::markers::EntrywiseDivision, (&'binding0 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::EntrywiseDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::Matrix>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::EntrywiseDivision, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::MatrixState>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::EntrywiseDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::Tensor>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::TensorState, crate::destination::markers::EntrywiseDivision, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::TensorState>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::EntrywiseDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::Vector>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::VectorState, crate::destination::markers::EntrywiseDivision, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::VectorState>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (crate::tensor::Matrix, crate::destination::markers::EntrywiseDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (crate::tensor::MatrixState, crate::destination::markers::EntrywiseDivision, (&'binding0 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (crate::tensor::Tensor, crate::destination::markers::EntrywiseDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (crate::tensor::TensorState, crate::destination::markers::EntrywiseDivision, (&'binding0 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (crate::tensor::Vector, crate::destination::markers::EntrywiseDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (crate::tensor::VectorState, crate::destination::markers::EntrywiseDivision, (&'binding0 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::tensor::Matrix, crate::destination::markers::EntrywiseMapping<R>, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_mapping::<R>(function)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::tensor::Matrix, crate::destination::markers::EntrywiseMapping<R>, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_mapping::<R>(function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::EntrywiseMapping<R>, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_mapping::<R>(function)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::EntrywiseMapping<R>, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_mapping::<R>(function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::tensor::Tensor, crate::destination::markers::EntrywiseMapping<R>, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_mapping::<R>(function)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::tensor::Tensor, crate::destination::markers::EntrywiseMapping<R>, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_mapping::<R>(function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::tensor::TensorState, crate::destination::markers::EntrywiseMapping<R>, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_mapping::<R>(function)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::tensor::TensorState, crate::destination::markers::EntrywiseMapping<R>, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_mapping::<R>(function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::tensor::Vector, crate::destination::markers::EntrywiseMapping<R>, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_mapping::<R>(function)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::tensor::Vector, crate::destination::markers::EntrywiseMapping<R>, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_mapping::<R>(function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::tensor::VectorState, crate::destination::markers::EntrywiseMapping<R>, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_mapping::<R>(function)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 crate::tensor::VectorState, crate::destination::markers::EntrywiseMapping<R>, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_mapping::<R>(function)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::EntrywiseMapping<R>, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_mapping::<R>(function)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::EntrywiseMapping<R>, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_mapping::<R>(function)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::EntrywiseMapping<R>, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_mapping::<R>(function)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::EntrywiseMapping<R>, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_mapping::<R>(function)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::EntrywiseMapping<R>, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_mapping::<R>(function)
    }
}
crate::destination::completion! {
    ['binding0, R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::EntrywiseMapping<R>, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_mapping::<R>(function)
    }
}
crate::destination::completion! {
    [R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (crate::tensor::Matrix, crate::destination::markers::EntrywiseMapping<R>, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_mapping::<R>(function)
    }
}
crate::destination::completion! {
    [R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (crate::tensor::MatrixState, crate::destination::markers::EntrywiseMapping<R>, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_mapping::<R>(function)
    }
}
crate::destination::completion! {
    [R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (crate::tensor::Tensor, crate::destination::markers::EntrywiseMapping<R>, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_mapping::<R>(function)
    }
}
crate::destination::completion! {
    [R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (crate::tensor::TensorState, crate::destination::markers::EntrywiseMapping<R>, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_mapping::<R>(function)
    }
}
crate::destination::completion! {
    [R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (crate::tensor::Vector, crate::destination::markers::EntrywiseMapping<R>, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_mapping::<R>(function)
    }
}
crate::destination::completion! {
    [R: crate::scalar::Representation, Argument0: Fn(R) -> crate::Result<R> + Send + Sync + 'static] (crate::tensor::VectorState, crate::destination::markers::EntrywiseMapping<R>, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (function,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_mapping::<R>(function)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::EuclideanDivision, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::EuclideanDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::EuclideanDivision, (&'binding2 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::EuclideanDivision, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, 'binding3] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::EuclideanDivision, (&'binding3 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::EuclideanDivision, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::EuclideanDivision, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::EuclideanDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::TensorState, crate::destination::markers::EuclideanDivision, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::EuclideanDivision, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::EuclideanDivision, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::EuclideanDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::VectorState, crate::destination::markers::EuclideanDivision, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::EuclideanDivision, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::EuclideanDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::EuclideanDivision, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::EuclideanDivision, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::EuclideanDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::EuclideanDivision, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::EuclideanDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::EuclideanDivision, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (crate::tensor::Matrix, crate::destination::markers::EuclideanDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::MatrixState, crate::destination::markers::EuclideanDivision, (&'binding0 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (crate::tensor::Tensor, crate::destination::markers::EuclideanDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::TensorState, crate::destination::markers::EuclideanDivision, (&'binding0 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (crate::tensor::Vector, crate::destination::markers::EuclideanDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::VectorState, crate::destination::markers::EuclideanDivision, (&'binding0 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Tensor, crate::destination::markers::EuclideanNorm, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_norm()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Tensor, crate::destination::markers::EuclideanNorm, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_norm()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::EuclideanNorm, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_norm()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::TensorState, crate::destination::markers::EuclideanNorm, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_norm()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Vector, crate::destination::markers::EuclideanNorm, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_norm()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Vector, crate::destination::markers::EuclideanNorm, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_norm()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::EuclideanNorm, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_norm()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::VectorState, crate::destination::markers::EuclideanNorm, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_norm()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Tensor, crate::destination::markers::EuclideanNorm, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_norm()
    }
}
crate::destination::completion! {
    [] (crate::tensor::TensorState, crate::destination::markers::EuclideanNorm, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_norm()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Vector, crate::destination::markers::EuclideanNorm, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_norm()
    }
}
crate::destination::completion! {
    [] (crate::tensor::VectorState, crate::destination::markers::EuclideanNorm, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_norm()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::EuclideanNormalization, (), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_normalization()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::EuclideanNormalization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_normalization()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Tensor, crate::destination::markers::EuclideanNormalization, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_normalization()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Tensor, crate::destination::markers::EuclideanNormalization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_normalization()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::EuclideanNormalization, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_normalization()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::TensorState, crate::destination::markers::EuclideanNormalization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_normalization()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Vector, crate::destination::markers::EuclideanNormalization, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_normalization()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Vector, crate::destination::markers::EuclideanNormalization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_normalization()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::EuclideanNormalization, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_normalization()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::VectorState, crate::destination::markers::EuclideanNormalization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_normalization()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::EuclideanNormalization, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_normalization()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::EuclideanNormalization, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_normalization()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::EuclideanNormalization, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_normalization()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::EuclideanNormalization, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_normalization()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::EuclideanNormalization, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_normalization()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Tensor, crate::destination::markers::EuclideanNormalization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_normalization()
    }
}
crate::destination::completion! {
    [] (crate::tensor::TensorState, crate::destination::markers::EuclideanNormalization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_normalization()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Vector, crate::destination::markers::EuclideanNormalization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_normalization()
    }
}
crate::destination::completion! {
    [] (crate::tensor::VectorState, crate::destination::markers::EuclideanNormalization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_normalization()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::EuclideanRemainder, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::EuclideanRemainder, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::EuclideanRemainder, (&'binding2 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::EuclideanRemainder, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, 'binding3] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::EuclideanRemainder, (&'binding3 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::EuclideanRemainder, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::EuclideanRemainder, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::EuclideanRemainder, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::TensorState, crate::destination::markers::EuclideanRemainder, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::EuclideanRemainder, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::EuclideanRemainder, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::EuclideanRemainder, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::VectorState, crate::destination::markers::EuclideanRemainder, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::EuclideanRemainder, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::EuclideanRemainder, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::EuclideanRemainder, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::EuclideanRemainder, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::EuclideanRemainder, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::EuclideanRemainder, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::EuclideanRemainder, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::EuclideanRemainder, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (crate::tensor::Matrix, crate::destination::markers::EuclideanRemainder, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::MatrixState, crate::destination::markers::EuclideanRemainder, (&'binding0 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (crate::tensor::Tensor, crate::destination::markers::EuclideanRemainder, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::TensorState, crate::destination::markers::EuclideanRemainder, (&'binding0 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (crate::tensor::Vector, crate::destination::markers::EuclideanRemainder, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::VectorState, crate::destination::markers::EuclideanRemainder, (&'binding0 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.euclidean_remainder(right)
    }
}
crate::destination::completion! {
    ['binding0, T: crate::scalar::Representation] (&'binding0 crate::tensor::Tensor, crate::destination::markers::ExactConversion<T>, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.exact_conversion::<T>()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::ExteriorProduct, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.exterior_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::ExteriorProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.exterior_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::VectorState, crate::destination::markers::ExteriorProduct, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.exterior_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::ExteriorProduct, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.exterior_product(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (crate::tensor::Vector, crate::destination::markers::ExteriorProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.exterior_product(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::VectorState, crate::destination::markers::ExteriorProduct, (&'binding0 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.exterior_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Matrix, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Tensor, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Tensor, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::TensorState, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Vector, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Vector, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::VectorState, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Tensor, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    [] (crate::tensor::TensorState, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Vector, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    [] (crate::tensor::VectorState, crate::destination::markers::Floor, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::FloorDivision, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::FloorDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::FloorDivision, (&'binding2 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::FloorDivision, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, 'binding3] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::FloorDivision, (&'binding3 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::FloorDivision, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::FloorDivision, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::FloorDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::TensorState, crate::destination::markers::FloorDivision, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::FloorDivision, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::FloorDivision, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::FloorDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::VectorState, crate::destination::markers::FloorDivision, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::FloorDivision, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::FloorDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::FloorDivision, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::FloorDivision, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::FloorDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::FloorDivision, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::FloorDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::FloorDivision, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (crate::tensor::Matrix, crate::destination::markers::FloorDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::MatrixState, crate::destination::markers::FloorDivision, (&'binding0 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (crate::tensor::Tensor, crate::destination::markers::FloorDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::TensorState, crate::destination::markers::FloorDivision, (&'binding0 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (crate::tensor::Vector, crate::destination::markers::FloorDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::VectorState, crate::destination::markers::FloorDivision, (&'binding0 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.floor_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Matrix, crate::destination::markers::FrobeniusNorm, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.frobenius_norm()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::FrobeniusNorm, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.frobenius_norm()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::FrobeniusNorm, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.frobenius_norm()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::FrobeniusNorm, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.frobenius_norm()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::FrobeniusNorm, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.frobenius_norm()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::FrobeniusNorm, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.frobenius_norm()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Matrix, crate::destination::markers::FrobeniusNormalization, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.frobenius_normalization()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::FrobeniusNormalization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.frobenius_normalization()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::FrobeniusNormalization, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.frobenius_normalization()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::FrobeniusNormalization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.frobenius_normalization()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::FrobeniusNormalization, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.frobenius_normalization()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::FrobeniusNormalization, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.frobenius_normalization()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::FrobeniusNormalization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.frobenius_normalization()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::FrobeniusNormalization, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.frobenius_normalization()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::HadamardProduct, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::HadamardProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::HadamardProduct, (&'binding2 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::HadamardProduct, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, 'binding3] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::HadamardProduct, (&'binding3 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::HadamardProduct, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::HadamardProduct, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::HadamardProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::TensorState, crate::destination::markers::HadamardProduct, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::HadamardProduct, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::HadamardProduct, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::HadamardProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::VectorState, crate::destination::markers::HadamardProduct, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::HadamardProduct, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::HadamardProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::HadamardProduct, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::HadamardProduct, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::HadamardProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::HadamardProduct, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::HadamardProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::HadamardProduct, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (crate::tensor::Matrix, crate::destination::markers::HadamardProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::MatrixState, crate::destination::markers::HadamardProduct, (&'binding0 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (crate::tensor::Tensor, crate::destination::markers::HadamardProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::TensorState, crate::destination::markers::HadamardProduct, (&'binding0 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (crate::tensor::Vector, crate::destination::markers::HadamardProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::VectorState, crate::destination::markers::HadamardProduct, (&'binding0 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::HadamardProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::Matrix>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::HadamardProduct, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::MatrixState>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::HadamardProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::Tensor>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::TensorState, crate::destination::markers::HadamardProduct, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::TensorState>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::HadamardProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::Vector>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::VectorState, crate::destination::markers::HadamardProduct, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::VectorState>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (crate::tensor::Matrix, crate::destination::markers::HadamardProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (crate::tensor::MatrixState, crate::destination::markers::HadamardProduct, (&'binding0 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (crate::tensor::Tensor, crate::destination::markers::HadamardProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (crate::tensor::TensorState, crate::destination::markers::HadamardProduct, (&'binding0 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (crate::tensor::Vector, crate::destination::markers::HadamardProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (crate::tensor::VectorState, crate::destination::markers::HadamardProduct, (&'binding0 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::HermitianInnerProduct, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hermitian_inner_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::HermitianInnerProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hermitian_inner_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::TensorState, crate::destination::markers::HermitianInnerProduct, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hermitian_inner_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::HermitianInnerProduct, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hermitian_inner_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::HermitianInnerProduct, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hermitian_inner_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::HermitianInnerProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hermitian_inner_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::VectorState, crate::destination::markers::HermitianInnerProduct, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hermitian_inner_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::HermitianInnerProduct, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hermitian_inner_product(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (crate::tensor::Tensor, crate::destination::markers::HermitianInnerProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hermitian_inner_product(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::TensorState, crate::destination::markers::HermitianInnerProduct, (&'binding0 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hermitian_inner_product(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (crate::tensor::Vector, crate::destination::markers::HermitianInnerProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hermitian_inner_product(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::VectorState, crate::destination::markers::HermitianInnerProduct, (&'binding0 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hermitian_inner_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Matrix, crate::destination::markers::HermitianTranspose, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hermitian_transpose()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::HermitianTranspose, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hermitian_transpose()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::HermitianTranspose, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hermitian_transpose()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::HermitianTranspose, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hermitian_transpose()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::HermitianTranspose, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hermitian_transpose()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::HermitianTranspose, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hermitian_transpose()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::HermitianTranspose, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hermitian_transpose()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::HermitianTranspose, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hermitian_transpose()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Matrix, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Tensor, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Tensor, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::TensorState, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Vector, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Vector, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::VectorState, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Tensor, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    [] (crate::tensor::TensorState, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Vector, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    [] (crate::tensor::VectorState, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LogicalConjunction, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LogicalConjunction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LogicalConjunction, (&'binding2 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LogicalConjunction, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, 'binding3] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::LogicalConjunction, (&'binding3 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::LogicalConjunction, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::LogicalConjunction, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::LogicalConjunction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::TensorState, crate::destination::markers::LogicalConjunction, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::LogicalConjunction, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::LogicalConjunction, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::LogicalConjunction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::VectorState, crate::destination::markers::LogicalConjunction, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::LogicalConjunction, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::LogicalConjunction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::LogicalConjunction, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::LogicalConjunction, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::LogicalConjunction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::LogicalConjunction, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::LogicalConjunction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::LogicalConjunction, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (crate::tensor::Matrix, crate::destination::markers::LogicalConjunction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::MatrixState, crate::destination::markers::LogicalConjunction, (&'binding0 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (crate::tensor::Tensor, crate::destination::markers::LogicalConjunction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::TensorState, crate::destination::markers::LogicalConjunction, (&'binding0 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (crate::tensor::Vector, crate::destination::markers::LogicalConjunction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::VectorState, crate::destination::markers::LogicalConjunction, (&'binding0 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_conjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LogicalDisjunction, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LogicalDisjunction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LogicalDisjunction, (&'binding2 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LogicalDisjunction, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, 'binding3] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::LogicalDisjunction, (&'binding3 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::LogicalDisjunction, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::LogicalDisjunction, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::LogicalDisjunction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::TensorState, crate::destination::markers::LogicalDisjunction, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::LogicalDisjunction, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::LogicalDisjunction, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::LogicalDisjunction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::VectorState, crate::destination::markers::LogicalDisjunction, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::LogicalDisjunction, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::LogicalDisjunction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::LogicalDisjunction, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::LogicalDisjunction, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::LogicalDisjunction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::LogicalDisjunction, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::LogicalDisjunction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::LogicalDisjunction, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (crate::tensor::Matrix, crate::destination::markers::LogicalDisjunction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::MatrixState, crate::destination::markers::LogicalDisjunction, (&'binding0 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (crate::tensor::Tensor, crate::destination::markers::LogicalDisjunction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::TensorState, crate::destination::markers::LogicalDisjunction, (&'binding0 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (crate::tensor::Vector, crate::destination::markers::LogicalDisjunction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::VectorState, crate::destination::markers::LogicalDisjunction, (&'binding0 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_disjunction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Tensor, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Tensor, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::TensorState, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Vector, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Vector, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::VectorState, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Tensor, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::TensorState, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Vector, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::VectorState, crate::destination::markers::LogicalNegation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.logical_negation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::Matrix, crate::destination::markers::MatrixMultiplication, (&'binding2 crate::tensor::Matrix,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.matrix_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Matrix, crate::destination::markers::MatrixMultiplication, (&'binding1 crate::tensor::Matrix,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.matrix_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::MatrixMultiplication, (&'binding2 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.matrix_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::MatrixMultiplication, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.matrix_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::MatrixMultiplication, (&'binding1 crate::tensor::Matrix,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.matrix_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::MatrixMultiplication, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.matrix_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::Matrix, crate::destination::markers::MatrixMultiplication, (&'binding0 crate::tensor::Matrix,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.matrix_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::MatrixState, crate::destination::markers::MatrixMultiplication, (&'binding0 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.matrix_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::MatrixVectorMultiplication, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, std::slice::from_ref(self.source.column_axis()))?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.matrix_vector_multiplication(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::MatrixVectorMultiplication, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, std::slice::from_ref(self.source.column_axis()))?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.matrix_vector_multiplication(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::MatrixVectorMultiplication, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.matrix_vector_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::MatrixVectorMultiplication, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.matrix_vector_multiplication(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (crate::tensor::Matrix, crate::destination::markers::MatrixVectorMultiplication, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, std::slice::from_ref(self.source.column_axis())) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.matrix_vector_multiplication(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::MatrixState, crate::destination::markers::MatrixVectorMultiplication, (&'binding0 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.matrix_vector_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Matrix, crate::destination::markers::MaximumAbsoluteMagnitude, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.maximum_absolute_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::MaximumAbsoluteMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.maximum_absolute_magnitude()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::MaximumAbsoluteMagnitude, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.maximum_absolute_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::MaximumAbsoluteMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.maximum_absolute_magnitude()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Tensor, crate::destination::markers::MaximumAbsoluteMagnitude, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.maximum_absolute_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Tensor, crate::destination::markers::MaximumAbsoluteMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.maximum_absolute_magnitude()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::MaximumAbsoluteMagnitude, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.maximum_absolute_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::TensorState, crate::destination::markers::MaximumAbsoluteMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.maximum_absolute_magnitude()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Vector, crate::destination::markers::MaximumAbsoluteMagnitude, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.maximum_absolute_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Vector, crate::destination::markers::MaximumAbsoluteMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.maximum_absolute_magnitude()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::MaximumAbsoluteMagnitude, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.maximum_absolute_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::VectorState, crate::destination::markers::MaximumAbsoluteMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.maximum_absolute_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::MaximumAbsoluteMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.maximum_absolute_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::MaximumAbsoluteMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.maximum_absolute_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Tensor, crate::destination::markers::MaximumAbsoluteMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.maximum_absolute_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::tensor::TensorState, crate::destination::markers::MaximumAbsoluteMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.maximum_absolute_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Vector, crate::destination::markers::MaximumAbsoluteMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.maximum_absolute_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::tensor::VectorState, crate::destination::markers::MaximumAbsoluteMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.maximum_absolute_magnitude()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Matrix, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Tensor, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Tensor, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::TensorState, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Vector, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Vector, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::VectorState, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Tensor, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    [] (crate::tensor::TensorState, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Vector, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    [] (crate::tensor::VectorState, crate::destination::markers::NearestInteger, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.nearest_integer()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Matrix, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Tensor, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Tensor, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::TensorState, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Vector, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Vector, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::VectorState, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Tensor, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::TensorState, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Vector, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::VectorState, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::tensor::Matrix, crate::destination::markers::ScalarAddition, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::tensor::Matrix, crate::destination::markers::ScalarAddition, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::ScalarAddition, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::ScalarAddition, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, 'binding3] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::ScalarAddition, (&'binding3 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::ScalarAddition, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::tensor::Tensor, crate::destination::markers::ScalarAddition, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::tensor::Tensor, crate::destination::markers::ScalarAddition, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::TensorState, crate::destination::markers::ScalarAddition, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::ScalarAddition, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::tensor::Vector, crate::destination::markers::ScalarAddition, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::tensor::Vector, crate::destination::markers::ScalarAddition, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::VectorState, crate::destination::markers::ScalarAddition, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::ScalarAddition, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::ScalarAddition, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::ScalarAddition, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::ScalarAddition, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::ScalarAddition, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::ScalarAddition, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::ScalarAddition, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::ScalarAddition, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    [Argument0: crate::scalar::ScalarOperand] (crate::tensor::Matrix, crate::destination::markers::ScalarAddition, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::MatrixState, crate::destination::markers::ScalarAddition, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    [Argument0: crate::scalar::ScalarOperand] (crate::tensor::Tensor, crate::destination::markers::ScalarAddition, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::TensorState, crate::destination::markers::ScalarAddition, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    [Argument0: crate::scalar::ScalarOperand] (crate::tensor::Vector, crate::destination::markers::ScalarAddition, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::VectorState, crate::destination::markers::ScalarAddition, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::Tensor, crate::destination::markers::ScalarAddition, (&'binding1 crate::scalar::Scalar,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::Tensor>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::TensorState, crate::destination::markers::ScalarAddition, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::TensorState>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (crate::tensor::Tensor, crate::destination::markers::ScalarAddition, (&'binding0 crate::scalar::Scalar,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (crate::tensor::TensorState, crate::destination::markers::ScalarAddition, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::tensor::Matrix, crate::destination::markers::ScalarDivision, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::tensor::Matrix, crate::destination::markers::ScalarDivision, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::ScalarDivision, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::ScalarDivision, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, 'binding3] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::ScalarDivision, (&'binding3 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::ScalarDivision, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::tensor::Tensor, crate::destination::markers::ScalarDivision, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::tensor::Tensor, crate::destination::markers::ScalarDivision, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::TensorState, crate::destination::markers::ScalarDivision, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::ScalarDivision, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::tensor::Vector, crate::destination::markers::ScalarDivision, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::tensor::Vector, crate::destination::markers::ScalarDivision, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::VectorState, crate::destination::markers::ScalarDivision, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::ScalarDivision, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::ScalarDivision, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::ScalarDivision, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::ScalarDivision, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::ScalarDivision, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::ScalarDivision, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::ScalarDivision, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::ScalarDivision, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    [Argument0: crate::scalar::ScalarOperand] (crate::tensor::Matrix, crate::destination::markers::ScalarDivision, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::MatrixState, crate::destination::markers::ScalarDivision, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    [Argument0: crate::scalar::ScalarOperand] (crate::tensor::Tensor, crate::destination::markers::ScalarDivision, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::TensorState, crate::destination::markers::ScalarDivision, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    [Argument0: crate::scalar::ScalarOperand] (crate::tensor::Vector, crate::destination::markers::ScalarDivision, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::VectorState, crate::destination::markers::ScalarDivision, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::Tensor, crate::destination::markers::ScalarDivision, (&'binding1 crate::scalar::Scalar,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::Tensor>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::TensorState, crate::destination::markers::ScalarDivision, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::TensorState>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (crate::tensor::Tensor, crate::destination::markers::ScalarDivision, (&'binding0 crate::scalar::Scalar,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (crate::tensor::TensorState, crate::destination::markers::ScalarDivision, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::tensor::Matrix, crate::destination::markers::ScalarMultiplication, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::tensor::Matrix, crate::destination::markers::ScalarMultiplication, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::ScalarMultiplication, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::ScalarMultiplication, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, 'binding3] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::ScalarMultiplication, (&'binding3 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::ScalarMultiplication, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::tensor::Tensor, crate::destination::markers::ScalarMultiplication, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::tensor::Tensor, crate::destination::markers::ScalarMultiplication, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::TensorState, crate::destination::markers::ScalarMultiplication, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::ScalarMultiplication, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::tensor::Vector, crate::destination::markers::ScalarMultiplication, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::tensor::Vector, crate::destination::markers::ScalarMultiplication, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::VectorState, crate::destination::markers::ScalarMultiplication, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::ScalarMultiplication, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::ScalarMultiplication, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::ScalarMultiplication, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::ScalarMultiplication, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::ScalarMultiplication, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::ScalarMultiplication, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::ScalarMultiplication, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::ScalarMultiplication, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    [Argument0: crate::scalar::ScalarOperand] (crate::tensor::Matrix, crate::destination::markers::ScalarMultiplication, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::MatrixState, crate::destination::markers::ScalarMultiplication, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    [Argument0: crate::scalar::ScalarOperand] (crate::tensor::Tensor, crate::destination::markers::ScalarMultiplication, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::TensorState, crate::destination::markers::ScalarMultiplication, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    [Argument0: crate::scalar::ScalarOperand] (crate::tensor::Vector, crate::destination::markers::ScalarMultiplication, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::VectorState, crate::destination::markers::ScalarMultiplication, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::Tensor, crate::destination::markers::ScalarMultiplication, (&'binding1 crate::scalar::Scalar,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::Tensor>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::TensorState, crate::destination::markers::ScalarMultiplication, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::TensorState>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (crate::tensor::Tensor, crate::destination::markers::ScalarMultiplication, (&'binding0 crate::scalar::Scalar,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (crate::tensor::TensorState, crate::destination::markers::ScalarMultiplication, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Matrix, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Tensor, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Tensor, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::TensorState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Vector, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Vector, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::VectorState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Tensor, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    [] (crate::tensor::TensorState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Vector, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    [] (crate::tensor::VectorState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::Matrix, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::Matrix>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::MatrixState>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::Tensor, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::Tensor>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::TensorState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::TensorState>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::Vector, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::Vector>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::VectorState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::VectorState>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain] (crate::tensor::Matrix, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain] (crate::tensor::MatrixState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain] (crate::tensor::Tensor, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain] (crate::tensor::TensorState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain] (crate::tensor::Vector, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain] (crate::tensor::VectorState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Tensor, crate::destination::markers::SquaredEuclideanNorm, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_euclidean_norm()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Tensor, crate::destination::markers::SquaredEuclideanNorm, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_euclidean_norm()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::SquaredEuclideanNorm, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_euclidean_norm()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::TensorState, crate::destination::markers::SquaredEuclideanNorm, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_euclidean_norm()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Vector, crate::destination::markers::SquaredEuclideanNorm, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_euclidean_norm()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Vector, crate::destination::markers::SquaredEuclideanNorm, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_euclidean_norm()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::SquaredEuclideanNorm, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_euclidean_norm()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::VectorState, crate::destination::markers::SquaredEuclideanNorm, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_euclidean_norm()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Tensor, crate::destination::markers::SquaredEuclideanNorm, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_euclidean_norm()
    }
}
crate::destination::completion! {
    [] (crate::tensor::TensorState, crate::destination::markers::SquaredEuclideanNorm, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_euclidean_norm()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Vector, crate::destination::markers::SquaredEuclideanNorm, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_euclidean_norm()
    }
}
crate::destination::completion! {
    [] (crate::tensor::VectorState, crate::destination::markers::SquaredEuclideanNorm, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_euclidean_norm()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Matrix, crate::destination::markers::SquaredFrobeniusNorm, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_frobenius_norm()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::SquaredFrobeniusNorm, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_frobenius_norm()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::SquaredFrobeniusNorm, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_frobenius_norm()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::SquaredFrobeniusNorm, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_frobenius_norm()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::SquaredFrobeniusNorm, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_frobenius_norm()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::SquaredFrobeniusNorm, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_frobenius_norm()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Matrix, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Tensor, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Tensor, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Tensor, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::TensorState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::TensorState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Vector, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Vector, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Vector, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::VectorState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::VectorState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Tensor, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Tensor, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::tensor::TensorState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::tensor::TensorState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Vector, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Vector, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::tensor::VectorState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::tensor::VectorState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Tensor, crate::destination::markers::StorageConversion, (crate::tensor::Storage,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (storage,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.storage_conversion(storage)
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::Summation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.summation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::Summation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.summation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Tensor, crate::destination::markers::Summation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.summation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Tensor, crate::destination::markers::Summation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.summation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::Summation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.summation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::TensorState, crate::destination::markers::Summation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.summation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Vector, crate::destination::markers::Summation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.summation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::VectorState, crate::destination::markers::Summation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.summation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Tensor, crate::destination::markers::Summation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.summation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::TensorState, crate::destination::markers::Summation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.summation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::TensorAddition, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::TensorAddition, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::TensorAddition, (&'binding2 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::TensorAddition, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, 'binding3] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::TensorAddition, (&'binding3 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::TensorAddition, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::TensorAddition, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::TensorAddition, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::TensorState, crate::destination::markers::TensorAddition, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::TensorAddition, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::TensorAddition, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::TensorAddition, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::VectorState, crate::destination::markers::TensorAddition, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::TensorAddition, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::TensorAddition, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::TensorAddition, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::TensorAddition, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::TensorAddition, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::TensorAddition, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding1 mut crate::tensor::TensorViewMut<'binding0>, crate::destination::markers::TensorAddition, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.operand_axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::TensorAddition, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::TensorAddition, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (crate::tensor::Matrix, crate::destination::markers::TensorAddition, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::MatrixState, crate::destination::markers::TensorAddition, (&'binding0 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (crate::tensor::Tensor, crate::destination::markers::TensorAddition, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::TensorState, crate::destination::markers::TensorAddition, (&'binding0 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (crate::tensor::Vector, crate::destination::markers::TensorAddition, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::VectorState, crate::destination::markers::TensorAddition, (&'binding0 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::TensorAddition, (Operand0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::Matrix>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::TensorAddition, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::MatrixState>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::TensorAddition, (Operand0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::Tensor>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::TensorState, crate::destination::markers::TensorAddition, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::TensorState>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::TensorAddition, (Operand0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::Vector>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::VectorState, crate::destination::markers::TensorAddition, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::VectorState>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(right)
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (crate::tensor::Matrix, crate::destination::markers::TensorAddition, (Operand0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(&right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (crate::tensor::MatrixState, crate::destination::markers::TensorAddition, (&'binding0 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(right)
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (crate::tensor::Tensor, crate::destination::markers::TensorAddition, (Operand0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(&right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (crate::tensor::TensorState, crate::destination::markers::TensorAddition, (&'binding0 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(right)
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (crate::tensor::Vector, crate::destination::markers::TensorAddition, (Operand0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(&right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (crate::tensor::VectorState, crate::destination::markers::TensorAddition, (&'binding0 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::Tensor, crate::destination::markers::TensorProduct, (&'binding2 crate::tensor::Tensor,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Tensor, crate::destination::markers::TensorProduct, (&'binding1 crate::tensor::Tensor,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::TensorState, crate::destination::markers::TensorProduct, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::TensorProduct, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::TensorProduct, (&'binding1 crate::tensor::Tensor,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::TensorProduct, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_product(right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::Tensor, crate::destination::markers::TensorProduct, (&'binding0 crate::tensor::Tensor,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_product(right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::TensorState, crate::destination::markers::TensorProduct, (&'binding0 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::TensorSubtraction, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::TensorSubtraction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::TensorSubtraction, (&'binding2 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::TensorSubtraction, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2, 'binding3] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::TensorSubtraction, (&'binding3 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::TensorSubtraction, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::TensorSubtraction, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::TensorSubtraction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::TensorState, crate::destination::markers::TensorSubtraction, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::TensorSubtraction, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::TensorSubtraction, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::TensorSubtraction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::tensor::VectorState, crate::destination::markers::TensorSubtraction, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::TensorSubtraction, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::TensorSubtraction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::TensorSubtraction, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::TensorSubtraction, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::TensorSubtraction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::TensorSubtraction, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::TensorSubtraction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::TensorSubtraction, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (crate::tensor::Matrix, crate::destination::markers::TensorSubtraction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::MatrixState, crate::destination::markers::TensorSubtraction, (&'binding0 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (crate::tensor::Tensor, crate::destination::markers::TensorSubtraction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::TensorState, crate::destination::markers::TensorSubtraction, (&'binding0 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (crate::tensor::Vector, crate::destination::markers::TensorSubtraction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::tensor::VectorState, crate::destination::markers::TensorSubtraction, (&'binding0 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::TensorSubtraction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::Matrix>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::TensorSubtraction, (&'binding1 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::MatrixState>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::TensorSubtraction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::Tensor>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::TensorState, crate::destination::markers::TensorSubtraction, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::TensorState>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::TensorSubtraction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::Vector>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes())?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, E: crate::domain::NumericDomain] (&'binding0 crate::tensor::VectorState, crate::destination::markers::TensorSubtraction, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::tensor::VectorState>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(right)
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Matrix>] (crate::tensor::Matrix, crate::destination::markers::TensorSubtraction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Matrix>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(&right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (crate::tensor::MatrixState, crate::destination::markers::TensorSubtraction, (&'binding0 crate::tensor::MatrixState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(right)
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (crate::tensor::Tensor, crate::destination::markers::TensorSubtraction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(&right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (crate::tensor::TensorState, crate::destination::markers::TensorSubtraction, (&'binding0 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(right)
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (crate::tensor::Vector, crate::destination::markers::TensorSubtraction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(right, self.source.axes()) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(&right)
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (crate::tensor::VectorState, crate::destination::markers::TensorSubtraction, (&'binding0 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; [where  E: crate::domain::NumericDomain,]; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.tensor_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Matrix, crate::destination::markers::Trace, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::Scalar;
    crate::Result<crate::scalar::ScalarUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.trace()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::Trace, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::Scalar>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.trace()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::Trace, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::scalar::ScalarState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.trace()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::Trace, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::scalar::ScalarState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.trace()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::Trace, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::Scalar, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.trace()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::Trace, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::scalar::ScalarState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.trace()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Matrix, crate::destination::markers::Transpose, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.transpose()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::Transpose, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.transpose()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::Transpose, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.transpose()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::Transpose, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.transpose()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::Transpose, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.transpose()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::Transpose, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.transpose()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::Transpose, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.transpose()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::Transpose, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.transpose()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Matrix, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Matrix, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => &'binding2 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding1 crate::tensor::ReadyTensorView<'binding0>, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Tensor, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Tensor, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::TensorState, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Vector, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::Vector, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::VectorState, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::tensor::VectorState, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding1 mut crate::tensor::ReadyTensorViewMut<'binding0>, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Matrix, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::MatrixState, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Tensor, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::TensorState, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::Vector, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
crate::destination::completion! {
    [] (crate::tensor::VectorState, crate::destination::markers::Truncation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.truncation()
    }
}
impl crate::destination::source::Source for crate::tensor::Tensor {}
impl crate::destination::source::Source for crate::tensor::TensorState {}
impl crate::destination::source::Source for crate::tensor::Matrix {}
impl crate::destination::source::Source for crate::tensor::MatrixState {}
impl crate::destination::source::Source for crate::tensor::Vector {}
impl crate::destination::source::Source for crate::tensor::VectorState {}
impl crate::destination::source::Source for crate::tensor::TensorViewMut<'_> {}
impl crate::destination::source::Source for crate::tensor::ReadyTensorView<'_> {}
impl crate::destination::source::Source for crate::tensor::ReadyTensorViewMut<'_> {}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Assignment>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::Assignment>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Assignment>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Assignment>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Assignment>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::Assignment>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisEuclideanNormalization>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisEuclideanNormalization>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisEuclideanNormalization>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisEuclideanNormalization>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisEuclideanNormalization>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisEuclideanNormalization>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisEuclideanNorms>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisEuclideanNorms>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisEuclideanNorms>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisEuclideanNorms>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisPermutation>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisPermutation>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisPermutation>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisPermutation>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisPermutation>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisPermutation>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisReindexing>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisReindexing>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisReindexing>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisReindexing>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisReindexing>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisReindexing>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisReindexing>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisReindexing>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisReindexing>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisReindexing>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisReindexing>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisReindexing>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisRenaming>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisRenaming>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisRenaming>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisRenaming>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisRenaming>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisRenaming>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisRenaming>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisRenaming>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisRenaming>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisRenaming>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisRenaming>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisRenaming>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisScalarMultiplication>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisScalarMultiplication>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisScalarMultiplication>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisScalarMultiplication>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisScalarMultiplication>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisScalarMultiplication>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisScalarMultiplication>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisScalarMultiplication>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisScalarMultiplication>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisScalarMultiplication>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisScalarMultiplication>
    for &mut crate::tensor::TensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisScalarMultiplication>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisScalarMultiplication>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisScalarMultiplication>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisScalarMultiplication>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisSquaredEuclideanNorms>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisSquaredEuclideanNorms>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisSquaredEuclideanNorms>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisSquaredEuclideanNorms>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisSummation>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisSummation>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisSummation>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisSummation>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisSummation>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::AxisSummation>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::BatchedContraction>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::BatchedContraction>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::BatchedContraction>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::BatchedContraction>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::BatchedContraction>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::BatchedContraction>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::BilinearInnerProduct>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::BilinearInnerProduct>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::BilinearInnerProduct>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::BilinearInnerProduct>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::BilinearInnerProduct>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::BilinearInnerProduct>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::BilinearInnerProduct>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::BilinearInnerProduct>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Broadcasting>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Broadcasting>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Broadcasting>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Broadcasting>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Broadcasting>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Broadcasting>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::Ceiling>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ConstantAssignment>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::ConstantAssignment>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ConstantAssignment>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::ConstantAssignment>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::ConstantAssignment>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ConstantAssignment>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::ConstantAssignment>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ConstantAssignment>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::ConstantAssignment>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ConstantAssignment>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::ConstantAssignment>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::ConstantAssignment>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ConstantAssignment>
    for &mut crate::tensor::TensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::ConstantAssignment>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::ConstantAssignment>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ConstantAssignment>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::ConstantAssignment>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ConstantAssignment>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::ConstantAssignment>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ConstantAssignment>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::ConstantAssignment>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Contraction>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Contraction>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Contraction>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Contraction>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Contraction>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Contraction>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::CrossProduct>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::CrossProduct>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::CrossProduct>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::CrossProduct>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::CrossProduct>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::CrossProduct>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::DomainEmbedding>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::DomainEmbedding>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::DomainEmbedding>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::DomainEmbedding>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::DomainEmbedding>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::DomainEmbedding>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::DomainEmbedding>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::DomainEmbedding>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::DomainEmbedding>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::DomainEmbedding>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::DomainEmbedding>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::DomainEmbedding>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanDivision>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanNorm>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanNorm>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanNorm>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanNorm>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanNorm>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanNorm>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanNorm>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanNorm>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanNormalization>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanNormalization>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanNormalization>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanNormalization>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanNormalization>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanNormalization>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanNormalization>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanNormalization>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanNormalization>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanNormalization>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanNormalization>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanNormalization>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanNormalization>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanNormalization>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::EuclideanRemainder>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ExteriorProduct>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::ExteriorProduct>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ExteriorProduct>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::ExteriorProduct>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::FieldAssignment>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::FieldAssignment>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::Floor>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::FloorDivision>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::FrobeniusNorm>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::FrobeniusNorm>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::FrobeniusNorm>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::FrobeniusNorm>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::FrobeniusNormalization>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::FrobeniusNormalization>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::FrobeniusNormalization>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::FrobeniusNormalization>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::FrobeniusNormalization>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::FrobeniusNormalization>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::HermitianInnerProduct>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::HermitianInnerProduct>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::HermitianInnerProduct>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::HermitianInnerProduct>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::HermitianInnerProduct>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::HermitianInnerProduct>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::HermitianInnerProduct>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::HermitianInnerProduct>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::HermitianTranspose>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::HermitianTranspose>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::HermitianTranspose>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::HermitianTranspose>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::HermitianTranspose>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::HermitianTranspose>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalConjunction>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalDisjunction>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::LogicalNegation>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::MatrixMultiplication>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::MatrixMultiplication>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::MatrixMultiplication>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::MatrixMultiplication>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::MatrixMultiplication>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::MatrixMultiplication>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::MatrixVectorMultiplication>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::MatrixVectorMultiplication>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::MatrixVectorMultiplication>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::MatrixVectorMultiplication>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::MaximumAbsoluteMagnitude>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::MaximumAbsoluteMagnitude>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::MaximumAbsoluteMagnitude>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::MaximumAbsoluteMagnitude>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::MaximumAbsoluteMagnitude>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::MaximumAbsoluteMagnitude>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::MaximumAbsoluteMagnitude>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::MaximumAbsoluteMagnitude>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::MaximumAbsoluteMagnitude>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::MaximumAbsoluteMagnitude>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::MaximumAbsoluteMagnitude>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::MaximumAbsoluteMagnitude>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::NearestInteger>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredEuclideanNorm>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredEuclideanNorm>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredEuclideanNorm>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredEuclideanNorm>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredEuclideanNorm>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredEuclideanNorm>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredEuclideanNorm>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredEuclideanNorm>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredFrobeniusNorm>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredFrobeniusNorm>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredFrobeniusNorm>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredFrobeniusNorm>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::StorageConversion>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Summation>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::Summation>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Summation>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Summation>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Summation>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::Summation>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Summation>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Summation>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorAddition>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorAddition>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorAddition>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorAddition>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorAddition>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorAddition>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorAddition>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorAddition>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorAddition>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorAddition>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorAddition>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorAddition>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorAddition>
    for &mut crate::tensor::TensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorAddition>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorAddition>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorAddition>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorAddition>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorAddition>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorAddition>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorAddition>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorAddition>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorProduct>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorProduct>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorProduct>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorProduct>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorProduct>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorProduct>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorSubtraction>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorSubtraction>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorSubtraction>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorSubtraction>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorSubtraction>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorSubtraction>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorSubtraction>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorSubtraction>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorSubtraction>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorSubtraction>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorSubtraction>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorSubtraction>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorSubtraction>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorSubtraction>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorSubtraction>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorSubtraction>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorSubtraction>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorSubtraction>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorSubtraction>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::TensorSubtraction>
    for crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Trace>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::Trace>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Trace>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::Trace>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Transpose>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::Transpose>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Transpose>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::Transpose>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Transpose>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::Transpose>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for &crate::tensor::ReadyTensorView<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for &mut crate::tensor::ReadyTensorViewMut<'_>
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::Truncation>
    for crate::tensor::VectorState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::BinaryEntrywiseMapping<Parameter0>,
    > for &crate::tensor::Matrix
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::BinaryEntrywiseMapping<Parameter0>,
    > for &crate::tensor::MatrixState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::BinaryEntrywiseMapping<Parameter0>,
    > for &crate::tensor::Tensor
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::BinaryEntrywiseMapping<Parameter0>,
    > for &crate::tensor::TensorState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::BinaryEntrywiseMapping<Parameter0>,
    > for &crate::tensor::Vector
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::BinaryEntrywiseMapping<Parameter0>,
    > for &crate::tensor::VectorState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::BinaryEntrywiseMapping<Parameter0>,
    > for &mut crate::tensor::Matrix
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::BinaryEntrywiseMapping<Parameter0>,
    > for &mut crate::tensor::MatrixState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::BinaryEntrywiseMapping<Parameter0>,
    > for &mut crate::tensor::Tensor
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::BinaryEntrywiseMapping<Parameter0>,
    > for &mut crate::tensor::TensorState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::BinaryEntrywiseMapping<Parameter0>,
    > for &mut crate::tensor::Vector
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::BinaryEntrywiseMapping<Parameter0>,
    > for &mut crate::tensor::VectorState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::BinaryEntrywiseMapping<Parameter0>,
    > for crate::tensor::Matrix
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::BinaryEntrywiseMapping<Parameter0>,
    > for crate::tensor::MatrixState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::BinaryEntrywiseMapping<Parameter0>,
    > for crate::tensor::Tensor
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::BinaryEntrywiseMapping<Parameter0>,
    > for crate::tensor::TensorState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::BinaryEntrywiseMapping<Parameter0>,
    > for crate::tensor::Vector
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<
        crate::destination::markers::BinaryEntrywiseMapping<Parameter0>,
    > for crate::tensor::VectorState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<crate::destination::markers::Conversion<Parameter0>>
    for &crate::tensor::Tensor
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<crate::destination::markers::EntrywiseMapping<Parameter0>>
    for &crate::tensor::Matrix
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<crate::destination::markers::EntrywiseMapping<Parameter0>>
    for &crate::tensor::MatrixState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<crate::destination::markers::EntrywiseMapping<Parameter0>>
    for &crate::tensor::Tensor
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<crate::destination::markers::EntrywiseMapping<Parameter0>>
    for &crate::tensor::TensorState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<crate::destination::markers::EntrywiseMapping<Parameter0>>
    for &crate::tensor::Vector
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<crate::destination::markers::EntrywiseMapping<Parameter0>>
    for &crate::tensor::VectorState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<crate::destination::markers::EntrywiseMapping<Parameter0>>
    for &mut crate::tensor::Matrix
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<crate::destination::markers::EntrywiseMapping<Parameter0>>
    for &mut crate::tensor::MatrixState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<crate::destination::markers::EntrywiseMapping<Parameter0>>
    for &mut crate::tensor::Tensor
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<crate::destination::markers::EntrywiseMapping<Parameter0>>
    for &mut crate::tensor::TensorState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<crate::destination::markers::EntrywiseMapping<Parameter0>>
    for &mut crate::tensor::Vector
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<crate::destination::markers::EntrywiseMapping<Parameter0>>
    for &mut crate::tensor::VectorState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<crate::destination::markers::EntrywiseMapping<Parameter0>>
    for crate::tensor::Matrix
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<crate::destination::markers::EntrywiseMapping<Parameter0>>
    for crate::tensor::MatrixState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<crate::destination::markers::EntrywiseMapping<Parameter0>>
    for crate::tensor::Tensor
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<crate::destination::markers::EntrywiseMapping<Parameter0>>
    for crate::tensor::TensorState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<crate::destination::markers::EntrywiseMapping<Parameter0>>
    for crate::tensor::Vector
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<crate::destination::markers::EntrywiseMapping<Parameter0>>
    for crate::tensor::VectorState
{
}
impl<Parameter0: crate::scalar::Representation>
    crate::destination::source::Supports<crate::destination::markers::ExactConversion<Parameter0>>
    for &crate::tensor::Tensor
{
}
