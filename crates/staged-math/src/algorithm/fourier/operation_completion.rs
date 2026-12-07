//! Typed destination completion for this layer; numerical work stays in its existing implementation.
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::VectorState, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::VectorState, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::VectorState, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::Matrix, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::Matrix, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::MatrixState, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::MatrixState, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::Tensor, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::Tensor, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::TensorState, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::TensorState, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::Vector, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::Vector, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::VectorState, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::VectorState, crate::destination::markers::DiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Matrix;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Matrix, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Matrix>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::MatrixState;
    crate::Result<()>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::MatrixState, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::MatrixState>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Tensor, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::TensorState, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::Vector, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::VectorState, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::VectorState, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::VectorState, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 crate::tensor::VectorState, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::Matrix, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::MatrixUpdate>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::MatrixState, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::Tensor, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::TensorState, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::Vector, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: Into<crate::domain::AxisSelector>] (&'binding0 mut crate::tensor::VectorState, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::Matrix, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::Matrix, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::Matrix, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Matrix, Box<crate::OperationFailure<crate::tensor::Matrix>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::MatrixState, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::MatrixState, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::MatrixState, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::MatrixState, Box<crate::OperationFailure<crate::tensor::MatrixState>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::Tensor, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::Tensor, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::Tensor, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::tensor::Tensor>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::TensorState, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::TensorState, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::TensorState, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::tensor::TensorState>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::Vector, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::Vector, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::Vector, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::tensor::Vector>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::VectorState, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Complex>;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::VectorState, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
crate::destination::completion! {
    [Argument0: Into<crate::domain::AxisSelector>] (crate::tensor::VectorState, crate::destination::markers::InverseDiscreteFourierTransform, (Argument0,crate::domain::Axis,crate::algorithm::fourier::FourierNormalization,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::tensor::VectorState>>>; []; |self, destination| {
        let (axis,result_axis,normalization,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.inverse_discrete_fourier_transform(axis,result_axis,normalization)
    }
}
impl crate::destination::source::Supports<crate::destination::markers::DiscreteFourierTransform>
    for &crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::DiscreteFourierTransform>
    for &crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::DiscreteFourierTransform>
    for &crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::DiscreteFourierTransform>
    for &crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::DiscreteFourierTransform>
    for &crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::DiscreteFourierTransform>
    for &crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::DiscreteFourierTransform>
    for &mut crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::DiscreteFourierTransform>
    for &mut crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::DiscreteFourierTransform>
    for &mut crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::DiscreteFourierTransform>
    for &mut crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::DiscreteFourierTransform>
    for &mut crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::DiscreteFourierTransform>
    for &mut crate::tensor::VectorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::DiscreteFourierTransform>
    for crate::tensor::Matrix
{
}
impl crate::destination::source::Supports<crate::destination::markers::DiscreteFourierTransform>
    for crate::tensor::MatrixState
{
}
impl crate::destination::source::Supports<crate::destination::markers::DiscreteFourierTransform>
    for crate::tensor::Tensor
{
}
impl crate::destination::source::Supports<crate::destination::markers::DiscreteFourierTransform>
    for crate::tensor::TensorState
{
}
impl crate::destination::source::Supports<crate::destination::markers::DiscreteFourierTransform>
    for crate::tensor::Vector
{
}
impl crate::destination::source::Supports<crate::destination::markers::DiscreteFourierTransform>
    for crate::tensor::VectorState
{
}
impl
    crate::destination::source::Supports<
        crate::destination::markers::InverseDiscreteFourierTransform,
    > for &crate::tensor::Matrix
{
}
impl
    crate::destination::source::Supports<
        crate::destination::markers::InverseDiscreteFourierTransform,
    > for &crate::tensor::MatrixState
{
}
impl
    crate::destination::source::Supports<
        crate::destination::markers::InverseDiscreteFourierTransform,
    > for &crate::tensor::Tensor
{
}
impl
    crate::destination::source::Supports<
        crate::destination::markers::InverseDiscreteFourierTransform,
    > for &crate::tensor::TensorState
{
}
impl
    crate::destination::source::Supports<
        crate::destination::markers::InverseDiscreteFourierTransform,
    > for &crate::tensor::Vector
{
}
impl
    crate::destination::source::Supports<
        crate::destination::markers::InverseDiscreteFourierTransform,
    > for &crate::tensor::VectorState
{
}
impl
    crate::destination::source::Supports<
        crate::destination::markers::InverseDiscreteFourierTransform,
    > for &mut crate::tensor::Matrix
{
}
impl
    crate::destination::source::Supports<
        crate::destination::markers::InverseDiscreteFourierTransform,
    > for &mut crate::tensor::MatrixState
{
}
impl
    crate::destination::source::Supports<
        crate::destination::markers::InverseDiscreteFourierTransform,
    > for &mut crate::tensor::Tensor
{
}
impl
    crate::destination::source::Supports<
        crate::destination::markers::InverseDiscreteFourierTransform,
    > for &mut crate::tensor::TensorState
{
}
impl
    crate::destination::source::Supports<
        crate::destination::markers::InverseDiscreteFourierTransform,
    > for &mut crate::tensor::Vector
{
}
impl
    crate::destination::source::Supports<
        crate::destination::markers::InverseDiscreteFourierTransform,
    > for &mut crate::tensor::VectorState
{
}
impl
    crate::destination::source::Supports<
        crate::destination::markers::InverseDiscreteFourierTransform,
    > for crate::tensor::Matrix
{
}
impl
    crate::destination::source::Supports<
        crate::destination::markers::InverseDiscreteFourierTransform,
    > for crate::tensor::MatrixState
{
}
impl
    crate::destination::source::Supports<
        crate::destination::markers::InverseDiscreteFourierTransform,
    > for crate::tensor::Tensor
{
}
impl
    crate::destination::source::Supports<
        crate::destination::markers::InverseDiscreteFourierTransform,
    > for crate::tensor::TensorState
{
}
impl
    crate::destination::source::Supports<
        crate::destination::markers::InverseDiscreteFourierTransform,
    > for crate::tensor::Vector
{
}
impl
    crate::destination::source::Supports<
        crate::destination::markers::InverseDiscreteFourierTransform,
    > for crate::tensor::VectorState
{
}
