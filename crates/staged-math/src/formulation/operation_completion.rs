//! Typed destination completion for this layer; numerical work stays in its existing implementation.
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::formulation::Field, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::Field;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::formulation::Field, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::formulation::Field>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::formulation::Field, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::Field>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::formulation::FieldState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::FieldState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::formulation::FieldState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::formulation::FieldState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::formulation::FieldState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::FieldState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::formulation::Field, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::formulation::FieldState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    [] (crate::formulation::Field, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::formulation::Field, Box<crate::OperationFailure<crate::formulation::Field>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    [] (crate::formulation::Field, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::formulation::Field, Box<crate::OperationFailure<crate::formulation::Field>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    [] (crate::formulation::FieldState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::formulation::FieldState, Box<crate::OperationFailure<crate::formulation::FieldState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    [] (crate::formulation::FieldState, crate::destination::markers::AbsoluteValue, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::formulation::FieldState, Box<crate::OperationFailure<crate::formulation::FieldState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.absolute_value()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::formulation::Field, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::Field;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::formulation::Field, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::Field>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::formulation::FieldState, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::FieldState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::formulation::FieldState, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::FieldState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::formulation::Field, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::formulation::FieldState, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    [] (crate::formulation::Field, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::formulation::Field, Box<crate::OperationFailure<crate::formulation::Field>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    [] (crate::formulation::FieldState, crate::destination::markers::Conjugation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::formulation::FieldState, Box<crate::OperationFailure<crate::formulation::FieldState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.conjugation()
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (&'binding0 crate::formulation::Field, crate::destination::markers::DomainEmbedding, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::formulation::Field>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.domain_embedding()
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (&'binding0 crate::formulation::FieldState, crate::destination::markers::DomainEmbedding, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::formulation::FieldState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.domain_embedding()
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain] (crate::formulation::Field, crate::destination::markers::DomainEmbedding, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::formulation::Field, Box<crate::OperationFailure<crate::formulation::Field>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.domain_embedding()
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain] (crate::formulation::FieldState, crate::destination::markers::DomainEmbedding, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::formulation::FieldState, Box<crate::OperationFailure<crate::formulation::FieldState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.domain_embedding()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::formulation::FieldOperand] (&'binding0 crate::formulation::Field, crate::destination::markers::EntrywiseDivision, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::Field;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::formulation::field::field_operand(right, self.source)?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::formulation::FieldOperand] (&'binding0 crate::formulation::Field, crate::destination::markers::EntrywiseDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::Field>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::formulation::field::field_operand(right, self.source)?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::formulation::FieldState, crate::destination::markers::EntrywiseDivision, (&'binding2 crate::formulation::FieldState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::FieldState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::formulation::FieldState, crate::destination::markers::EntrywiseDivision, (&'binding1 crate::formulation::FieldState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::FieldState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::formulation::FieldOperand] (&'binding0 mut crate::formulation::Field, crate::destination::markers::EntrywiseDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::formulation::field::field_operand(right, self.source)?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::formulation::FieldState, crate::destination::markers::EntrywiseDivision, (&'binding1 crate::formulation::FieldState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::formulation::FieldOperand] (crate::formulation::Field, crate::destination::markers::EntrywiseDivision, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::formulation::Field, Box<crate::OperationFailure<crate::formulation::Field>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::formulation::field::field_operand(right, &self.source) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::formulation::FieldState, crate::destination::markers::EntrywiseDivision, (&'binding0 crate::formulation::FieldState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::formulation::FieldState, Box<crate::OperationFailure<crate::formulation::FieldState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.entrywise_division(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::formulation::FieldOperand] (&'binding0 crate::formulation::Field, crate::destination::markers::FieldAddition, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::Field;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::formulation::field::field_operand(right, self.source)?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.field_addition(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::formulation::FieldOperand] (&'binding0 crate::formulation::Field, crate::destination::markers::FieldAddition, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::Field>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::formulation::field::field_operand(right, self.source)?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.field_addition(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::formulation::FieldState, crate::destination::markers::FieldAddition, (&'binding2 crate::formulation::FieldState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::FieldState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.field_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::formulation::FieldState, crate::destination::markers::FieldAddition, (&'binding1 crate::formulation::FieldState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::FieldState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.field_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::formulation::FieldOperand] (&'binding0 mut crate::formulation::Field, crate::destination::markers::FieldAddition, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::formulation::field::field_operand(right, self.source)?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.field_addition(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::formulation::FieldState, crate::destination::markers::FieldAddition, (&'binding1 crate::formulation::FieldState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.field_addition(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::formulation::FieldOperand] (crate::formulation::Field, crate::destination::markers::FieldAddition, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::formulation::Field, Box<crate::OperationFailure<crate::formulation::Field>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::formulation::field::field_operand(right, &self.source) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.field_addition(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::formulation::FieldState, crate::destination::markers::FieldAddition, (&'binding0 crate::formulation::FieldState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::formulation::FieldState, Box<crate::OperationFailure<crate::formulation::FieldState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.field_addition(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::Tensor, crate::destination::markers::FieldAssignment, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::Field;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.field_assignment()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::tensor::TensorState, crate::destination::markers::FieldAssignment, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::FieldState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.field_assignment()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::formulation::FieldOperand] (&'binding0 crate::formulation::Field, crate::destination::markers::FieldSubtraction, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::Field;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::formulation::field::field_operand(right, self.source)?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.field_subtraction(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::formulation::FieldOperand] (&'binding0 crate::formulation::Field, crate::destination::markers::FieldSubtraction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::Field>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::formulation::field::field_operand(right, self.source)?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.field_subtraction(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::formulation::FieldState, crate::destination::markers::FieldSubtraction, (&'binding2 crate::formulation::FieldState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::FieldState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.field_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::formulation::FieldState, crate::destination::markers::FieldSubtraction, (&'binding1 crate::formulation::FieldState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::FieldState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.field_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::formulation::FieldOperand] (&'binding0 mut crate::formulation::Field, crate::destination::markers::FieldSubtraction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::formulation::field::field_operand(right, self.source)?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.field_subtraction(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::formulation::FieldState, crate::destination::markers::FieldSubtraction, (&'binding1 crate::formulation::FieldState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.field_subtraction(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::formulation::FieldOperand] (crate::formulation::Field, crate::destination::markers::FieldSubtraction, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::formulation::Field, Box<crate::OperationFailure<crate::formulation::Field>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::formulation::field::field_operand(right, &self.source) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.field_subtraction(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::formulation::FieldState, crate::destination::markers::FieldSubtraction, (&'binding0 crate::formulation::FieldState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::formulation::FieldState, Box<crate::OperationFailure<crate::formulation::FieldState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.field_subtraction(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::formulation::FieldOperand] (&'binding0 crate::formulation::Field, crate::destination::markers::HadamardProduct, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::Field;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::formulation::field::field_operand(right, self.source)?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::formulation::FieldOperand] (&'binding0 crate::formulation::Field, crate::destination::markers::HadamardProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::Field>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::formulation::field::field_operand(right, self.source)?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::formulation::FieldState, crate::destination::markers::HadamardProduct, (&'binding2 crate::formulation::FieldState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::FieldState;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::formulation::FieldState, crate::destination::markers::HadamardProduct, (&'binding1 crate::formulation::FieldState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::FieldState>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::formulation::FieldOperand] (&'binding0 mut crate::formulation::Field, crate::destination::markers::HadamardProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = crate::formulation::field::field_operand(right, self.source)?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(&right)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::formulation::FieldState, crate::destination::markers::HadamardProduct, (&'binding1 crate::formulation::FieldState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    [Operand0: crate::formulation::FieldOperand] (crate::formulation::Field, crate::destination::markers::HadamardProduct, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::formulation::Field, Box<crate::OperationFailure<crate::formulation::Field>>>; []; |self, destination| {
        let (right,) = self.arguments;
        let right = match crate::formulation::field::field_operand(right, &self.source) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(&right)
    }
}
crate::destination::completion! {
    ['binding0] (crate::formulation::FieldState, crate::destination::markers::HadamardProduct, (&'binding0 crate::formulation::FieldState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::formulation::FieldState, Box<crate::OperationFailure<crate::formulation::FieldState>>>; []; |self, destination| {
        let (right,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.hadamard_product(right)
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::formulation::Field, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::Field>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::formulation::FieldState, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::FieldState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::formulation::Field, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::Field;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::formulation::Field, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::Field>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::formulation::FieldState, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::FieldState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::formulation::FieldState, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::FieldState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::formulation::Field, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::formulation::FieldState, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    [] (crate::formulation::Field, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::formulation::Field, Box<crate::OperationFailure<crate::formulation::Field>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    [] (crate::formulation::FieldState, crate::destination::markers::Negation, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::formulation::FieldState, Box<crate::OperationFailure<crate::formulation::FieldState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.negation()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::formulation::Field, crate::destination::markers::ScalarAddition, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::Field;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (scalar,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(scalar)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::formulation::Field, crate::destination::markers::ScalarAddition, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::Field>; []; |self, destination| {
        let (scalar,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(scalar)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::formulation::FieldState, crate::destination::markers::ScalarAddition, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::FieldState;
    crate::Result<()>; []; |self, destination| {
        let (scalar,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(scalar)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::formulation::FieldState, crate::destination::markers::ScalarAddition, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::FieldState>; []; |self, destination| {
        let (scalar,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(scalar)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 mut crate::formulation::Field, crate::destination::markers::ScalarAddition, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (scalar,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(scalar)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::formulation::FieldState, crate::destination::markers::ScalarAddition, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (scalar,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(scalar)
    }
}
crate::destination::completion! {
    [Argument0: crate::scalar::ScalarOperand] (crate::formulation::Field, crate::destination::markers::ScalarAddition, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::formulation::Field, Box<crate::OperationFailure<crate::formulation::Field>>>; []; |self, destination| {
        let (scalar,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(scalar)
    }
}
crate::destination::completion! {
    ['binding0] (crate::formulation::FieldState, crate::destination::markers::ScalarAddition, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::formulation::FieldState, Box<crate::OperationFailure<crate::formulation::FieldState>>>; []; |self, destination| {
        let (scalar,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_addition(scalar)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::formulation::Field, crate::destination::markers::ScalarDivision, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::Field;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (scalar,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(scalar)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::formulation::Field, crate::destination::markers::ScalarDivision, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::Field>; []; |self, destination| {
        let (scalar,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(scalar)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::formulation::FieldState, crate::destination::markers::ScalarDivision, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::FieldState;
    crate::Result<()>; []; |self, destination| {
        let (scalar,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(scalar)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::formulation::FieldState, crate::destination::markers::ScalarDivision, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::FieldState>; []; |self, destination| {
        let (scalar,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(scalar)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 mut crate::formulation::Field, crate::destination::markers::ScalarDivision, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (scalar,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(scalar)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::formulation::FieldState, crate::destination::markers::ScalarDivision, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (scalar,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(scalar)
    }
}
crate::destination::completion! {
    [Argument0: crate::scalar::ScalarOperand] (crate::formulation::Field, crate::destination::markers::ScalarDivision, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::formulation::Field, Box<crate::OperationFailure<crate::formulation::Field>>>; []; |self, destination| {
        let (scalar,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(scalar)
    }
}
crate::destination::completion! {
    ['binding0] (crate::formulation::FieldState, crate::destination::markers::ScalarDivision, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::formulation::FieldState, Box<crate::OperationFailure<crate::formulation::FieldState>>>; []; |self, destination| {
        let (scalar,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_division(scalar)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::formulation::Field, crate::destination::markers::ScalarMultiplication, (Argument0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::Field;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (scalar,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(scalar)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 crate::formulation::Field, crate::destination::markers::ScalarMultiplication, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::Field>; []; |self, destination| {
        let (scalar,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(scalar)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::formulation::FieldState, crate::destination::markers::ScalarMultiplication, (&'binding2 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::FieldState;
    crate::Result<()>; []; |self, destination| {
        let (scalar,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(scalar)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::formulation::FieldState, crate::destination::markers::ScalarMultiplication, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::FieldState>; []; |self, destination| {
        let (scalar,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(scalar)
    }
}
crate::destination::completion! {
    ['binding0, Argument0: crate::scalar::ScalarOperand] (&'binding0 mut crate::formulation::Field, crate::destination::markers::ScalarMultiplication, (Argument0,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (scalar,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(scalar)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 mut crate::formulation::FieldState, crate::destination::markers::ScalarMultiplication, (&'binding1 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let (scalar,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(scalar)
    }
}
crate::destination::completion! {
    [Argument0: crate::scalar::ScalarOperand] (crate::formulation::Field, crate::destination::markers::ScalarMultiplication, (Argument0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::formulation::Field, Box<crate::OperationFailure<crate::formulation::Field>>>; []; |self, destination| {
        let (scalar,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(scalar)
    }
}
crate::destination::completion! {
    ['binding0] (crate::formulation::FieldState, crate::destination::markers::ScalarMultiplication, (&'binding0 crate::scalar::ScalarState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::formulation::FieldState, Box<crate::OperationFailure<crate::formulation::FieldState>>>; []; |self, destination| {
        let (scalar,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.scalar_multiplication(scalar)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::formulation::Field, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::Field;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::formulation::Field, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::Field>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::formulation::FieldState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::FieldState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::formulation::FieldState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::FieldState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::formulation::Field, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::formulation::FieldState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    [] (crate::formulation::Field, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::formulation::Field, Box<crate::OperationFailure<crate::formulation::Field>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    [] (crate::formulation::FieldState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::formulation::FieldState, Box<crate::OperationFailure<crate::formulation::FieldState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (&'binding0 crate::formulation::Field, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::formulation::Field>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0, E: crate::domain::NumericDomain] (&'binding0 crate::formulation::FieldState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    crate::Result<crate::formulation::FieldState>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain] (crate::formulation::Field, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::formulation::Field, Box<crate::OperationFailure<crate::formulation::Field>>>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    [E: crate::domain::NumericDomain] (crate::formulation::FieldState, crate::destination::markers::SquareRoot, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, E>;
    std::result::Result<crate::formulation::FieldState, Box<crate::OperationFailure<crate::formulation::FieldState>>>; [where  E: crate::domain::FieldDomain,]; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.square_root()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::formulation::Field, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::Field;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::formulation::Field, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::formulation::Field>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::formulation::Field, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::Field>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::formulation::FieldState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::formulation::FieldState;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::formulation::FieldState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    crate::Result<crate::formulation::FieldState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::formulation::FieldState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::formulation::FieldState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::formulation::Field, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 mut crate::formulation::FieldState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::ThisObject;
    crate::Result<()>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::formulation::Field, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::formulation::Field, Box<crate::OperationFailure<crate::formulation::Field>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::formulation::Field, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::formulation::Field, Box<crate::OperationFailure<crate::formulation::Field>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::formulation::FieldState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::CodomainDestination<crate::NewObject, crate::domain::Real>;
    std::result::Result<crate::formulation::FieldState, Box<crate::OperationFailure<crate::formulation::FieldState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
crate::destination::completion! {
    [] (crate::formulation::FieldState, crate::destination::markers::SquaredMagnitude, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::formulation::FieldState, Box<crate::OperationFailure<crate::formulation::FieldState>>>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.squared_magnitude()
    }
}
impl crate::destination::source::Source for crate::formulation::Field {}
impl crate::destination::source::Source for crate::formulation::FieldState {}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for &crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for &crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for &mut crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for &mut crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::AbsoluteValue>
    for crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for &crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for &crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for &mut crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for &mut crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::Conjugation>
    for crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::DomainEmbedding>
    for &crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::DomainEmbedding>
    for &crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::DomainEmbedding>
    for crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::DomainEmbedding>
    for crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for &crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for &crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for &mut crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for &mut crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::EntrywiseDivision>
    for crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::FieldAddition>
    for &crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::FieldAddition>
    for &crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::FieldAddition>
    for &mut crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::FieldAddition>
    for &mut crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::FieldAddition>
    for crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::FieldAddition>
    for crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::FieldSubtraction>
    for &crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::FieldSubtraction>
    for &crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::FieldSubtraction>
    for &mut crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::FieldSubtraction>
    for &mut crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::FieldSubtraction>
    for crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::FieldSubtraction>
    for crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for &crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for &crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for &mut crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for &mut crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::HadamardProduct>
    for crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for &crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for &crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for &crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for &crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for &mut crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for &mut crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::Negation>
    for crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for &crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for &crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for &mut crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for &mut crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarAddition>
    for crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for &crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for &crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for &mut crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for &mut crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarDivision>
    for crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for &crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for &crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for &mut crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for &mut crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::ScalarMultiplication>
    for crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for &crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for &crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for &mut crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for &mut crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquareRoot>
    for crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for &crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for &crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for &mut crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for &mut crate::formulation::FieldState
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for crate::formulation::Field
{
}
impl crate::destination::source::Supports<crate::destination::markers::SquaredMagnitude>
    for crate::formulation::FieldState
{
}
