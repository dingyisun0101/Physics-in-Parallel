//! Typed destination completion for this layer; numerical work stays in its existing implementation.
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::algorithm::coordinates::Basis, crate::destination::markers::CoordinatesInBasis, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (coordinates,) = self.arguments;
        let coordinates = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(coordinates, std::slice::from_ref(self.source.generating_map().target_space().coordinate_axis()))?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.coordinates_in_basis(&coordinates)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::algorithm::coordinates::Basis, crate::destination::markers::CoordinatesInBasis, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (vector,) = self.arguments;
        let vector = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(vector, std::slice::from_ref(self.source.generating_map().target_space().coordinate_axis()))?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.coordinates_in_basis(&vector)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::algorithm::coordinates::BasisState, crate::destination::markers::CoordinatesInBasis, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (vector,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.coordinates_in_basis(vector)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::coordinates::BasisState, crate::destination::markers::CoordinatesInBasis, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (vector,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.coordinates_in_basis(vector)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (crate::algorithm::coordinates::Basis, crate::destination::markers::CoordinatesInBasis, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::algorithm::coordinates::Basis>>>; []; |self, destination| {
        let (coordinates,) = self.arguments;
        let coordinates = match crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(coordinates, std::slice::from_ref(self.source.generating_map().target_space().coordinate_axis())) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.coordinates_in_basis(&coordinates)
    }
}
crate::destination::completion! {
    ['binding0] (crate::algorithm::coordinates::BasisState, crate::destination::markers::CoordinatesInBasis, (&'binding0 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::algorithm::coordinates::BasisState>>>; []; |self, destination| {
        let (coordinates,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.coordinates_in_basis(coordinates)
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::coordinates::Basis, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::coordinates::Basis>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::coordinates::BasisState, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::coordinates::BasisState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::coordinates::LinearMap, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::coordinates::LinearMap>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::algorithm::coordinates::LinearMapState, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::algorithm::coordinates::LinearMapState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::algorithm::coordinates::Basis, crate::destination::markers::LinearCombination, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (coordinates,) = self.arguments;
        let coordinates = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(coordinates, std::slice::from_ref(self.source.generating_map().source_space().coordinate_axis()))?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_combination(&coordinates)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::algorithm::coordinates::Basis, crate::destination::markers::LinearCombination, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (coefficients,) = self.arguments;
        let coefficients = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(coefficients, std::slice::from_ref(self.source.generating_map().source_space().coordinate_axis()))?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_combination(&coefficients)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::algorithm::coordinates::BasisState, crate::destination::markers::LinearCombination, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (coefficients,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_combination(coefficients)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::coordinates::BasisState, crate::destination::markers::LinearCombination, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (coefficients,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_combination(coefficients)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (crate::algorithm::coordinates::Basis, crate::destination::markers::LinearCombination, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::algorithm::coordinates::Basis>>>; []; |self, destination| {
        let (coordinates,) = self.arguments;
        let coordinates = match crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(coordinates, std::slice::from_ref(self.source.generating_map().source_space().coordinate_axis())) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_combination(&coordinates)
    }
}
crate::destination::completion! {
    ['binding0] (crate::algorithm::coordinates::BasisState, crate::destination::markers::LinearCombination, (&'binding0 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::algorithm::coordinates::BasisState>>>; []; |self, destination| {
        let (coordinates,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_combination(coordinates)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::algorithm::coordinates::LinearMap, crate::destination::markers::LinearTransformation, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Vector;
    crate::Result<crate::tensor::VectorUpdate>; []; |self, destination| {
        let (coordinates,) = self.arguments;
        let coordinates = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(coordinates, std::slice::from_ref(self.source.source_space().coordinate_axis()))?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_transformation(&coordinates)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (&'binding0 crate::algorithm::coordinates::LinearMap, crate::destination::markers::LinearTransformation, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Vector>; []; |self, destination| {
        let (coordinates,) = self.arguments;
        let coordinates = crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(coordinates, std::slice::from_ref(self.source.source_space().coordinate_axis()))?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_transformation(&coordinates)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::algorithm::coordinates::LinearMapState, crate::destination::markers::LinearTransformation, (&'binding2 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::VectorState;
    crate::Result<()>; []; |self, destination| {
        let (coordinates,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_transformation(coordinates)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::algorithm::coordinates::LinearMapState, crate::destination::markers::LinearTransformation, (&'binding1 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::VectorState>; []; |self, destination| {
        let (coordinates,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_transformation(coordinates)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Vector>] (crate::algorithm::coordinates::LinearMap, crate::destination::markers::LinearTransformation, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Vector, Box<crate::OperationFailure<crate::algorithm::coordinates::LinearMap>>>; []; |self, destination| {
        let (coordinates,) = self.arguments;
        let coordinates = match crate::initialization::InitializerRecipe::<crate::tensor::Vector>::define_operand(coordinates, std::slice::from_ref(self.source.source_space().coordinate_axis())) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_transformation(&coordinates)
    }
}
crate::destination::completion! {
    ['binding0] (crate::algorithm::coordinates::LinearMapState, crate::destination::markers::LinearTransformation, (&'binding0 crate::tensor::VectorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::VectorState, Box<crate::OperationFailure<crate::algorithm::coordinates::LinearMapState>>>; []; |self, destination| {
        let (coordinates,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.linear_transformation(coordinates)
    }
}
impl crate::destination::source::Source for crate::algorithm::coordinates::LinearMap {}
impl crate::destination::source::Source for crate::algorithm::coordinates::LinearMapState {}
impl crate::destination::source::Source for crate::algorithm::coordinates::Basis {}
impl crate::destination::source::Source for crate::algorithm::coordinates::BasisState {}
impl crate::destination::source::Supports<crate::destination::markers::CoordinatesInBasis>
    for &crate::algorithm::coordinates::Basis
{
}
impl crate::destination::source::Supports<crate::destination::markers::CoordinatesInBasis>
    for &crate::algorithm::coordinates::BasisState
{
}
impl crate::destination::source::Supports<crate::destination::markers::CoordinatesInBasis>
    for crate::algorithm::coordinates::Basis
{
}
impl crate::destination::source::Supports<crate::destination::markers::CoordinatesInBasis>
    for crate::algorithm::coordinates::BasisState
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for &crate::algorithm::coordinates::Basis
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for &crate::algorithm::coordinates::BasisState
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for &crate::algorithm::coordinates::LinearMap
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for &crate::algorithm::coordinates::LinearMapState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LinearCombination>
    for &crate::algorithm::coordinates::Basis
{
}
impl crate::destination::source::Supports<crate::destination::markers::LinearCombination>
    for &crate::algorithm::coordinates::BasisState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LinearCombination>
    for crate::algorithm::coordinates::Basis
{
}
impl crate::destination::source::Supports<crate::destination::markers::LinearCombination>
    for crate::algorithm::coordinates::BasisState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LinearTransformation>
    for &crate::algorithm::coordinates::LinearMap
{
}
impl crate::destination::source::Supports<crate::destination::markers::LinearTransformation>
    for &crate::algorithm::coordinates::LinearMapState
{
}
impl crate::destination::source::Supports<crate::destination::markers::LinearTransformation>
    for crate::algorithm::coordinates::LinearMap
{
}
impl crate::destination::source::Supports<crate::destination::markers::LinearTransformation>
    for crate::algorithm::coordinates::LinearMapState
{
}
