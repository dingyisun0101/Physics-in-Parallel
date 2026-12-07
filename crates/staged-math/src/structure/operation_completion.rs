//! Typed destination completion for this layer; numerical work stays in its existing implementation.
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::structure::NeighborGraph, crate::destination::markers::DegreeNormalizedSelectedNeighborhoodSummation, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (source,) = self.arguments;
        let source = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(source, std::slice::from_ref(self.source.node_axis()))?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.degree_normalized_selected_neighborhood_summation(&source)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::structure::NeighborGraph, crate::destination::markers::DegreeNormalizedSelectedNeighborhoodSummation, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (selected,) = self.arguments;
        let selected = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(selected, std::slice::from_ref(self.source.node_axis()))?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.degree_normalized_selected_neighborhood_summation(&selected)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::structure::NeighborGraphState, crate::destination::markers::DegreeNormalizedSelectedNeighborhoodSummation, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (selected,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.degree_normalized_selected_neighborhood_summation(selected)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::structure::NeighborGraphState, crate::destination::markers::DegreeNormalizedSelectedNeighborhoodSummation, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (selected,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.degree_normalized_selected_neighborhood_summation(selected)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (crate::structure::NeighborGraph, crate::destination::markers::DegreeNormalizedSelectedNeighborhoodSummation, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::structure::NeighborGraph>>>; []; |self, destination| {
        let (values,) = self.arguments;
        let values = match crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(values, std::slice::from_ref(self.source.node_axis())) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.degree_normalized_selected_neighborhood_summation(&values)
    }
}
crate::destination::completion! {
    ['binding0] (crate::structure::NeighborGraphState, crate::destination::markers::DegreeNormalizedSelectedNeighborhoodSummation, (&'binding0 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::structure::NeighborGraphState>>>; []; |self, destination| {
        let (values,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.degree_normalized_selected_neighborhood_summation(values)
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::structure::NeighborGraph, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::structure::NeighborGraph>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::structure::NeighborGraphState, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::structure::NeighborGraphState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0] (&'binding0 crate::structure::SpatialIndexState, crate::destination::markers::IndependentCopy, (), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::structure::SpatialIndexState>; []; |self, destination| {
        let () = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.independent_copy()
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::structure::NeighborGraph, crate::destination::markers::SelectedNeighborhoodSummation, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (source,) = self.arguments;
        let source = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(source, std::slice::from_ref(self.source.node_axis()))?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.selected_neighborhood_summation(&source)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::structure::NeighborGraph, crate::destination::markers::SelectedNeighborhoodSummation, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (selected,) = self.arguments;
        let selected = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(selected, std::slice::from_ref(self.source.node_axis()))?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.selected_neighborhood_summation(&selected)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::structure::NeighborGraphState, crate::destination::markers::SelectedNeighborhoodSummation, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (selected,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.selected_neighborhood_summation(selected)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::structure::NeighborGraphState, crate::destination::markers::SelectedNeighborhoodSummation, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (selected,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.selected_neighborhood_summation(selected)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (crate::structure::NeighborGraph, crate::destination::markers::SelectedNeighborhoodSummation, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::structure::NeighborGraph>>>; []; |self, destination| {
        let (values,) = self.arguments;
        let values = match crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(values, std::slice::from_ref(self.source.node_axis())) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.selected_neighborhood_summation(&values)
    }
}
crate::destination::completion! {
    ['binding0] (crate::structure::NeighborGraphState, crate::destination::markers::SelectedNeighborhoodSummation, (&'binding0 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::structure::NeighborGraphState>>>; []; |self, destination| {
        let (values,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.selected_neighborhood_summation(values)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::structure::NeighborGraph, crate::destination::markers::WeightedNeighborhoodSummation, (Operand0,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::Tensor;
    crate::Result<crate::tensor::TensorUpdate>; []; |self, destination| {
        let (source,) = self.arguments;
        let source = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(source, std::slice::from_ref(self.source.node_axis()))?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.weighted_neighborhood_summation(&source)
    }
}
crate::destination::completion! {
    ['binding0, Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (&'binding0 crate::structure::NeighborGraph, crate::destination::markers::WeightedNeighborhoodSummation, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::Tensor>; []; |self, destination| {
        let (values,) = self.arguments;
        let values = crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(values, std::slice::from_ref(self.source.node_axis()))?;
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.weighted_neighborhood_summation(&values)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1, 'binding2] (&'binding0 crate::structure::NeighborGraphState, crate::destination::markers::WeightedNeighborhoodSummation, (&'binding2 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => &'binding1 mut crate::tensor::TensorState;
    crate::Result<()>; []; |self, destination| {
        let (values,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.weighted_neighborhood_summation(values)
    }
}
crate::destination::completion! {
    ['binding0, 'binding1] (&'binding0 crate::structure::NeighborGraphState, crate::destination::markers::WeightedNeighborhoodSummation, (&'binding1 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    crate::Result<crate::tensor::TensorState>; []; |self, destination| {
        let (values,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.weighted_neighborhood_summation(values)
    }
}
crate::destination::completion! {
    [Operand0: crate::initialization::InitializerRecipe<crate::tensor::Tensor>] (crate::structure::NeighborGraph, crate::destination::markers::WeightedNeighborhoodSummation, (Operand0,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::Tensor, Box<crate::OperationFailure<crate::structure::NeighborGraph>>>; []; |self, destination| {
        let (values,) = self.arguments;
        let values = match crate::initialization::InitializerRecipe::<crate::tensor::Tensor>::define_operand(values, std::slice::from_ref(self.source.node_axis())) { Ok(value) => value, Err(error) => return Err(Box::new(crate::OperationFailure::new(error, self.source))) };
        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.weighted_neighborhood_summation(&values)
    }
}
crate::destination::completion! {
    ['binding0] (crate::structure::NeighborGraphState, crate::destination::markers::WeightedNeighborhoodSummation, (&'binding0 crate::tensor::TensorState,), crate::destination::pending::NoWorkspace) => crate::NewObject;
    std::result::Result<crate::tensor::TensorState, Box<crate::OperationFailure<crate::structure::NeighborGraphState>>>; []; |self, destination| {
        let (values,) = self.arguments;

        let writer = crate::WriteResultTo::write_result_to(self.source, destination);
        writer.weighted_neighborhood_summation(values)
    }
}
impl crate::destination::source::Source for crate::structure::NeighborGraph {}
impl crate::destination::source::Source for crate::structure::NeighborGraphState {}
impl crate::destination::source::Source for crate::structure::SpatialIndex {}
impl crate::destination::source::Source for crate::structure::SpatialIndexState {}
impl
    crate::destination::source::Supports<
        crate::destination::markers::DegreeNormalizedSelectedNeighborhoodSummation,
    > for &crate::structure::NeighborGraph
{
}
impl
    crate::destination::source::Supports<
        crate::destination::markers::DegreeNormalizedSelectedNeighborhoodSummation,
    > for &crate::structure::NeighborGraphState
{
}
impl
    crate::destination::source::Supports<
        crate::destination::markers::DegreeNormalizedSelectedNeighborhoodSummation,
    > for crate::structure::NeighborGraph
{
}
impl
    crate::destination::source::Supports<
        crate::destination::markers::DegreeNormalizedSelectedNeighborhoodSummation,
    > for crate::structure::NeighborGraphState
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for &crate::structure::NeighborGraph
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for &crate::structure::NeighborGraphState
{
}
impl crate::destination::source::Supports<crate::destination::markers::IndependentCopy>
    for &crate::structure::SpatialIndexState
{
}
impl
    crate::destination::source::Supports<crate::destination::markers::SelectedNeighborhoodSummation>
    for &crate::structure::NeighborGraph
{
}
impl
    crate::destination::source::Supports<crate::destination::markers::SelectedNeighborhoodSummation>
    for &crate::structure::NeighborGraphState
{
}
impl
    crate::destination::source::Supports<crate::destination::markers::SelectedNeighborhoodSummation>
    for crate::structure::NeighborGraph
{
}
impl
    crate::destination::source::Supports<crate::destination::markers::SelectedNeighborhoodSummation>
    for crate::structure::NeighborGraphState
{
}
impl
    crate::destination::source::Supports<crate::destination::markers::WeightedNeighborhoodSummation>
    for &crate::structure::NeighborGraph
{
}
impl
    crate::destination::source::Supports<crate::destination::markers::WeightedNeighborhoodSummation>
    for &crate::structure::NeighborGraphState
{
}
impl
    crate::destination::source::Supports<crate::destination::markers::WeightedNeighborhoodSummation>
    for crate::structure::NeighborGraph
{
}
impl
    crate::destination::source::Supports<crate::destination::markers::WeightedNeighborhoodSummation>
    for crate::structure::NeighborGraphState
{
}
