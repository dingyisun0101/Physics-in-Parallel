//! Both deferred graphs and retained native caches must actually execute on CUDA.
use super::*;
use crate::{NewObject, WriteResultTo, domain::Axis, input, preparation::device, tensor::Tensor};
use staged_compute::{ExecutionContext, ExecutionMode, ExecutionTarget};
#[test]
#[ignore = "requires explicit partitioned real CUDA qualification"]
fn neighborhood_sums_preserve_edge_order_and_reuse_native_caches() {
    let context = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    macro_rules! check {
        ($r:ty) => {{
            let nodes = Axis::with_length(4).unwrap();
            let graph = super::super::NeighborGraph::on_nodes(nodes.clone())
                .with_edges([[1, 2], [2, 3], [1, 3]])
                .unwrap()
                .with_initializer(input::fixed_width_values(vec![2 as $r, 3., 5.]))
                .unwrap();
            let selected = Tensor::from_initializer(
                [nodes.clone()],
                input::fixed_width_values(vec![true, false, true, true]),
            )
            .unwrap();
            let field = Tensor::from_initializer(
                [nodes.clone()],
                input::fixed_width_values(vec![1 as $r, 2., 4., 8.]),
            )
            .unwrap();
            let sum = (&graph)
                .write_result_to(NewObject)
                .selected_neighborhood_summation(&selected)
                .unwrap();
            let state = device::test_initialize(sum.definition, &context).unwrap();
            assert_eq!(
                state
                    .observe()
                    .unwrap()
                    .values
                    .native_values::<$r>()
                    .unwrap(),
                &[5., 5., 5., 0.]
            );
            drop(state);
            let weighted = (&graph)
                .write_result_to(NewObject)
                .weighted_neighborhood_summation(&field)
                .unwrap();
            let state = device::test_initialize(weighted.definition, &context).unwrap();
            assert_eq!(
                state
                    .observe()
                    .unwrap()
                    .values
                    .native_values::<$r>()
                    .unwrap(),
                &[24., 14., 11., 0.]
            );
            drop(state);
            let mean = (&graph)
                .write_result_to(NewObject)
                .degree_normalized_selected_neighborhood_summation(&selected)
                .unwrap();
            let state = device::test_initialize(mean.definition, &context).unwrap();
            assert_eq!(
                state
                    .observe()
                    .unwrap()
                    .values
                    .native_values::<$r>()
                    .unwrap(),
                &[2.5, 2.5, 2.5, 0.]
            );
            drop(state);
            let ready = graph
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let field = field
                .prepare(&context)
                .and_then(|prepared| prepared.instantiate())
                .unwrap();
            let field = field.instance().unwrap();
            let mut output = ready.instance.metadata().weights;
            output.axes = vec![nodes].into();
            output.storage = crate::object::Storage::Dense;
            let result = ready
                .instance
                .derive_with(&field, output.clone(), move |scope, graph, field| {
                    scope.on_target(ExecutionTarget::Gpu, |scope| {
                        let storage =
                            graph
                                .payload
                                .apply(scope, field, &output, Operation::WeightedSum)?;
                        device::native_buffer::<$r>(&storage)?;
                        Ok(crate::preparation::value::ResidentValue {
                            metadata: output.clone(),
                            storage,
                        })
                    })
                })
                .unwrap();
            assert_eq!(
                result
                    .observe()
                    .unwrap()
                    .values
                    .native_values::<$r>()
                    .unwrap(),
                &[24., 14., 11., 0.]
            );
            drop(result);
            drop(field);
            drop(ready);
        }};
    }
    check!(f32);
    check!(f64);
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
#[ignore = "requires explicit partitioned CUDA performance qualification"]
fn measure_neighborhood_provider_costs() {
    if std::env::var_os("STAGED_CUDA_MEASURE").is_none() {
        return;
    }
    use crate::object::Primitive;
    let context = ExecutionContext::builder()
        .mode(ExecutionMode::Mixed)
        .require_gpu()
        .build()
        .unwrap();
    let n = 65536usize;
    let nodes = Axis::with_length(n).unwrap();
    let edges: Arc<[[usize; 2]]> = (0..n).map(|node| [node, (node + 1) % n]).collect();
    macro_rules! check {
        ($r:ty) => {{
            let definition = input::fixed_width_values(vec![1 as $r; n])
                .into_definition(Arc::from([nodes.clone()]))
                .unwrap();
            let source = definition
                .prepare(&context)
                .unwrap()
                .compute
                .initialize()
                .unwrap();
            let output = source.metadata();
            let inputs = [output.clone(), output.clone()];
            let op = GraphPrimitive::new(nodes.clone(), Arc::clone(&edges), Operation::WeightedSum);
            device::measure_providers(
                &context,
                &source,
                output.clone(),
                op.lower(&output, &inputs).unwrap(),
                op.cuda_lower(&output, &inputs).unwrap().unwrap(),
                2,
                "weighted graph neighborhood",
            );
            drop(source);
        }};
    }
    check!(f32);
    check!(f64);
    assert_eq!(context.resident_bytes(), 0);
}
