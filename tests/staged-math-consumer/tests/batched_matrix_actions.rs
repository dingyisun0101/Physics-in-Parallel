#![cfg(all(feature = "algorithms", feature = "sparse"))]
//! Independent batch/row/column loops cover the legacy stacked-vector action meaning.
use staged_math::{
    MathematicalOperations, NewObject,
    execution::ExecutionContext,
    tensor::{Axis, Matrix, Storage, Tensor},
};
#[test]
fn all_storage_families_support_batched_actions_in_both_axis_layouts_and_fixed_destinations() {
    let context = ExecutionContext::cpu().unwrap();
    macro_rules! check {($($native:ty),*)=>{$(
        for storage in [Storage::Dense,Storage::Sparse,Storage::Diagonal,Storage::UpperTriangular,Storage::StrictUpperTriangular,Storage::LowerTriangular,Storage::StrictLowerTriangular,Storage::Symmetric,Storage::Antisymmetric] {
            let row=Axis::with_length(3).and_then(|declared_axis| declared_axis.with_name("row")).unwrap();let column=Axis::with_length(3).and_then(|declared_axis| declared_axis.with_name("column")).unwrap();let batch=Axis::with_length(2).and_then(|declared_axis| declared_axis.with_name("batch")).unwrap();let component=column.with_name("component").unwrap();
            let weights=(0..3).flat_map(|row|(0..3).map(move |column|{let value=match storage {
                Storage::Diagonal=>if row==column{2}else{0},Storage::UpperTriangular=>i32::from(row<=column),Storage::StrictUpperTriangular=>i32::from(row<column),Storage::LowerTriangular=>i32::from(row>=column),Storage::StrictLowerTriangular=>i32::from(row>column),Storage::Symmetric=>if row==column{2}else{1},Storage::Antisymmetric=>if row<column{1}else if row>column{-1}else{0},_=>((row*3+column)%4+1) as i32};value as $native})).collect::<Vec<_>>();
            let values=[1 as $native,2 as $native,3 as $native,4 as $native,5 as $native,6 as $native];let mut expected=Vec::new();for batch in 0..2 {for row in 0..3 {let mut sum=0 as $native;for column in 0..3 {sum+=weights[row*3+column]*values[batch*3+column];}expected.push(sum);}}
            let mut matrix = Matrix::declare(row.clone(), column).unwrap().with_representation::<$native>().unwrap();
            matrix.with_initializer(weights).unwrap();
            let matrix = matrix.with_storage(storage).unwrap();let mut vectors = Tensor::declare([batch.clone(),component]).unwrap().with_representation::<$native>().unwrap();
vectors.with_initializer(values.to_vec()).unwrap();
            for vectors in [vectors.clone(),vectors.permuted_view(["component","batch"]).unwrap()] {
                let product=matrix.as_tensor().contraction(&vectors,[("column","component")]).write_result_to(NewObject).unwrap().axis_permutation(["batch","row"]).write_result_to(NewObject).unwrap();
                assert_eq!(product.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap().observe().unwrap().native_values::<$native>().unwrap(),expected);
                let ready_matrix=matrix.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();let ready_vectors=vectors.prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();let product=ready_matrix.as_tensor().contraction(&ready_vectors,[("column","component")]).write_result_to(NewObject).unwrap().axis_permutation(["batch","row"]).write_result_to(NewObject).unwrap();
                assert_eq!(product.observe().unwrap().native_values::<$native>().unwrap(),expected);
                for destination_storage in [Storage::Dense,Storage::Sparse] {
                    let mut destination = Tensor::declare([batch.clone(),row.clone()]).unwrap().with_representation::<$native>().unwrap();
                    destination.with_initializer(vec![0 as $native;6]).unwrap();
                    let mut destination = destination.with_storage(destination_storage).unwrap().prepare(&context).and_then(|prepared| prepared.instantiate()).unwrap();
                    (&product).independent_copy().write_result_to(&mut destination).unwrap();assert_eq!(destination.storage(),destination_storage);assert_eq!(destination.observe().unwrap().native_values::<$native>().unwrap(),expected);
                }
            }
        }
    )*};}
    check!(f32, f64);
}
