use staged_math::{NewObject,WriteResultTo,execution::{ExecutionContext,ExecutionMode},input,tensor::{Axis,Matrix,Storage}};
use std::hint::black_box;
#[path="/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel/tests/staged-math-consumer/examples/support/measurement.rs"] mod measurement;
macro_rules! field {($r:ty)=>{{
let mut builder=ExecutionContext::builder();if std::env::var("STAGED_BENCHMARK_MODE").as_deref()==Ok("mixed"){builder=builder.mode(ExecutionMode::Mixed).require_gpu().gpu_memory_limit_bytes(6*1024*1024*1024);}let context=builder.build().unwrap();
for n in [16usize,32,64,96]{let coefficients:Vec<$r>=(0..n*n).map(|i|if i/n==i%n {4 as $r}else if (i/n).abs_diff(i%n)==1{0.25 as $r}else{0 as $r}).collect();let native=nalgebra::DMatrix::from_row_slice(n,n,&coefficients);
for storage in [Storage::Dense,Storage::Sparse]{let source=Matrix::on_axes(Axis::with_length(n).unwrap(),Axis::with_length(n).unwrap()).with_initializer(input::native_values(coefficients.clone())).unwrap().with_storage(storage).unwrap().initialize(&context).unwrap();let result=(&source).write_result_to(NewObject).matrix_multiplication(&source).unwrap();let observed=result.observe().unwrap();let expected=&native*&native;assert_eq!(observed.native_values::<$r>().unwrap(),expected.as_slice());
measurement::paired("matrix_multiplication",stringify!($r),n,storage,||{black_box((&source).write_result_to(NewObject).matrix_multiplication(&source).unwrap());},||{black_box(black_box(&native)*black_box(&native));});}}}};}
fn main(){field!(f32);field!(f64);}
