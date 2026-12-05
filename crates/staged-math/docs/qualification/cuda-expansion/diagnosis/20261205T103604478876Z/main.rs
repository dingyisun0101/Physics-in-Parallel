#![allow(dead_code, unused_variables, unused_imports)]
use std::{hint::black_box,time::Instant};
#[derive(Clone,Copy)] enum B {Addition,Subtraction,Multiplication,Division}
#[derive(Clone,Copy)] enum U {Negation,Conjugation,AbsoluteValue,SquareRoot,Floor,Ceiling,Truncation,NearestInteger,LogicalNegation,SquaredMagnitude}
mod original;mod maximum;mod sliced;mod sse;mod sse2;
fn call<const OP:u8,const CHECK:bool>(variant:usize,source:&[f64],output:&mut Vec<f64>,scalar:f64){
 let flag=match variant {0=>original::f64_binary::<OP,false>(source,&[],Some(scalar),output,CHECK),1=>maximum::f64_binary::<OP,false>(source,&[],Some(scalar),output,CHECK),2=>sliced::f64_binary::<OP,false>(source,&[],Some(scalar),output,CHECK),3=>sse::f64_binary::<OP,false>(source,&[],Some(scalar),output,CHECK),4=>sse2::f64_binary::<OP,false>(source,&[],Some(scalar),output,CHECK),_=>unreachable!()};black_box(flag.expect("vector feature required"));
}
fn median(v:&[f64])->f64{let mut x=v.to_vec();x.sort_by(f64::total_cmp);x[x.len()/2]}
fn measure<const OP:u8,const CHECK:bool>(name:&str,offset:usize,prefix:usize,length:usize){
 let backing:Vec<f64>=(0..length+512).map(|i|1.+(i%3) as f64).collect();let source=&backing[offset..offset+length];let scalar=if CHECK {2.0} else {0.5};let mut output=Vec::with_capacity(length+prefix);output.resize(prefix,0.0);let destination=output.as_ptr() as usize+prefix*8;
 for variant in 0..5 {output.truncate(prefix);call::<OP,CHECK>(variant,source,&mut output,scalar);assert!(output[prefix..].iter().zip(source).all(|(a,b)| a.to_bits()==(if OP==0 {*b+scalar} else {*b*scalar}).to_bits()));}
 let mut samples:[Vec<f64>;5]=std::array::from_fn(|_|Vec::new());let repetitions=(8_388_608_usize/length).clamp(1,128);
 for trial in 0..9 {for delta in 0..5 {let variant=(trial+delta)%5;let t=Instant::now();for _ in 0..repetitions {output.truncate(prefix);call::<OP,CHECK>(black_box(variant),black_box(source),black_box(&mut output),black_box(scalar));black_box(output.as_slice());}samples[variant].push(t.elapsed().as_secs_f64()*1e9/repetitions as f64);}}
 let medians=samples.each_ref().map(|x|median(x));println!("{{\"operation\":\"{name}\",\"length\":{length},\"source_offset\":{offset},\"destination_prefix\":{prefix},\"source_page_offset\":{},\"destination_page_offset\":{},\"medians_ns\":{medians:?},\"samples\":{samples:?}}}",source.as_ptr() as usize%4096,destination%4096);
}
fn main(){assert!(std::arch::is_x86_feature_detected!("avx2"));for offset in [0,1,2,3,4,7,8,15,16,31,63,127,255,511] {for prefix in [0,1,2,3,4,7,15,31] {measure::<0,true>("checked_addition",offset,prefix,65536);measure::<2,false>("exact_scale_half",offset,prefix,65536);}} for length in [4096,1048576] {for offset in [0,1,2,3] {for prefix in [0,1,2,3] {measure::<0,true>("checked_addition",offset,prefix,length);measure::<2,false>("exact_scale_half",offset,prefix,length);}}}}
