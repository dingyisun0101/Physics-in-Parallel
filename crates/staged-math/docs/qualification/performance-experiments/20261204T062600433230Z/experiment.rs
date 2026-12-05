use std::{hint::black_box,time::Instant};
macro_rules! experiment {($module:ident,$r:ty)=>{mod $module {
 use super::*;type R=$r;
 #[inline(never)]fn raw(source:&[R])->Vec<R>{source.iter().map(|value|value*2.0).collect()}
 #[inline(never)]fn separate_bits(source:&[R])->Vec<R>{let values:Vec<R>=source.iter().map(|value|value*2.0).collect();let mask=R::INFINITY.to_bits();assert!(values.iter().fold(true,|valid,value|valid & (value.to_bits()&mask!=mask)));values}
 #[inline(never)]fn separate_float(source:&[R])->Vec<R>{let values:Vec<R>=source.iter().map(|value|value*2.0).collect();assert!(values.iter().fold(true,|valid,value|valid & (value.abs()<R::INFINITY)));values}
 #[inline(never)]fn fused_bits(source:&[R])->Vec<R>{let mask=R::INFINITY.to_bits();let mut valid=true;let values=source.iter().map(|value|{let value=value*2.0;valid &= value.to_bits()&mask!=mask;value}).collect();assert!(valid);values}
 #[inline(never)]fn fused_float(source:&[R])->Vec<R>{let mut valid=true;let values=source.iter().map(|value|{let value=value*2.0;valid &= value.abs()<R::INFINITY;value}).collect();assert!(valid);values}
 pub fn run(){let source=vec![2.0 as R;65536];let variants:[(&str,fn(&[R])->Vec<R>);5]=[("raw",raw),("separate_bits",separate_bits),("separate_float",separate_float),("fused_bits",fused_bits),("fused_float",fused_float)];let mut samples=vec![Vec::new();variants.len()];
 for trial in 0..9 {for offset in 0..variants.len(){let index=(trial+offset)%variants.len();let function=variants[index].1;let start=Instant::now();for _ in 0..2048{black_box(function(black_box(&source)));}samples[index].push(start.elapsed().as_nanos() as f64/2048.);}}
 for(index,(name,_))in variants.iter().enumerate(){samples[index].sort_by(f64::total_cmp);println!("{} {} {} {:?}",stringify!($r),name,samples[index][4],samples[index]);}
 }
}};}
experiment!(single,f32);experiment!(double,f64);
fn main(){single::run();double::run();}
