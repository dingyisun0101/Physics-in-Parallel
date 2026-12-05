from pathlib import Path
p=Path('/tmp/staged-f64-kernels');s=Path('crates/staged-math/src/preparation/cpu_bulk.rs').read_text().replace('use crate::object::{BinaryArithmetic as B, UnaryArithmetic as U};','use crate::{B, U};');(p/'original.rs').write_text(s)
a=s.index('pub(super) fn f64_binary');b=s.index('/// Returns None',a+1);part=s[a:b]
part=part.replace('let mut valid = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));','let mut maximum_exponent = _mm256_setzero_si256();').replace('let infinity = _mm256_set1_pd(f64::INFINITY);','let exponent_mask = _mm256_set1_epi64x(f64::INFINITY.to_bits() as i64);')
old='''valid = _mm256_and_pd(
                    valid,
                    _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(sign, value), infinity),
                );''';assert old in part;part=part.replace(old,'''maximum_exponent = _mm256_max_epu32(
                    maximum_exponent,
                    _mm256_and_si256(_mm256_castpd_si256(value), exponent_mask),
                );''').replace('!check || _mm256_movemask_pd(valid) == 15','!check || _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(maximum_exponent, exponent_mask))) == 0')
maximum=s[:a]+part+s[b:];(p/'maximum.rs').write_text(maximum)
kstart=part.index('unsafe fn f64_binary_avx2');kernel=part[kstart:];kernel=kernel.replace('output: &mut Vec<f64>','output: &mut [std::mem::MaybeUninit<f64>]').replace('let previous = output.len();','let previous = 0;').replace('let pointer = output.as_mut_ptr().add(previous);','let pointer = output.as_mut_ptr().cast::<f64>().add(previous);').replace('output.set_len(previous + source.len());','debug_assert_eq!(output.len(), source.len());')
wrapper='''pub(super) fn f64_binary<const OP: u8, const ZERO_PREFIX: bool>(source:&[f64],right:&[f64],scalar:Option<f64>,output:&mut Vec<f64>,check:bool)->Option<bool>{
 if source.len()<32 || output.capacity()-output.len()<source.len() || (scalar.is_none() && right.len()!=source.len()) || !std::arch::is_x86_feature_detected!("avx2") {return None;}
 let previous=output.len();
 let spare=&mut output.spare_capacity_mut()[..source.len()];
 let valid=unsafe {match (scalar.is_some(),check) {
  (true,true)=>f64_binary_avx2::<OP,ZERO_PREFIX,true,true>(source,right,scalar,spare,check),
  (true,false)=>f64_binary_avx2::<OP,ZERO_PREFIX,true,false>(source,right,scalar,spare,check),
  (false,true)=>f64_binary_avx2::<OP,ZERO_PREFIX,false,true>(source,right,scalar,spare,check),
  (false,false)=>f64_binary_avx2::<OP,ZERO_PREFIX,false,false>(source,right,scalar,spare,check),
 }};
 unsafe {output.set_len(previous+source.len());}
 Some(valid)
}
#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx2")]
'''
sliced=s[:a]+wrapper+kernel+s[b:];(p/'sliced.rs').write_text(sliced)
ssepart=wrapper+kernel;ssepart=ssepart.replace('f64_binary_avx2','f64_binary_sse41').replace('"avx2"','"sse4.1"').replace('_mm256_','_mm_').replace('_mm_castsi256_pd','_mm_castsi128_pd').replace('_mm_castpd_si256','_mm_castpd_si128').replace('_mm_set1_epi64x','_mm_set1_epi64x').replace('position + 4 <= source.len()', 'position + 2 <= source.len()').replace('position += 4;', 'position += 2;')
sse=s[:a]+ssepart+s[b:];(p/'sse.rs').write_text(sse)

for name in ['original','maximum','sliced','sse']:
 q=p/(name+'.rs');text=q.read_text();aa=text.index('pub(super) fn f64_binary');bb=text.index('/// Returns None',aa+1);q.write_text('use crate::{B,U};\n'+text[aa:bb].replace('_mm_setzero_si256','_mm_setzero_si128').replace('_mm_and_si256','_mm_and_si128'))
text=(p/'sse.rs').read_text().replace('sse4.1','sse2').replace('f64_binary_sse41','f64_binary_sse2').replace('_mm_max_epu32','_mm_max_epi16').replace('_mm_cmpeq_epi64','_mm_cmpeq_epi32');(p/'sse2.rs').write_text(text)
