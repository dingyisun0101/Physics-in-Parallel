from pathlib import Path
p=Path('/tmp/staged-f64-square');r=Path.cwd();old=(r/'crates/staged-math/docs/qualification/cuda-expansion/diagnosis/20261205T103033927756Z/original.rs').read_text();(p/'original.rs').write_text(old)
s=old;a=s.index('pub(super) fn f64_unary');part=s[a:];part=part.replace('let mut valid = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));','let mut maximum_exponent = _mm256_setzero_si256();').replace('let infinity = _mm256_set1_pd(f64::INFINITY);','let exponent_mask = _mm256_set1_epi64x(f64::INFINITY.to_bits() as i64);');pattern='''valid = _mm256_and_pd(
                    valid,
                    _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(sign, value), infinity),
                );''';assert pattern in part;part=part.replace(pattern,'''maximum_exponent = _mm256_max_epu32(maximum_exponent, _mm256_and_si256(_mm256_castpd_si256(value), exponent_mask));''').replace('!check || _mm256_movemask_pd(valid) == 15','!check || _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(maximum_exponent, exponent_mask))) == 0');(p/'maximum.rs').write_text(s[:a]+part)
s=(r/'crates/staged-math/src/preparation/cpu_bulk_sse2.rs').read_text().replace('use crate::object::BinaryArithmetic as Binary;','use crate::B as Binary;');(p/'cpu_bulk_sse2.rs').write_text(s)
