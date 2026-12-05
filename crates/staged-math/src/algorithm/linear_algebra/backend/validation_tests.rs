//! Cholesky validation retains every lower-coefficient failure for all fields.
use super::{Field, factor_rank, finite, finite_cholesky};
use crate::scalar::ComplexValue;
use nalgebra::DMatrix;

#[test]
fn lower_factor_validation_preserves_all_native_nonfinite_failures() {
    fn verify<R: Field>(zero: R, invalid: &[R])
    where
        R::RealField: Copy,
    {
        for (rows, columns) in [(0, 3), (3, 0), (2, 3), (3, 2)] {
            let one = <R as nalgebra::ComplexField>::from_real(R::dimension(1));
            let factor = DMatrix::from_fn(
                rows,
                columns,
                |row, column| {
                    if row == column { one } else { zero }
                },
            );
            assert_eq!(factor_rank(&factor, R::dimension(0)).0, rows.min(columns));
        }
        for n in [0, 1, 3, 4, 16, 32] {
            let mut values = DMatrix::from_element(n, n, zero);
            assert!(finite_cholesky(&values).is_ok());
            for column in 0..n {
                for row in column..n {
                    for &invalid in invalid {
                        values[(row, column)] = invalid;
                        let expected = finite(&values, "Cholesky factorization").unwrap_err();
                        let actual = finite_cholesky(&values).unwrap_err();
                        assert_eq!(actual.kind(), expected.kind());
                        assert_eq!(actual.to_string(), expected.to_string());
                    }
                    values[(row, column)] = zero;
                }
            }
        }
    }
    verify(0_f32, &[f32::INFINITY, f32::NEG_INFINITY, f32::NAN]);
    verify(0_f64, &[f64::INFINITY, f64::NEG_INFINITY, f64::NAN]);
    macro_rules! complex {
        ($r:ty) => {
            verify(
                ComplexValue::new(0 as $r, 0 as $r),
                &[
                    ComplexValue::new(<$r>::INFINITY, 0 as $r),
                    ComplexValue::new(0 as $r, <$r>::NEG_INFINITY),
                    ComplexValue::new(<$r>::NAN, 0 as $r),
                    ComplexValue::new(0 as $r, <$r>::NAN),
                ],
            );
        };
    }
    complex!(f32);
    complex!(f64);
}
