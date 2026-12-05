//! Component checks preserve overflow diagnostics even when CUDA contracts arithmetic.
use cubecl::prelude::*;
/// A complex component product is an observable checked intermediate. Its
/// overflow must remain an error even if a subsequent component cancels it.
#[cube]
pub(crate) fn checked_product<F: Float + CubePrimitive<WithScalar<bool> = bool>>(
    left: F,
    right: F,
    status: &mut [Atomic<u32>],
    failure: u32,
) -> F {
    let value = left * right;
    if value.is_nan() || value.is_inf() {
        status[0].fetch_min(failure);
    }
    value
}
