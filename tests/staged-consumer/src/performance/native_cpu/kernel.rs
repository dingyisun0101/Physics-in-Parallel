//! Typed CPU loops with one ISA selection and no representation dispatch inside loops.
use std::ops::{Add, Mul, Sub};

/// Private scalar requirements of these bounded real arithmetic examples.
pub(super) trait Element:
    Copy + Default + Send + Sync + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self>
{
    /// Bytes in the once-bound scalar representation.
    const WIDTH: usize;
    /// Exact stencil coefficient in that representation.
    const TWO: Self;
    /// Exact second input used by the fixture recipe.
    const HALF: Self;
    /// Generates one source value directly in the selected representation.
    fn generate(index: usize) -> Self;
    /// Decodes one scalar only during initialization.
    fn decode(bytes: &[u8]) -> Self;
    /// Converts only during explicit observation.
    fn observe(self) -> f64;
}
macro_rules! elements {
    ($($ty:ty),*) => {$(
        impl Element for $ty {
            const WIDTH: usize = std::mem::size_of::<Self>();
            const TWO: Self = 2.0;
            const HALF: Self = 0.5;
            fn generate(index: usize) -> Self { (index % 16) as Self * 0.125 }
            fn decode(bytes: &[u8]) -> Self { Self::from_ne_bytes(bytes.try_into().unwrap()) }
            fn observe(self) -> f64 { self as f64 }
        }
    )*};
}
elements!(f32, f64);

/// One compiled pointwise loop, with ordered fusion selected at monomorphization.
#[inline(always)]
fn pointwise<F: Element, const CHAIN: bool>(a: &[F], b: &[F], out: &mut [F]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    for ((out, &a), &b) in out.iter_mut().zip(a).zip(b) {
        let value = a + b;
        *out = if CHAIN { (value + b) + b } else { value };
    }
}

/// Periodic scalar edges and vectorizable interior preserve the original order.
#[inline(always)]
fn stencil<F: Element>(a: &[F], out: &mut [F], start: usize) {
    let end = start.checked_add(out.len()).unwrap();
    assert!(end <= a.len());
    if out.is_empty() {
        return;
    }
    match a.len() {
        0 => (),
        1 => out[0] = (a[0] + a[0]) - F::TWO * a[0],
        n => {
            let first = usize::from(start == 0);
            let last = out.len() - usize::from(end == n);
            if start == 0 {
                out[0] = (a[1] + a[n - 1]) - F::TWO * a[0];
            }
            for (((out, &right), &left), &center) in out[first..last]
                .iter_mut()
                .zip(&a[start + first + 1..])
                .zip(&a[start + first - 1..])
                .zip(&a[start + first..])
            {
                *out = (right + left) - F::TWO * center;
            }
            if end == n {
                out[out.len() - 1] = (a[0] + a[n - 2]) - F::TWO * a[n - 1];
            }
        }
    }
}

/// SIMD-specialized arithmetic entered only after one CPU feature check.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn pointwise_avx2<F: Element, const CHAIN: bool>(a: &[F], b: &[F], out: &mut [F]) {
    pointwise::<F, CHAIN>(a, b, out);
}
/// SIMD-specialized stencil entered only after one CPU feature check.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn stencil_avx2<F: Element>(a: &[F], out: &mut [F], start: usize) {
    stencil(a, out, start);
}

/// Once-resolved function entries; no worker pool, per-step detection or allocation.
pub(super) struct Kernels<F> {
    /// Existing element order, one addition.
    pub(super) add: unsafe fn(&[F], &[F], &mut [F]),
    /// Existing element order, three additions in one pass.
    pub(super) chain: unsafe fn(&[F], &[F], &mut [F]),
    /// Periodic stencil with scalar boundaries.
    pub(super) stencil: unsafe fn(&[F], &mut [F], usize),
}
impl<F: Element> Kernels<F> {
    /// Resolves the supported ISA once before executing numerical work.
    pub(super) fn new() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") {
            return Self {
                add: pointwise_avx2::<F, false>,
                chain: pointwise_avx2::<F, true>,
                stencil: stencil_avx2::<F>,
            };
        }
        Self {
            add: pointwise::<F, false>,
            chain: pointwise::<F, true>,
            stencil: stencil::<F>,
        }
    }
}
