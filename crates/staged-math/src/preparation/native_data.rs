//! CPU numerical owners keep cache facts beside their authoritative locked data.
//! Every committed write invalidates facts under the same exclusive data guard.
use std::sync::RwLock;
#[cfg(all(feature = "tensor", feature = "cpu"))]
use std::sync::atomic::{AtomicU8, Ordering};
#[cfg(all(feature = "algorithms", feature = "cpu"))]
use std::sync::atomic::{AtomicU64, AtomicUsize};

/// Homogeneous native payload plus fixed-size mathematical bookkeeping. The
/// bookkeeping never changes the owner's represented type or numeric contents.
pub(super) struct NativeData<R> {
    pub(super) values: RwLock<Vec<R>>,
    /// Lazily allocated coherent device copy; CPU-only owners pay no cache lock.
    #[cfg(feature = "cuda")]
    pub(super) device: std::sync::OnceLock<std::sync::Mutex<Option<staged_compute::Buffer>>>,
    /// True only after a checked GPU write supersedes the host mirror.
    #[cfg(feature = "cuda")]
    host_stale: std::sync::atomic::AtomicBool,
    #[cfg(all(feature = "tensor", feature = "cpu"))]
    pub(super) facts: NumericalFacts,
}
impl<R> NativeData<R> {
    /// A newly initialized owner has no cached numerical claims.
    #[cfg(feature = "cpu")]
    pub(super) fn new(values: Vec<R>) -> Self {
        Self {
            values: RwLock::new(values),
            #[cfg(feature = "cuda")]
            device: std::sync::OnceLock::new(),
            #[cfg(feature = "cuda")]
            host_stale: std::sync::atomic::AtomicBool::new(false),
            #[cfg(feature = "tensor")]
            facts: NumericalFacts::new(),
        }
    }
    /// Brings the host mirror current only when a preceding GPU write requires it.
    /// The read check is once per owner borrow, outside every numerical loop.
    #[cfg(feature = "cuda")]
    #[inline]
    pub(super) fn synchronize(
        &self,
        context: &staged_compute::KernelContext<'_>,
    ) -> staged_compute::Result<()>
    where
        R: 'static,
    {
        if !self.host_stale.load(std::sync::atomic::Ordering::Acquire) {
            return Ok(());
        }
        self.restore_host(context)
    }
    /// The uncommon device-to-host transition does not enlarge CPU borrow paths.
    #[cfg(feature = "cuda")]
    #[cold]
    #[inline(never)]
    fn restore_host(
        &self,
        context: &staged_compute::KernelContext<'_>,
    ) -> staged_compute::Result<()>
    where
        R: 'static,
    {
        let mut values = self.values.write().map_err(|_| {
            staged_compute::Error::new(
                staged_compute::Phase::Execution,
                "native mirror lock is poisoned",
            )
        })?;
        if self.host_stale.load(std::sync::atomic::Ordering::Acquire) {
            let cache = self
                .device
                .get()
                .expect("a stale host mirror retains a device owner")
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let buffer = cache
                .as_ref()
                .expect("a stale host mirror retains its device buffer");
            super::cuda::synchronize_host(context, buffer, &mut values)?;
            self.host_stale
                .store(false, std::sync::atomic::Ordering::Release);
        }
        Ok(())
    }
    /// A disposable device replica can be rebuilt only while the host is authoritative.
    #[cfg(feature = "cuda")]
    pub(super) fn host_is_current(&self) -> bool {
        !self.host_stale.load(std::sync::atomic::Ordering::Acquire)
    }
    /// Caller owns the value write guard and has attempted a device commit.
    #[cfg(feature = "cuda")]
    pub(super) fn device_modified(&self) {
        self.host_stale
            .store(true, std::sync::atomic::Ordering::Release);
        #[cfg(feature = "tensor")]
        self.facts.invalidate();
    }
    /// Caller holds the exclusive value guard and has completed validation.
    #[cfg(feature = "cpu")]
    pub(super) fn invalidate(&self) {
        #[cfg(feature = "cuda")]
        if let Some(cache) = self.device.get() {
            self.host_stale
                .store(false, std::sync::atomic::Ordering::Release);
            *cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
        #[cfg(feature = "tensor")]
        self.facts.invalidate();
    }
}
/// Cache state is independent of representation. Numeric cache bits are decoded
/// only by the owning algorithm's already selected real component type.
#[cfg(all(feature = "tensor", feature = "cpu"))]
pub(super) struct NumericalFacts {
    /// A guarded cold-path flag avoids resetting unpopulated facts on transient writes.
    populated: AtomicU8,
    /// Unchecked, qualified, or requiring a scaled norm. Read under a data guard.
    normal_squares: AtomicU8,
    /// Every square is finite, proved from the complete initialization range.
    finite_squares: AtomicU8,
    #[cfg(feature = "algorithms")]
    norm_ready: AtomicU8,
    #[cfg(feature = "algorithms")]
    norm_bits: AtomicU64,
    /// Complete square-owner structural claims, guarded by the same data lock.
    #[cfg(feature = "algorithms")]
    structure: AtomicU8,
    /// Index-only bandwidth bounds share the structural publication flag.
    #[cfg(feature = "algorithms")]
    lower_bandwidth: AtomicUsize,
    #[cfg(feature = "algorithms")]
    upper_bandwidth: AtomicUsize,
    #[cfg(feature = "algorithms")]
    exact_symmetry: AtomicU8,
    /// Mathematical Hermiticity does not require matching real signed-zero bits.
    #[cfg(feature = "algorithms")]
    hermitian: AtomicU8,
}
#[cfg(all(feature = "tensor", feature = "cpu"))]
const UNCHECKED: u8 = 0;
#[cfg(all(feature = "tensor", feature = "cpu"))]
const QUALIFIED: u8 = 1;
#[cfg(all(feature = "tensor", feature = "cpu"))]
const REQUIRES_SCALING: u8 = 2;
#[cfg(all(feature = "tensor", feature = "cpu"))]
impl NumericalFacts {
    /// Fixed metadata requires no separate allocation or worker pool.
    pub(super) fn new() -> Self {
        Self {
            populated: AtomicU8::new(UNCHECKED),
            normal_squares: AtomicU8::new(UNCHECKED),
            finite_squares: AtomicU8::new(UNCHECKED),
            #[cfg(feature = "algorithms")]
            norm_ready: AtomicU8::new(UNCHECKED),
            #[cfg(feature = "algorithms")]
            norm_bits: AtomicU64::new(0),
            #[cfg(feature = "algorithms")]
            structure: AtomicU8::new(0),
            #[cfg(feature = "algorithms")]
            lower_bandwidth: AtomicUsize::new(0),
            #[cfg(feature = "algorithms")]
            upper_bandwidth: AtomicUsize::new(0),
            #[cfg(feature = "algorithms")]
            exact_symmetry: AtomicU8::new(0),
            #[cfg(feature = "algorithms")]
            hermitian: AtomicU8::new(0),
        }
    }
    /// Reset before the first committed write, while readers are excluded.
    pub(super) fn invalidate(&self) {
        if self.populated.load(Ordering::Acquire) == UNCHECKED {
            return;
        }
        self.populated.store(UNCHECKED, Ordering::Release);
        self.normal_squares.store(UNCHECKED, Ordering::Release);
        self.finite_squares.store(UNCHECKED, Ordering::Release);
        #[cfg(feature = "algorithms")]
        {
            self.norm_ready.store(UNCHECKED, Ordering::Release);
            self.structure.store(0, Ordering::Release);
            self.exact_symmetry.store(0, Ordering::Release);
            self.hermitian.store(0, Ordering::Release);
        }
    }
    /// Seeding occurs only inside initialization, before an owner is published,
    /// from bounds that enclose its complete immutable payload.
    pub(super) fn seed_square_range(&self) {
        self.populated.store(QUALIFIED, Ordering::Release);
        self.normal_squares.store(QUALIFIED, Ordering::Release);
    }
    /// Seed only before publication from a complete immutable native input range.
    pub(super) fn seed_finite_square_range(&self) {
        self.populated.store(QUALIFIED, Ordering::Release);
        self.finite_squares.store(QUALIFIED, Ordering::Release);
    }
    /// The caller retains a read guard; this universal fact also covers subsets.
    pub(super) fn squares_are_known_finite(&self) -> bool {
        self.finite_squares.load(Ordering::Acquire) == QUALIFIED
    }
    /// The caller holds an owner read guard over the complete native payload.
    /// Concurrent readers may compute the same fact; writers cannot intervene.
    pub(super) fn normal_squares<R: Copy>(
        &self,
        values: &[R],
        qualify: impl Fn(R) -> bool,
    ) -> bool {
        match self.normal_squares.load(Ordering::Acquire) {
            QUALIFIED => true,
            REQUIRES_SCALING => false,
            _ => {
                let valid = values
                    .iter()
                    .fold(true, |valid, value| valid & qualify(*value));
                self.populated.store(QUALIFIED, Ordering::Release);
                self.normal_squares.store(
                    if valid { QUALIFIED } else { REQUIRES_SCALING },
                    Ordering::Release,
                );
                valid
            }
        }
    }
    /// An opaque algorithm-owned structural bitset; bit 7 records completion.
    #[cfg(feature = "algorithms")]
    pub(super) fn structure(&self) -> Option<u8> {
        let value = self.structure.load(Ordering::Acquire);
        (value & 128 != 0).then_some(value & 127)
    }
    /// Stores a completed classification while the complete-owner read guard is held.
    #[cfg(feature = "algorithms")]
    pub(super) fn remember_structure(&self, value: u8, lower: usize, upper: usize) {
        self.populated.store(QUALIFIED, Ordering::Release);
        debug_assert!(value < 128);
        self.lower_bandwidth.store(lower, Ordering::Relaxed);
        self.upper_bandwidth.store(upper, Ordering::Relaxed);
        self.structure.store(value | 128, Ordering::Release);
    }
    /// The structural publication flag synchronizes both index bounds.
    #[cfg(feature = "algorithms")]
    pub(super) fn bandwidth(&self) -> Option<(usize, usize)> {
        self.structure()?;
        Some((
            self.lower_bandwidth.load(Ordering::Relaxed),
            self.upper_bandwidth.load(Ordering::Relaxed),
        ))
    }
    /// Exact bitwise symmetry is separate from mathematical equality at signed zero.
    #[cfg(feature = "algorithms")]
    pub(super) fn exact_symmetry(&self) -> Option<bool> {
        match self.exact_symmetry.load(Ordering::Acquire) {
            1 => Some(true),
            2 => Some(false),
            _ => None,
        }
    }
    /// Publication cannot race a write while the caller retains the data guard.
    #[cfg(feature = "algorithms")]
    pub(super) fn remember_exact_symmetry(&self, value: bool) {
        self.populated.store(QUALIFIED, Ordering::Release);
        self.exact_symmetry
            .store(if value { 1 } else { 2 }, Ordering::Release);
    }
    /// The algorithm checks A equals its conjugate transpose under the owner guard.
    #[cfg(feature = "algorithms")]
    pub(super) fn hermitian(&self) -> Option<bool> {
        match self.hermitian.load(Ordering::Acquire) {
            1 => Some(true),
            2 => Some(false),
            _ => None,
        }
    }
    /// Writes invalidate this claim independently of bitwise real symmetry.
    #[cfg(feature = "algorithms")]
    pub(super) fn remember_hermitian(&self, value: bool) {
        self.populated.store(QUALIFIED, Ordering::Release);
        self.hermitian
            .store(if value { 1 } else { 2 }, Ordering::Release);
    }
    /// Exact scalar component bits for a complete-owner diagnostic norm.
    #[cfg(feature = "algorithms")]
    pub(super) fn norm_bits(&self) -> Option<u64> {
        (self.norm_ready.load(Ordering::Acquire) == QUALIFIED)
            .then(|| self.norm_bits.load(Ordering::Relaxed))
    }
    /// A complete-owner read guard prevents writes between calculation and store.
    #[cfg(feature = "algorithms")]
    pub(super) fn remember_norm(&self, bits: u64) {
        self.populated.store(QUALIFIED, Ordering::Release);
        self.norm_bits.store(bits, Ordering::Relaxed);
        self.norm_ready.store(QUALIFIED, Ordering::Release);
    }
}
