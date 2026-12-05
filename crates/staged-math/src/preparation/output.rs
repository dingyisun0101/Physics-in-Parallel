//! Selects the physical output once; dense loops retain their concrete Vec specialization.

/// Expands a typed fill independently for dense and sparse storage. No format flag
/// enters a dense entry loop, and sparse output never allocates a dense temporary.
macro_rules! produce_native {
    ($($tokens:tt)*) => { produce_storage!(native, $($tokens)*) };
}
/// Uses the same storage selection for an explicit user-native callback type.
macro_rules! produce_generated {
    ($($tokens:tt)*) => { produce_storage!(generated, $($tokens)*) };
}
/// Shared expansion keeps the concrete dense factory unchanged.
macro_rules! produce_storage {
    ($factory:ident, $kind:ty, $context:expr, $storage:expr, $axes:expr, |$values:ident| $body:block) => {{
        #[allow(unused_imports, reason = "some typed fills delegate all entry methods")]
        use crate::preparation::output::OutputEntries as _;
        #[cfg(feature = "tensor")]
        if $storage.is_packed() {
            return crate::preparation::packed::produce::<$kind>(
                $context,
                $storage,
                $axes,
                |$values| $body,
            );
        }
        #[cfg(feature = "sparse")]
        {
            if $storage == crate::object::Storage::Sparse {
                crate::preparation::sparse::produce::<$kind>($context, $axes, |$values| $body)
            } else {
                crate::preparation::runtime::ResidentStorage::$factory::<$kind>(
                    $context,
                    $axes,
                    |$values| $body,
                )
            }
        }
        #[cfg(not(feature = "sparse"))]
        {
            let _ = $storage;
            crate::preparation::runtime::ResidentStorage::$factory::<$kind>(
                $context,
                $axes,
                |$values| $body,
            )
        }
    }};
}

/// Small output protocol shared by macro-expanded, statically distinct fills.
pub(super) trait OutputEntries<R: Copy> {
    /// Optional sparse capacity hint, never a correctness or admission condition.
    /// Failure leaves streaming growth available; other formats already admit
    /// their exact capacity and ignore this optimization.
    #[cfg(all(feature = "tensor", feature = "cpu", feature = "sparse"))]
    fn reserve_hint(&mut self, _entries: usize) {}
    /// Appends the next logical entry after any necessary resource admission.
    fn push_checked(&mut self, value: R) -> staged_compute::Result<()>;
    /// Fills a logical prefix, allowing an implicit sparse zero background.
    fn resize_checked(&mut self, length: usize, value: R) -> staged_compute::Result<()>;
    /// Replaces a previously filled logical entry.
    #[cfg(feature = "tensor")]
    fn set_checked(&mut self, index: usize, value: R) -> staged_compute::Result<()>;
    /// Appends an existing native slice without changing representation.
    fn extend_from_slice_checked(&mut self, values: &[R]) -> staged_compute::Result<()> {
        self.extend_checked(values.iter().copied())
    }
    /// Appends entries in their supplied mathematical order.
    fn extend_checked(
        &mut self,
        values: impl IntoIterator<Item = R>,
    ) -> staged_compute::Result<()> {
        for value in values {
            self.push_checked(value)?;
        }
        Ok(())
    }
}
impl<R: Copy> OutputEntries<R> for Vec<R> {
    #[inline]
    fn push_checked(&mut self, value: R) -> staged_compute::Result<()> {
        self.push(value);
        Ok(())
    }
    #[inline]
    fn resize_checked(&mut self, length: usize, value: R) -> staged_compute::Result<()> {
        self.resize(length, value);
        Ok(())
    }
    #[inline]
    #[cfg(feature = "tensor")]
    fn set_checked(&mut self, index: usize, value: R) -> staged_compute::Result<()> {
        self[index] = value;
        Ok(())
    }
    #[inline]
    fn extend_from_slice_checked(&mut self, values: &[R]) -> staged_compute::Result<()> {
        self.extend_from_slice(values);
        Ok(())
    }
    #[inline]
    fn extend_checked(
        &mut self,
        values: impl IntoIterator<Item = R>,
    ) -> staged_compute::Result<()> {
        self.extend(values);
        Ok(())
    }
}

/// Publishes a statically typed mathematical producer into its declared storage.
/// Storage dispatch stays outside the element loop; every callback is monomorphized.
#[cfg(any(feature = "algorithms", feature = "structures"))]
pub(crate) fn produce_values<R: super::element::Element>(
    context: &staged_compute::KernelContext<'_>,
    storage: crate::object::Storage,
    axes: &[crate::domain::Axis],
    mut value: impl FnMut(usize) -> staged_compute::Result<R>,
) -> staged_compute::Result<super::runtime::ResidentStorage> {
    let length = crate::domain::validate_axes(axes).map_err(super::general::failure)?;
    produce_native!(R, context, storage, axes, |values| {
        for ordinal in 0..length {
            values.push_checked(value(ordinal)?)?;
        }
        Ok(())
    })
}

/// Publishes canonical, validated sorted sparse records without a dense intermediary.
/// The tensor owner supplies a known stored-capacity upper bound and proves index
/// uniqueness and canonical zero handling before committing its private result.
#[cfg(all(feature = "sparse", feature = "algorithms", feature = "cpu"))]
pub(crate) fn produce_sparse_canonical<R: super::element::Element>(
    context: &staged_compute::KernelContext<'_>,
    axes: &[crate::domain::Axis],
    count: usize,
    fill: impl FnOnce(&mut Vec<(usize, R)>) -> staged_compute::Result<()>,
) -> staged_compute::Result<super::runtime::ResidentStorage> {
    super::sparse::produce_sorted::<R>(context, axes, count, fill)
}
