//! Bounded nonnegative values with representation selected once at construction.
use super::scalar::UnsignedWidth;
use super::{Scalar, ScalarCastError};
use num_traits::{PrimInt, Unsigned};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

#[derive(Clone, Debug, PartialEq, Eq)]
enum Storage {
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
    U64(Vec<u64>),
    U128(Vec<u128>),
}

/// A contiguous integer buffer sized for an inclusive bound valid for its entire
/// lifetime. Kernel visitors dispatch once per operation, never per element.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnsignedValues {
    storage: Storage,
    maximum: u128,
}

/// An extension kernel over two concrete unsigned slices. The element types
/// are selected before entering `run`; arithmetic is statically specialized.
pub trait UnsignedPairKernel {
    type Output;
    fn run<L: Scalar + PrimInt + Unsigned, C: Scalar + PrimInt + Unsigned>(
        &mut self,
        left: &mut [L],
        right: &mut [C],
    ) -> Self::Output;
}

/// Read-only counterpart for reductions over concretely represented buffers.
pub trait UnsignedPairReduction {
    type Output;
    fn run<L: Scalar + PrimInt + Unsigned, C: Scalar + PrimInt + Unsigned>(
        &self,
        left: &[L],
        right: &[C],
    ) -> Self::Output;
}

macro_rules! dispatch {
    ($storage:expr, $slice:ident, $body:expr) => {
        match $storage {
            Storage::U8($slice) => $body,
            Storage::U16($slice) => $body,
            Storage::U32($slice) => $body,
            Storage::U64($slice) => $body,
            Storage::U128($slice) => $body,
        }
    };
}

impl UnsignedValues {
    /// Chooses storage from the lifetime bound, checking every initial value.
    pub fn new<T: Scalar + PrimInt + Unsigned>(
        values: Vec<T>,
        maximum: u128,
    ) -> Result<Self, ScalarCastError> {
        for &value in &values {
            let value = value.to_u128().expect("unsigned primitive fits u128");
            if value > maximum {
                return Err(ScalarCastError::RealPartOutOfRange {
                    source: core::any::type_name::<T>(),
                    target: "bounded unsigned values",
                });
            }
        }
        macro_rules! cast {
            ($ty:ty, $variant:ident) => {
                Storage::$variant(
                    values
                        .into_iter()
                        .map(|v| v.try_cast::<$ty>())
                        .collect::<Result<_, _>>()?,
                )
            };
        }
        let storage = match UnsignedWidth::for_maximum(maximum) {
            UnsignedWidth::U8 => cast!(u8, U8),
            UnsignedWidth::U16 => cast!(u16, U16),
            UnsignedWidth::U32 => cast!(u32, U32),
            UnsignedWidth::U64 => cast!(u64, U64),
            UnsignedWidth::U128 => cast!(u128, U128),
        };
        Ok(Self { storage, maximum })
    }

    pub fn len(&self) -> usize {
        dispatch!(&self.storage, values, values.len())
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub const fn maximum(&self) -> u128 {
        self.maximum
    }
    pub const fn width(&self) -> UnsignedWidth {
        UnsignedWidth::for_maximum(self.maximum)
    }
    pub fn storage_bytes(&self) -> usize {
        self.len() * self.width().bytes()
    }
    pub fn allocated_bytes(&self) -> usize {
        dispatch!(
            &self.storage,
            values,
            values.capacity()
                * core::mem::size_of_val(values.first().unwrap_or(&Default::default()))
        )
    }
    pub(crate) fn with_maximum(self, maximum: u128) -> Result<Self, ScalarCastError> {
        if maximum == self.maximum {
            return Ok(self);
        }
        dispatch!(self.storage, values, Self::new(values, maximum))
    }
    /// Stable address of this object's current contiguous storage. The erased
    /// pointer is for identity checks; typed kernels borrow the real slices.
    pub fn as_ptr(&self) -> *const u8 {
        dispatch!(&self.storage, values, values.as_ptr().cast::<u8>())
    }
    pub fn get(&self, index: usize) -> Option<u128> {
        match &self.storage {
            Storage::U8(values) => values.get(index).copied().map(u128::from),
            Storage::U16(values) => values.get(index).copied().map(u128::from),
            Storage::U32(values) => values.get(index).copied().map(u128::from),
            Storage::U64(values) => values.get(index).copied().map(u128::from),
            Storage::U128(values) => values.get(index).copied(),
        }
    }
    /// Natural-value observation. For a hot numerical loop use a slice kernel.
    pub fn values(&self) -> impl ExactSizeIterator<Item = u128> + '_ {
        (0..self.len()).map(|i| self.get(i).expect("bounded iteration"))
    }

    /// Runs a concrete kernel once over a pair of independently sized buffers.
    /// The kernel must preserve both lifetime bounds. This is an advanced
    /// extension point; prefer invariant-preserving domain operations.
    pub fn with_pair_mut<K: UnsignedPairKernel>(
        &mut self,
        other: &mut Self,
        mut kernel: K,
    ) -> K::Output {
        dispatch!(
            &mut self.storage,
            left,
            dispatch!(&mut other.storage, right, kernel.run(left, right))
        )
    }

    pub fn with_pair<K: UnsignedPairReduction>(&self, other: &Self, kernel: K) -> K::Output {
        dispatch!(
            &self.storage,
            left,
            dispatch!(&other.storage, right, kernel.run(left, right))
        )
    }

    /// Exact conversion at an observation/interchange boundary.
    pub fn to_vec<T: Scalar + PrimInt + Unsigned>(&self) -> Result<Vec<T>, ScalarCastError> {
        dispatch!(
            &self.storage,
            values,
            values.iter().map(|&v| v.try_cast::<T>()).collect()
        )
    }

    /// Consumes this buffer into a concrete primitive representation. The
    /// lifetime bound, including values not currently present, must fit.
    pub fn try_cast<T: Scalar + PrimInt + Unsigned>(self) -> Result<Vec<T>, ScalarCastError> {
        let _: T = self.maximum.try_cast()?;
        self.to_vec()
    }

    /// Copies values into a concrete representation, preserving this object.
    pub fn try_clone_as<T: Scalar + PrimInt + Unsigned>(&self) -> Result<Vec<T>, ScalarCastError> {
        let _: T = self.maximum.try_cast()?;
        self.to_vec()
    }
}

impl<T: Scalar + PrimInt> PartialEq<[T]> for UnsignedValues {
    fn eq(&self, other: &[T]) -> bool {
        self.len() == other.len()
            && self
                .values()
                .zip(other)
                .all(|(a, b)| b.to_u128() == Some(a))
    }
}
impl<T: Scalar + PrimInt, const N: usize> PartialEq<[T; N]> for UnsignedValues {
    fn eq(&self, other: &[T; N]) -> bool {
        self == other.as_slice()
    }
}
impl<T: Scalar + PrimInt> PartialEq<Vec<T>> for UnsignedValues {
    fn eq(&self, other: &Vec<T>) -> bool {
        self == other.as_slice()
    }
}

impl Serialize for UnsignedValues {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        struct Values<'a>(&'a UnsignedValues);
        impl Serialize for Values<'_> {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serialize_values(self.0, serializer)
            }
        }
        let mut state = serializer.serialize_struct("UnsignedValues", 2)?;
        state.serialize_field("maximum", &self.maximum)?;
        state.serialize_field("values", &Values(self))?;
        state.end()
    }
}
impl<'de> Deserialize<'de> for UnsignedValues {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Document {
            maximum: u128,
            values: Vec<u128>,
        }
        let document = Document::deserialize(deserializer)?;
        Self::new(document.values, document.maximum).map_err(serde::de::Error::custom)
    }
}

/// Category populations with a conserved total. The smallest count width is
/// chosen from the total, so any category can acquire the entire population.
/// Serde restoration establishes this lifetime bound exactly once as well.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConservedCounts(UnsignedValues);

impl ConservedCounts {
    pub fn new<T: Scalar + PrimInt + Unsigned>(values: Vec<T>) -> Result<Self, ScalarCastError> {
        let total = values
            .iter()
            .try_fold(0_u128, |sum, value| {
                sum.checked_add(value.to_u128().expect("unsigned scalar"))
            })
            .ok_or(ScalarCastError::RealPartOutOfRange {
                source: "population total",
                target: "u128",
            })?;
        Ok(Self(UnsignedValues::new(values, total)?))
    }
    pub(crate) fn with_labels_mut<K: UnsignedPairKernel>(
        &mut self,
        labels: &mut UnsignedValues,
        kernel: K,
    ) -> K::Output {
        labels.with_pair_mut(&mut self.0, kernel)
    }
}
impl core::ops::Deref for ConservedCounts {
    type Target = UnsignedValues;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl<'de> Deserialize<'de> for ConservedCounts {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::new(Vec::<u128>::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}
impl Serialize for ConservedCounts {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serialize_values(&self.0, serializer)
    }
}
pub(crate) fn serialize_values<S: Serializer>(
    values: &UnsignedValues,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    dispatch!(&values.storage, values, values.serialize(serializer))
}
impl<T: Scalar + PrimInt, const N: usize> PartialEq<[T; N]> for ConservedCounts {
    fn eq(&self, other: &[T; N]) -> bool {
        self.0 == *other
    }
}
impl<T: Scalar + PrimInt> PartialEq<Vec<T>> for ConservedCounts {
    fn eq(&self, other: &Vec<T>) -> bool {
        self.0 == *other
    }
}
