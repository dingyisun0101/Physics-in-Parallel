use crate::{
    Error, ErrorKind, Result,
    initialization::{Initializer, InitializerKind, NativeValues},
    scalar::{ComplexValue, ExplicitConversion, Representation},
};
use std::{marker::PhantomData, sync::Arc};

/// Source byte order; it is a file-format property, not an execution backend.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ByteOrder {
    /// Least significant source byte first.
    LittleEndian,
    /// Most significant source byte first.
    BigEndian,
}

/// Native representations with an explicit binary element encoding.
pub trait EncodedRepresentation: Representation {
    /// Bytes occupied by one encoded element, including both complex components.
    const ELEMENT_BYTES: usize;
    /// Decodes exactly one element; malformed values return a specific error.
    fn decode_element(bytes: &[u8], order: ByteOrder) -> Result<Self>;
    /// Encodes exactly one element without changing its native representation.
    fn encode_element(self, order: ByteOrder, output: &mut [u8]) -> Result<()>;
}

/// Raw immutable bytes with known source dtype; numerical decoding remains deferred.
#[derive(Clone, Debug)]
pub struct EncodedInput<R: EncodedRepresentation> {
    bytes: Arc<[u8]>,
    order: ByteOrder,
    source: PhantomData<R>,
}

/// Binds raw bytes to source metadata; shape and values are checked separately.
pub fn encoded_values<R: EncodedRepresentation>(
    bytes: impl Into<Arc<[u8]>>,
    order: ByteOrder,
) -> Result<EncodedInput<R>> {
    let bytes = bytes.into();
    if bytes.len() % R::ELEMENT_BYTES != 0 {
        return Err(Error::new(
            ErrorKind::Indices,
            "encoded byte count is not a whole number of source elements",
        ));
    }
    Ok(EncodedInput {
        bytes,
        order,
        source: PhantomData,
    })
}

impl<R: EncodedRepresentation> EncodedInput<R> {
    /// Returns known cardinality without inspecting or decoding source values.
    pub fn len(&self) -> usize {
        self.bytes.len() / R::ELEMENT_BYTES
    }
    /// Reports whether the encoded source has no elements.
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
    /// Describes an explicit source-to-target conversion, performed during launch.
    pub fn convert_as<T: Representation + ExplicitConversion<R>>(self) -> Initializer<T::Domain> {
        let length = self.len();
        Initializer {
            kind: InitializerKind::Native(NativeValues::deferred::<T>(length, move || {
                self.decode()?
                    .into_iter()
                    .map(T::convert_explicitly)
                    .collect()
            })),
        }
    }
    /// Describes an exact conversion; the first initialization rejects rounding.
    pub fn convert_exact_as<T: Representation + ExplicitConversion<R>>(
        self,
    ) -> Initializer<T::Domain>
    where
        R: ExplicitConversion<T>,
    {
        let length = self.len();
        Initializer {
            kind: InitializerKind::Native(NativeValues::deferred::<T>(length, move || {
                self.decode()?
                    .into_iter()
                    .map(|value| {
                        let converted = T::convert_explicitly(value)?;
                        if R::convert_explicitly(converted).ok() != Some(value) {
                            return Err(Error::new(
                                ErrorKind::Inexact,
                                "encoded input exact conversion changes a source value",
                            ));
                        }
                        Ok(converted)
                    })
                    .collect()
            })),
        }
    }
    /// Materializes immutable input only inside a launch's source callback.
    pub(in crate::input) fn decode(&self) -> Result<Vec<R>> {
        let mut values = Vec::new();
        values.try_reserve_exact(self.len()).map_err(|error| {
            Error::new(
                ErrorKind::Execution,
                format!("decoded source allocation failed: {error}"),
            )
        })?;
        for (entry, bytes) in self.bytes.chunks_exact(R::ELEMENT_BYTES).enumerate() {
            let value = R::decode_element(bytes, self.order).map_err(|error| {
                Error::new(
                    error.kind(),
                    format!("encoded source element {}: {error}", entry + 1),
                )
            })?;
            values.push(value);
        }
        Ok(values)
    }
}
impl<R: EncodedRepresentation> From<EncodedInput<R>> for Initializer<R::Domain> {
    fn from(source: EncodedInput<R>) -> Self {
        let length = source.len();
        Self {
            kind: InitializerKind::Native(NativeValues::deferred::<R>(length, move || {
                source.decode()
            })),
        }
    }
}

/// Fixed-width encodings use native bit patterns and never an intermediate float.
macro_rules! primitive { ($($kind:ty),*) => {$(impl EncodedRepresentation for $kind {
    const ELEMENT_BYTES: usize = size_of::<Self>();
    fn decode_element(bytes:&[u8],order:ByteOrder)->Result<Self>{
        let bytes=bytes.try_into().map_err(|_|Error::new(ErrorKind::Indices,"encoded element has an incorrect byte width"))?;
        Ok(match order { ByteOrder::LittleEndian=>Self::from_le_bytes(bytes), ByteOrder::BigEndian=>Self::from_be_bytes(bytes) })
    }
    fn encode_element(self,order:ByteOrder,output:&mut[u8])->Result<()>{
        if output.len()!=Self::ELEMENT_BYTES{return Err(Error::new(ErrorKind::Indices,"encoded output has an incorrect byte width"));}
        output.copy_from_slice(&match order { ByteOrder::LittleEndian=>self.to_le_bytes(),ByteOrder::BigEndian=>self.to_be_bytes() });Ok(())
    }
})*}; }
primitive!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
);

impl EncodedRepresentation for bool {
    const ELEMENT_BYTES: usize = 1;
    fn decode_element(bytes: &[u8], _: ByteOrder) -> Result<Self> {
        match bytes {
            [0] => Ok(false),
            [1] => Ok(true),
            _ => Err(Error::new(
                ErrorKind::Domain,
                "encoded Boolean must be exactly byte zero or one",
            )),
        }
    }
    fn encode_element(self, _: ByteOrder, output: &mut [u8]) -> Result<()> {
        if output.len() != 1 {
            return Err(Error::new(
                ErrorKind::Indices,
                "encoded Boolean output requires one byte",
            ));
        }
        output[0] = u8::from(self);
        Ok(())
    }
}
macro_rules! complex {($($component:ty),*)=>{$(impl EncodedRepresentation for ComplexValue<$component>{
    const ELEMENT_BYTES:usize=2*size_of::<$component>();
    fn decode_element(bytes:&[u8],order:ByteOrder)->Result<Self>{
        if bytes.len()!=Self::ELEMENT_BYTES{return Err(Error::new(ErrorKind::Indices,"encoded complex element has incorrect byte width"));}
        let (real,imaginary)=bytes.split_at(size_of::<$component>());
        Ok(Self::new(<$component>::decode_element(real,order)?,<$component>::decode_element(imaginary,order)?))
    }
    fn encode_element(self,order:ByteOrder,output:&mut[u8])->Result<()>{
        if output.len()!=Self::ELEMENT_BYTES{return Err(Error::new(ErrorKind::Indices,"encoded complex output has incorrect byte width"));}
        let (real,imaginary)=output.split_at_mut(size_of::<$component>());self.re.encode_element(order,real)?;self.im.encode_element(order,imaginary)
    }
})*};}
complex!(f32, f64);
