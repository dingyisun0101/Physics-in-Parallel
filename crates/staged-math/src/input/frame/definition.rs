//! Validated raw object metadata, deferred sources and exact native encoding.
use super::*;

/// Canonical numerical object schema, shared by dense, sparse and compact storage.
/// Earlier experimental schemas exposed byte order and are rejected, never reinterpreted.
pub const ENCODED_OBJECT_SCHEMA_VERSION: u32 = 4;

/// Wire layout metadata is checked before retaining a source or decoding values.
#[derive(Clone)]
pub(super) struct FrameFormat {
    /// Numerical wire version, independently of the package release.
    pub(super) schema_version: u32,
    /// Canonical sparse records carry an explicit logical ordinal per value.
    pub(super) sparse: bool,
    /// Canonical compact support code; validated independently of numerical bytes.
    pub(super) compact: Option<String>,
}

/// Validated source metadata and raw bytes, with no decoded or initialized numerical owner.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "ObjectWire", into = "ObjectWire"))]
pub struct EncodedObject {
    pub(super) format: FrameFormat,
    pub(super) source_representation: SourceRepresentation,
    pub(super) axes: Arc<[Axis]>,
    pub(super) integer_bounds: Option<IntegerBounds>,
    pub(super) bytes: Arc<[u8]>,
}
impl std::fmt::Debug for EncodedObject {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EncodedObject")
            .field("schema_version", &self.format.schema_version)
            .field("source_representation", &self.source_representation)
            .field("axes", &self.axes)
            .field("byte_count", &self.bytes.len())
            .finish_non_exhaustive()
    }
}
impl EncodedObject {
    /// Shares the canonical storage vocabulary with file framing without exposing format choices.
    #[cfg(feature = "serde")]
    pub(crate) fn canonical_storage_code(&self) -> &str {
        if self.format.sparse {
            "sparse"
        } else {
            self.format.compact.as_deref().unwrap_or("dense")
        }
    }
    /// Validates file metadata through the same numerical-envelope constructor as Serde.
    #[cfg(feature = "serde")]
    pub(crate) fn from_encoding_parts(
        source_representation: SourceRepresentation,
        axes: Vec<Axis>,
        integer_bounds: Option<IntegerBounds>,
        storage: &str,
        bytes: Vec<u8>,
    ) -> Result<Self> {
        Self::validated_parts(
            FrameFormat {
                schema_version: ENCODED_OBJECT_SCHEMA_VERSION,
                sparse: storage == "sparse",
                compact: (!matches!(storage, "dense" | "sparse")).then(|| storage.to_owned()),
            },
            source_representation,
            axes,
            integer_bounds,
            bytes,
        )
    }
    /// Checks version, labels, shape, source width and lifetime bounds without decoding values.
    pub fn from_parts(
        schema_version: u32,
        source_representation: SourceRepresentation,
        axes: impl IntoIterator<Item = Axis>,
        integer_bounds: Option<IntegerBounds>,
        bytes: impl Into<Arc<[u8]>>,
    ) -> Result<Self> {
        Self::validated_parts(
            FrameFormat {
                schema_version,
                sparse: false,
                compact: None,
            },
            source_representation,
            axes,
            integer_bounds,
            bytes,
        )
    }
    /// Validates compressed raw entries without decoding their numerical values.
    /// Each record contains an eight-byte logical ordinal followed by one encoded
    /// native value. Ordinals must be strictly increasing and inside the object.
    #[cfg(feature = "sparse")]
    pub fn from_sparse_parts(
        source_representation: SourceRepresentation,
        axes: impl IntoIterator<Item = Axis>,
        integer_bounds: Option<IntegerBounds>,
        bytes: impl Into<Arc<[u8]>>,
    ) -> Result<Self> {
        Self::validated_parts(
            FrameFormat {
                schema_version: ENCODED_OBJECT_SCHEMA_VERSION,
                sparse: true,
                compact: None,
            },
            source_representation,
            axes,
            integer_bounds,
            bytes,
        )
    }
    pub(super) fn validated_parts(
        format: FrameFormat,
        source_representation: SourceRepresentation,
        axes: impl IntoIterator<Item = Axis>,
        integer_bounds: Option<IntegerBounds>,
        bytes: impl Into<Arc<[u8]>>,
    ) -> Result<Self> {
        let FrameFormat {
            schema_version,
            sparse,
            ref compact,
        } = format;
        #[cfg(not(feature = "sparse"))]
        if sparse {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "compressed encoded objects require the sparse feature",
            ));
        }
        #[cfg(not(feature = "tensor"))]
        if compact.is_some() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "compact encoded objects require the tensor feature",
            ));
        }
        if sparse && compact.is_some() {
            return Err(Error::new(
                ErrorKind::Domain,
                "an encoded object cannot be both sparse and compact",
            ));
        }
        if schema_version != ENCODED_OBJECT_SCHEMA_VERSION {
            return Err(Error::new(
                ErrorKind::Unsupported,
                format!("unsupported encoded-object schema version {schema_version}"),
            ));
        }
        let axes: Arc<[Axis]> = axes.into_iter().collect::<Vec<_>>().into();
        let length = crate::domain::validate_axes(&axes)?;
        #[cfg(feature = "tensor")]
        let length = match compact {
            Some(name) => {
                crate::object::PackedLayout::new(compact::storage(name)?, &axes)?.stored_len()
            }
            None => length,
        };
        let width = source_representation.element_bytes()?;
        let bytes = bytes.into();
        if sparse {
            let record = width + 8;
            if bytes.len() % record != 0 {
                return Err(Error::new(
                    ErrorKind::Indices,
                    "compressed byte count is not a whole number of indexed entries",
                ));
            }
            let mut previous = None;
            for entry in bytes.chunks_exact(record) {
                let index = u64::decode_element(&entry[..8])?;
                if u128::from(index) >= length as u128
                    || previous.is_some_and(|previous| previous >= index)
                {
                    return Err(Error::new(
                        ErrorKind::Indices,
                        "compressed entry ordinals must be unique, increasing and inside the declared axes",
                    ));
                }
                previous = Some(index);
            }
        } else if bytes.len()
            != length.checked_mul(width).ok_or_else(|| {
                Error::new(ErrorKind::Overflow, "encoded object byte count overflow")
            })?
        {
            return Err(Error::new(
                ErrorKind::Indices,
                "encoded object bytes do not match the declared axes and source representation",
            ));
        }
        if let Some(bounds) = integer_bounds {
            if source_representation.domain_name() != "Integer" {
                return Err(Error::new(
                    ErrorKind::Domain,
                    "integer lifetime bounds cannot constrain a noninteger encoded object",
                ));
            }
            if !bounds.fits_representation(source_representation.fixed_native_name()?) {
                return Err(Error::new(
                    ErrorKind::Representation,
                    "encoded integer lifetime bounds do not fit the recorded source width",
                ));
            }
        }
        Ok(Self {
            format,
            source_representation,

            axes,
            integer_bounds,
            bytes,
        })
    }
    /// Reports whether numerical bytes use compressed indexed records.
    pub fn is_sparse(&self) -> bool {
        self.format.sparse
    }
    /// Reports the numerical wire schema, independently of the crate version.
    pub fn schema_version(&self) -> u32 {
        self.format.schema_version
    }
    /// Reports the encoded source type; initialization cannot silently reinterpret it.
    pub fn source_representation(&self) -> SourceRepresentation {
        self.source_representation
    }
    /// Borrows the original mathematical labels in declared logical order.
    pub fn axes(&self) -> &[Axis] {
        &self.axes
    }
    /// Borrows permanent integer requirements, if present in the saved owner.
    pub fn integer_bounds(&self) -> Option<&IntegerBounds> {
        self.integer_bounds.as_ref()
    }
    /// Borrows immutable raw bytes; this does not fill a numerical object.
    pub fn encoded_bytes(&self) -> &[u8] {
        &self.bytes
    }
    /// Binds an order-zero source to a scalar definition; values decode only on launch.
    #[cfg(feature = "serde")]
    pub(crate) fn scalar_definition(&self) -> Result<crate::scalar::Scalar> {
        if !self.axes.is_empty() {
            return Err(Error::new(
                ErrorKind::Indices,
                "encoded scalar must have no axes",
            ));
        }
        Ok(crate::scalar::Scalar::from_definition(self.definition()?))
    }
    /// Explicitly converts encoded source values when initializing a new scalar owner.
    #[cfg(feature = "serde")]
    pub(crate) fn converted_scalar_definition<T: Representation>(
        &self,
    ) -> Result<crate::scalar::Scalar> {
        self.converted_scalar::<T>(false)
    }
    /// Rejects a scalar conversion unless every value survives an exact native round trip.
    #[cfg(feature = "serde")]
    pub(crate) fn exactly_converted_scalar_definition<T: Representation>(
        &self,
    ) -> Result<crate::scalar::Scalar> {
        self.converted_scalar::<T>(true)
    }
    #[cfg(feature = "serde")]
    fn converted_scalar<T: Representation>(&self, exact: bool) -> Result<crate::scalar::Scalar> {
        if !self.axes.is_empty() {
            return Err(Error::new(
                ErrorKind::Indices,
                "encoded scalar must have no axes",
            ));
        }
        Ok(crate::scalar::Scalar::from_definition(
            self.converted::<T>(exact)?,
        ))
    }
    /// Constructs a native source of the recorded domain, still retaining immutable raw bytes.
    pub(crate) fn definition(&self) -> Result<crate::object::InferredDefinition> {
        let mut definition = self.native_definition(false)?;
        // A canonical object already has a binding. Retain that hard fact when
        // restoring it; a fresh object's soft default must not replace it.
        // No values are decoded and explicit conflicting requirements still fail.
        definition.representation = Some(self.decoder_representation(false)?);
        Ok(definition)
    }
    fn native_definition(
        &self,
        portable_conversion: bool,
    ) -> Result<crate::object::InferredDefinition> {
        #[cfg(feature = "sparse")]
        if self.format.sparse {
            let mut definition = self.source_representation.sparse_definition(
                Arc::clone(&self.bytes),
                Arc::clone(&self.axes),
                portable_conversion,
            )?;
            definition.integer_bounds = self.integer_bounds;
            return Ok(definition);
        }
        #[cfg(feature = "tensor")]
        if let Some(name) = &self.format.compact {
            let storage = compact::storage(name)?;
            let support = crate::object::PackedLayout::new(storage, &self.axes)?;
            let entries = crate::object::InferredDefinition::new(
                Arc::from([Axis::with_length(support.stored_len())
                    .and_then(|declared_axis| declared_axis.with_name("entry"))?]),
                crate::object::ObjectExpression::Native(self.native_source(portable_conversion)?),
            )?;
            let mut definition = crate::object::InferredDefinition::primitive(
                Arc::clone(&self.axes),
                vec![crate::preparation::CapturedObject::new(entries)],
                crate::preparation::CanonicalEntries(storage),
            )?;
            definition.integer_bounds = self.integer_bounds;
            return Ok(definition);
        }
        let mut definition = crate::object::InferredDefinition::new(
            Arc::clone(&self.axes),
            crate::object::ObjectExpression::Native(self.native_source(portable_conversion)?),
        )?;
        definition.integer_bounds = self.integer_bounds;
        Ok(definition)
    }
    fn captured(&self) -> Result<crate::preparation::CapturedObject> {
        self.capture_source(true)
    }
    /// Retained restoration preserves native pointer-width identity as well as its values.
    pub(crate) fn retained_source(&self) -> Result<crate::preparation::CapturedObject> {
        self.capture_source(false)
    }
    /// Explicit conversions alone may substitute equivalent portable source integer widths.
    fn capture_source(
        &self,
        portable_conversion: bool,
    ) -> Result<crate::preparation::CapturedObject> {
        let mut decoder = self.native_definition(portable_conversion)?;
        // This private node decodes the recorded input format for an explicit
        // conversion or checkpoint restoration. It is not the target object:
        // the target still binds independently through its own requirements.
        decoder.representation = Some(self.decoder_representation(portable_conversion)?);
        Ok(crate::preparation::CapturedObject::new(decoder))
    }
    /// Retains native pointer identity unless an explicit conversion authorizes a portable decoder.
    fn decoder_representation(&self, portable_conversion: bool) -> Result<&'static str> {
        Ok(match (self.source_representation, portable_conversion) {
            (SourceRepresentation::Isize { .. }, false) => "isize",
            (SourceRepresentation::Usize { .. }, false) => "usize",
            (representation, _) => representation.fixed_native_name()?,
        })
    }
    pub(crate) fn converted<T: Representation>(
        &self,
        exact: bool,
    ) -> Result<crate::object::InferredDefinition> {
        crate::object::InferredDefinition::primitive(
            Arc::clone(&self.axes),
            vec![self.captured()?],
            crate::preparation::CastPrimitive::new::<T>(exact),
        )?
        .with_representation::<T>()
    }
    fn native_source(
        &self,
        portable_conversion: bool,
    ) -> Result<crate::initialization::NativeValues> {
        self.source_representation
            .source(Arc::clone(&self.bytes), portable_conversion)
    }
}

/// Encodes a coherent independent observation without converting its representation.
pub(crate) fn encode(
    values: &crate::preparation::value::NativeSnapshot,
    metadata: &crate::preparation::value::ObjectMetadata,
) -> Result<EncodedObject> {
    fn typed<R: EncodedRepresentation>(
        values: &crate::preparation::value::NativeSnapshot,
        metadata: &crate::preparation::value::ObjectMetadata,
    ) -> Result<EncodedObject> {
        #[cfg(feature = "tensor")]
        if metadata.storage.is_packed() {
            return compact::encode::<R>(values, metadata);
        }
        #[cfg(feature = "sparse")]
        if let Some((entries, _)) = values.indexed_entries::<R>()? {
            let record = R::ELEMENT_BYTES + 8;
            let length = entries.len().checked_mul(record).ok_or_else(|| {
                Error::new(ErrorKind::Overflow, "compressed output byte count overflow")
            })?;
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(length).map_err(|error| {
                Error::new(
                    ErrorKind::Execution,
                    format!("compressed output allocation failed: {error}"),
                )
            })?;
            bytes.resize(length, 0);
            for ((ordinal, value), output) in entries.iter().zip(bytes.chunks_exact_mut(record)) {
                let index = u64::try_from(*ordinal).map_err(|_| {
                    Error::new(
                        ErrorKind::Indices,
                        "logical ordinal exceeds compressed u64 format",
                    )
                })?;
                index.encode_element(&mut output[..8])?;
                value.encode_element(&mut output[8..])?;
            }
            return EncodedObject::from_sparse_parts(
                SourceRepresentation::of::<R>()?,
                metadata.axes.iter().cloned(),
                metadata.integer_bounds,
                bytes,
            );
        }
        let values = values.native_values::<R>()?;
        #[cfg(feature = "sparse")]
        if metadata.storage == crate::object::Storage::Sparse {
            // An algorithm snapshot may hold a dense canonical source copy; its
            // saved owner still uses the declared sparse representation.
            let count = values
                .iter()
                .filter(|value| !value.is_storage_default())
                .count();
            let record_bytes = R::ELEMENT_BYTES + 8;
            let length = count.checked_mul(record_bytes).ok_or_else(|| {
                Error::new(
                    ErrorKind::Overflow,
                    "sparse snapshot encoding size overflow",
                )
            })?;
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(length).map_err(|error| {
                Error::new(
                    ErrorKind::Execution,
                    format!("sparse snapshot encoding allocation failed: {error}"),
                )
            })?;
            bytes.resize(length, 0);
            for ((ordinal, value), output) in values
                .iter()
                .enumerate()
                .filter(|(_, value)| !value.is_storage_default())
                .zip(bytes.chunks_exact_mut(record_bytes))
            {
                let ordinal = u64::try_from(ordinal).map_err(|_| {
                    Error::new(
                        ErrorKind::Overflow,
                        "sparse snapshot ordinal exceeds canonical capacity",
                    )
                })?;
                ordinal.encode_element(&mut output[..8])?;
                value.encode_element(&mut output[8..])?;
            }
            return EncodedObject::from_sparse_parts(
                SourceRepresentation::of::<R>()?,
                metadata.axes.iter().cloned(),
                metadata.integer_bounds,
                bytes,
            );
        }
        let length = values
            .len()
            .checked_mul(R::ELEMENT_BYTES)
            .ok_or_else(|| Error::new(ErrorKind::Overflow, "encoded output byte count overflow"))?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(length).map_err(|error| {
            Error::new(
                ErrorKind::Execution,
                format!("encoded output allocation failed: {error}"),
            )
        })?;
        bytes.resize(length, 0);
        for (value, output) in values.iter().zip(bytes.chunks_exact_mut(R::ELEMENT_BYTES)) {
            value.encode_element(output)?;
        }
        EncodedObject::from_parts(
            ENCODED_OBJECT_SCHEMA_VERSION,
            SourceRepresentation::of::<R>()?,
            metadata.axes.iter().cloned(),
            metadata.integer_bounds,
            bytes,
        )
    }
    macro_rules! dispatch {($($kind:ty),*) => {$(if metadata.representation==std::any::type_name::<$kind>() {return typed::<$kind>(values,metadata);})*};}
    dispatch!(
        i8,
        i16,
        i32,
        i64,
        i128,
        isize,
        u8,
        u16,
        u32,
        u64,
        u128,
        usize,
        f32,
        f64,
        ComplexValue<f32>,
        ComplexValue<f64>,
        bool
    );
    Err(Error::new(
        ErrorKind::Representation,
        "unregistered observation encoding",
    ))
}

#[cfg(feature = "serde")]
/// Deserialization validates the complete header and byte cardinality before exposing a source.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ObjectWire {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    sparse: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    compact: Option<String>,
    schema_version: u32,
    source_representation: SourceRepresentation,
    axes: Arc<[Axis]>,
    integer_bounds: Option<IntegerBounds>,
    bytes: Arc<[u8]>,
}
#[cfg(feature = "serde")]
impl From<EncodedObject> for ObjectWire {
    fn from(value: EncodedObject) -> Self {
        Self {
            sparse: value.format.sparse,
            compact: value.format.compact,
            schema_version: value.format.schema_version,
            source_representation: value.source_representation,
            axes: value.axes,
            integer_bounds: value.integer_bounds,
            bytes: value.bytes,
        }
    }
}
#[cfg(feature = "serde")]
impl TryFrom<ObjectWire> for EncodedObject {
    type Error = Error;
    fn try_from(value: ObjectWire) -> Result<Self> {
        Self::validated_parts(
            FrameFormat {
                schema_version: value.schema_version,
                sparse: value.sparse,
                compact: value.compact,
            },
            value.source_representation,
            value.axes.iter().cloned(),
            value.integer_bounds,
            value.bytes,
        )
    }
}

impl From<EncodedObject> for crate::initialization::Initializer {
    fn from(source: EncodedObject) -> Self {
        Self::composed(move |axes| {
            crate::domain::compatible_axes(axes, source.axes())?;
            let mut source = source.clone();
            source.axes = axes.to_vec().into();
            source.definition()
        })
    }
}
impl From<&EncodedObject> for crate::initialization::Initializer {
    fn from(source: &EncodedObject) -> Self {
        source.clone().into()
    }
}
impl crate::initialization::InitializerRecipe<crate::scalar::Scalar> for EncodedObject {
    fn define(self, axes: &[Axis]) -> Result<crate::scalar::Scalar> {
        crate::initialization::InitializerRecipe::define(
            crate::initialization::Initializer::from(self),
            axes,
        )
    }
}
impl crate::initialization::InitializerRecipe<crate::scalar::Scalar> for &EncodedObject {
    fn define(self, axes: &[Axis]) -> Result<crate::scalar::Scalar> {
        self.clone().define(axes)
    }
}
impl EncodedObject {
    /// Describes explicit source conversion, independent of the destination's declaration.
    /// Attach this recipe through with_initializer; numerical decoding waits for launch.
    pub fn convert_as<T: Representation>(self) -> crate::initialization::Initializer {
        self.conversion_recipe::<T>(false)
    }
    /// Describes conversion that rejects a changed native round trip during launch.
    pub fn convert_exact_as<T: Representation>(self) -> crate::initialization::Initializer {
        self.conversion_recipe::<T>(true)
    }
    fn conversion_recipe<T: Representation>(
        self,
        exact: bool,
    ) -> crate::initialization::Initializer {
        crate::initialization::Initializer::composed(move |axes| {
            crate::domain::compatible_axes(axes, self.axes())?;
            let mut source = self.clone();
            source.axes = axes.to_vec().into();
            source.converted::<T>(exact)
        })
    }
}
