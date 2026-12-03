//! Canonical record framing retains metadata and raw numerical objects.
use super::*;

/// File-local object roles and structural metadata never contain executable closures or addresses.
pub(crate) struct Record {
    pub(crate) kind: String,
    pub(crate) metadata: serde_json::Value,
    pub(crate) objects: Vec<EncodedObject>,
}
/// Fixed field order produces one compact canonical header; numbers occupy separate raw payloads.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    schema_version: u32,
    kind: String,
    metadata: serde_json::Value,
    objects: Vec<ObjectHeader>,
}
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ObjectHeader {
    source_representation: SourceRepresentation,
    axes: Vec<Axis>,
    integer_bounds: Option<IntegerBounds>,
    storage: String,
    byte_count: u64,
}
impl Record {
    pub(crate) fn single(kind: &str, object: EncodedObject) -> Self {
        Self {
            kind: kind.into(),
            metadata: serde_json::Value::Null,
            objects: vec![object],
        }
    }
    /// Role owners supply their structural descriptor; numerical payloads stay canonical objects.
    pub(crate) fn described<T: serde::Serialize>(
        kind: &str,
        metadata: &T,
        objects: Vec<EncodedObject>,
    ) -> Result<Self> {
        Ok(Self {
            kind: kind.into(),
            metadata: serde_json::to_value(metadata)
                .map_err(|error| failure("encode canonical role metadata", error))?,
            objects,
        })
    }
    /// Restores a role-specific descriptor only after checking the mathematical role and arity.
    pub(crate) fn into_described<T: serde::de::DeserializeOwned>(
        self,
        expected: &str,
        count: usize,
    ) -> Result<(T, Vec<EncodedObject>)> {
        if self.kind != expected || self.objects.len() != count {
            return Err(Error::new(
                ErrorKind::Domain,
                format!(
                    "canonical role {expected:?} requires {count} numerical payloads; found {:?} with {}",
                    self.kind,
                    self.objects.len()
                ),
            ));
        }
        let metadata = serde_json::from_value(self.metadata)
            .map_err(|error| failure("decode canonical role metadata", error))?;
        Ok((metadata, self.objects))
    }
    pub(crate) fn into_single(mut self, expected: &str) -> Result<EncodedObject> {
        if self.kind != expected || self.objects.len() != 1 || !self.metadata.is_null() {
            return Err(Error::new(
                ErrorKind::Domain,
                format!(
                    "canonical object requires role {expected:?}, one payload and no additional structural metadata; found {:?}",
                    self.kind
                ),
            ));
        }
        Ok(self
            .objects
            .pop()
            .expect("checked single canonical payload"))
    }
    pub(in crate::serialization) fn write(&self, writer: &mut dyn Write) -> Result<()> {
        if self.kind.is_empty() {
            return Err(Error::new(
                ErrorKind::Domain,
                "canonical record requires a nonempty mathematical role",
            ));
        }
        let header = Header {
            schema_version: ENCODED_OBJECT_SCHEMA_VERSION,
            kind: self.kind.clone(),
            metadata: self.metadata.clone(),
            objects: self
                .objects
                .iter()
                .map(ObjectHeader::from_object)
                .collect::<Result<_>>()?,
        };
        let bytes = serde_json::to_vec(&header)
            .map_err(|error| failure("encode canonical metadata", error))?;
        let length = u64::try_from(bytes.len()).map_err(|_| {
            Error::new(
                ErrorKind::Overflow,
                "canonical header exceeds its supported size",
            )
        })?;
        writer
            .write_all(MAGIC)
            .and_then(|_| writer.write_all(&length.to_le_bytes()))
            .and_then(|_| writer.write_all(&bytes))
            .map_err(|error| failure("write canonical header", error))?;
        for object in &self.objects {
            writer
                .write_all(object.encoded_bytes())
                .map_err(|error| failure("write canonical numerical payload", error))?;
        }
        Ok(())
    }
    pub(in crate::serialization) fn read(
        reader: &mut dyn Read,
        maximum: Option<u64>,
    ) -> Result<Self> {
        let mut source = payload::Reader::new(reader, maximum);
        if source.bytes(8)? != MAGIC {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "source is not a canonical staged-math version-four record",
            ));
        }
        let length = u64::from_le_bytes(
            source
                .bytes(8)?
                .try_into()
                .expect("read exact canonical length"),
        );
        let header: Header = serde_json::from_slice(&source.bytes(length)?)
            .map_err(|error| failure("decode canonical metadata", error))?;
        if header.schema_version != ENCODED_OBJECT_SCHEMA_VERSION || header.kind.is_empty() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "canonical header has an unsupported version or empty mathematical role",
            ));
        }
        let objects = header
            .objects
            .into_iter()
            .map(|header| {
                let bytes = source.bytes(header.byte_count)?;
                header.into_object(bytes)
            })
            .collect::<Result<_>>()?;
        source.finish()?;
        Ok(Self {
            kind: header.kind,
            metadata: header.metadata,
            objects,
        })
    }
}
impl ObjectHeader {
    fn from_object(object: &EncodedObject) -> Result<Self> {
        let storage = object.canonical_storage_code().to_owned();
        Ok(Self {
            source_representation: object.source_representation(),
            axes: object.axes().to_vec(),
            integer_bounds: object.integer_bounds().copied(),
            storage,
            byte_count: u64::try_from(object.encoded_bytes().len()).map_err(|_| {
                Error::new(
                    ErrorKind::Overflow,
                    "canonical payload exceeds its supported size",
                )
            })?,
        })
    }
    fn into_object(self, bytes: Vec<u8>) -> Result<EncodedObject> {
        EncodedObject::from_encoding_parts(
            self.source_representation,
            self.axes,
            self.integer_bounds,
            &self.storage,
            bytes,
        )
    }
}
