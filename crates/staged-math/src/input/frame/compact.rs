//! Schema-three stores exact canonical payloads without materializing implicit zeros.
use super::*;
use crate::{
    object::{PackedLayout, Storage},
    preparation::value::{NativeSnapshot, ObjectMetadata},
};

/// Stable names belong to the wire schema, independently of human diagnostic names.
fn code(storage: Storage) -> Result<&'static str> {
    match storage {
        Storage::Diagonal => Ok("diagonal"),
        Storage::UpperTriangular => Ok("upper_triangular"),
        Storage::StrictUpperTriangular => Ok("strict_upper_triangular"),
        Storage::LowerTriangular => Ok("lower_triangular"),
        Storage::StrictLowerTriangular => Ok("strict_lower_triangular"),
        Storage::Symmetric => Ok("symmetric"),
        Storage::Antisymmetric => Ok("antisymmetric"),
        _ => Err(Error::new(
            ErrorKind::Domain,
            "compact encoding requires compact matrix storage",
        )),
    }
}
/// Reject unknown structure meanings before numerical decoding.
pub(super) fn storage(name: &str) -> Result<Storage> {
    match name {
        "diagonal" => Ok(Storage::Diagonal),
        "upper_triangular" => Ok(Storage::UpperTriangular),
        "strict_upper_triangular" => Ok(Storage::StrictUpperTriangular),
        "lower_triangular" => Ok(Storage::LowerTriangular),
        "strict_lower_triangular" => Ok(Storage::StrictLowerTriangular),
        "symmetric" => Ok(Storage::Symmetric),
        "antisymmetric" => Ok(Storage::Antisymmetric),
        _ => Err(Error::new(
            ErrorKind::Unsupported,
            format!("unknown encoded compact structure {name:?}"),
        )),
    }
}
impl EncodedObject {
    /// Validates canonical byte cardinality, structure and labels without decoding numerical data.
    pub fn from_compact_parts(
        storage: Storage,
        source_representation: SourceRepresentation,
        byte_order: ByteOrder,
        axes: impl IntoIterator<Item = Axis>,
        integer_bounds: Option<IntegerBounds>,
        bytes: impl Into<Arc<[u8]>>,
    ) -> Result<Self> {
        Self::validated_parts(
            FrameFormat {
                schema_version: COMPACT_ENCODED_OBJECT_SCHEMA_VERSION,
                sparse: false,
                compact: Some(code(storage)?.into()),
            },
            source_representation,
            byte_order,
            axes,
            integer_bounds,
            bytes,
        )
    }
    /// Reports the recorded compact format, if this source uses schema three.
    pub fn compact_storage(&self) -> Option<Storage> {
        self.format
            .compact
            .as_deref()
            .map(|name| storage(name).expect("validated compact source"))
    }
}
/// Writes selected logical canonical entries only after confirming the selected structure.
pub(super) fn encode<R: EncodedRepresentation>(
    values: &NativeSnapshot,
    metadata: &ObjectMetadata,
    order: ByteOrder,
) -> Result<EncodedObject> {
    let support = PackedLayout::new(metadata.storage, &metadata.axes)?;
    let mut bytes = Vec::new();
    let byte_count = support
        .stored_len()
        .checked_mul(R::ELEMENT_BYTES)
        .ok_or_else(|| Error::new(ErrorKind::Overflow, "compact output byte count overflow"))?;
    bytes.try_reserve_exact(byte_count).map_err(|error| {
        Error::new(
            ErrorKind::Execution,
            format!("compact encoding allocation failed: {error}"),
        )
    })?;
    bytes.resize(byte_count, 0);
    // Reflection is a value invariant, independently of whether this observation
    // came from a full owner or a selected/permuted alias.
    if metadata.storage.is_reflected() {
        for position in support.positions() {
            let value = values.native_value_at::<R>(position)?;
            let transposed = support.transpose_position(position);
            if transposed != position {
                let expected = if metadata.storage == Storage::Antisymmetric {
                    value.storage_inverse()?
                } else {
                    value
                };
                if !values
                    .native_value_at::<R>(transposed)?
                    .same_storage_value(expected)
                {
                    return Err(Error::new(
                        ErrorKind::Domain,
                        "observation does not satisfy its recorded reflected structure",
                    ));
                }
            }
        }
    }
    if let Some((entries, _)) = values.indexed_entries::<R>()? {
        for (position, value) in entries {
            if support.address(*position).is_none()
                && support.reflected_position(*position).is_none()
                && !value.is_storage_default()
            {
                return Err(Error::new(
                    ErrorKind::Domain,
                    "selected or permuted values violate the encoded compact structure; explicitly clone into a compatible storage format",
                ));
            }
        }
        let mut cursor = 0;
        for (position, output) in support
            .positions()
            .zip(bytes.chunks_exact_mut(R::ELEMENT_BYTES))
        {
            while cursor < entries.len() && entries[cursor].0 < position {
                cursor += 1;
            }
            let value = if cursor < entries.len() && entries[cursor].0 == position {
                entries[cursor].1
            } else {
                R::storage_default()
            };
            value.encode_element(order, output)?;
        }
    } else {
        let dense = values.native_values::<R>()?;
        for (position, value) in dense.iter().copied().enumerate() {
            if support.address(position).is_none()
                && support.reflected_position(position).is_none()
                && !value.is_storage_default()
            {
                return Err(Error::new(
                    ErrorKind::Domain,
                    "observation violates encoded compact support",
                ));
            }
        }
        for (position, output) in support
            .positions()
            .zip(bytes.chunks_exact_mut(R::ELEMENT_BYTES))
        {
            dense[position].encode_element(order, output)?;
        }
    }
    EncodedObject::from_compact_parts(
        metadata.storage,
        SourceRepresentation::of::<R>()?,
        order,
        metadata.axes.iter().cloned(),
        metadata.integer_bounds,
        bytes,
    )
}
