use super::*;
/// Stable source representation codes; platform integers record their actual encoded width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SourceRepresentation {
    /// Native i8 encoding with 1 bytes per element.
    I8,
    /// Native i16 encoding with 2 bytes per element.
    I16,
    /// Native i32 encoding with 4 bytes per element.
    I32,
    /// Native i64 encoding with 8 bytes per element.
    I64,
    /// Native i128 encoding with 16 bytes per element.
    I128,
    /// Native u8 encoding with 1 bytes per element.
    U8,
    /// Native u16 encoding with 2 bytes per element.
    U16,
    /// Native u32 encoding with 4 bytes per element.
    U32,
    /// Native u64 encoding with 8 bytes per element.
    U64,
    /// Native u128 encoding with 16 bytes per element.
    U128,
    /// Native f32 encoding with 4 bytes per element.
    F32,
    /// Native f64 encoding with 8 bytes per element.
    F64,
    /// Native `ComplexValue<f32>` encoding with 8 bytes per element.
    Complex32,
    /// Native `ComplexValue<f64>` encoding with 16 bytes per element.
    Complex64,
    /// Native bool encoding with 1 bytes per element.
    Boolean,
    /// A source signed pointer-width integer, whose encoded width must be recorded.
    Isize {
        /// Source bytes per element, independently of the current host.
        bytes: u8,
    },
    /// A source unsigned pointer-width integer, whose encoded width must be recorded.
    Usize {
        /// Source bytes per element, independently of the current host.
        bytes: u8,
    },
}
impl SourceRepresentation {
    /// Reports the mathematical source domain without decoding values.
    pub fn domain_name(self) -> &'static str {
        match self {
            Self::I8
            | Self::I16
            | Self::I32
            | Self::I64
            | Self::I128
            | Self::U8
            | Self::U16
            | Self::U32
            | Self::U64
            | Self::U128
            | Self::Isize { .. }
            | Self::Usize { .. } => "Integer",
            Self::F32 | Self::F64 => "Real",
            Self::Complex32 | Self::Complex64 => "Complex",
            Self::Boolean => "Boolean",
        }
    }
    /// Checks and reports encoded element width, including both complex components.
    pub fn element_bytes(self) -> Result<usize> {
        match self {
            Self::I8 => Ok(1),
            Self::I16 => Ok(2),
            Self::I32 => Ok(4),
            Self::I64 => Ok(8),
            Self::I128 => Ok(16),
            Self::U8 => Ok(1),
            Self::U16 => Ok(2),
            Self::U32 => Ok(4),
            Self::U64 => Ok(8),
            Self::U128 => Ok(16),
            Self::F32 => Ok(4),
            Self::F64 => Ok(8),
            Self::Complex32 => Ok(8),
            Self::Complex64 => Ok(16),
            Self::Boolean => Ok(1),
            Self::Isize { bytes } | Self::Usize { bytes } if matches!(bytes, 2 | 4 | 8) => {
                Ok(usize::from(bytes))
            }
            _ => Err(Error::new(
                ErrorKind::Representation,
                "unsupported recorded pointer-width integer size",
            )),
        }
    }
    /// Uses an equivalent fixed native width to validate portable integer bounds.
    pub(super) fn fixed_native_name(self) -> Result<&'static str> {
        match self {
            Self::I8 => Ok(std::any::type_name::<i8>()),
            Self::I16 => Ok(std::any::type_name::<i16>()),
            Self::I32 => Ok(std::any::type_name::<i32>()),
            Self::I64 => Ok(std::any::type_name::<i64>()),
            Self::I128 => Ok(std::any::type_name::<i128>()),
            Self::U8 => Ok(std::any::type_name::<u8>()),
            Self::U16 => Ok(std::any::type_name::<u16>()),
            Self::U32 => Ok(std::any::type_name::<u32>()),
            Self::U64 => Ok(std::any::type_name::<u64>()),
            Self::U128 => Ok(std::any::type_name::<u128>()),
            Self::F32 => Ok(std::any::type_name::<f32>()),
            Self::F64 => Ok(std::any::type_name::<f64>()),
            Self::Complex32 => Ok(std::any::type_name::<ComplexValue<f32>>()),
            Self::Complex64 => Ok(std::any::type_name::<ComplexValue<f64>>()),
            Self::Boolean => Ok(std::any::type_name::<bool>()),
            Self::Isize { bytes: 2 } => Ok("i16"),
            Self::Isize { bytes: 4 } => Ok("i32"),
            Self::Isize { bytes: 8 } => Ok("i64"),
            Self::Usize { bytes: 2 } => Ok("u16"),
            Self::Usize { bytes: 4 } => Ok("u32"),
            Self::Usize { bytes: 8 } => Ok("u64"),
            _ => Err(Error::new(
                ErrorKind::Representation,
                "unsupported pointer-width integer encoding",
            )),
        }
    }
    /// Records concrete native source identity once at encoding time.
    pub(super) fn of<R: Representation>() -> Result<Self> {
        if std::any::TypeId::of::<R>() == std::any::TypeId::of::<i8>() {
            return Ok(Self::I8);
        }
        if std::any::TypeId::of::<R>() == std::any::TypeId::of::<i16>() {
            return Ok(Self::I16);
        }
        if std::any::TypeId::of::<R>() == std::any::TypeId::of::<i32>() {
            return Ok(Self::I32);
        }
        if std::any::TypeId::of::<R>() == std::any::TypeId::of::<i64>() {
            return Ok(Self::I64);
        }
        if std::any::TypeId::of::<R>() == std::any::TypeId::of::<i128>() {
            return Ok(Self::I128);
        }
        if std::any::TypeId::of::<R>() == std::any::TypeId::of::<u8>() {
            return Ok(Self::U8);
        }
        if std::any::TypeId::of::<R>() == std::any::TypeId::of::<u16>() {
            return Ok(Self::U16);
        }
        if std::any::TypeId::of::<R>() == std::any::TypeId::of::<u32>() {
            return Ok(Self::U32);
        }
        if std::any::TypeId::of::<R>() == std::any::TypeId::of::<u64>() {
            return Ok(Self::U64);
        }
        if std::any::TypeId::of::<R>() == std::any::TypeId::of::<u128>() {
            return Ok(Self::U128);
        }
        if std::any::TypeId::of::<R>() == std::any::TypeId::of::<f32>() {
            return Ok(Self::F32);
        }
        if std::any::TypeId::of::<R>() == std::any::TypeId::of::<f64>() {
            return Ok(Self::F64);
        }
        if std::any::TypeId::of::<R>() == std::any::TypeId::of::<ComplexValue<f32>>() {
            return Ok(Self::Complex32);
        }
        if std::any::TypeId::of::<R>() == std::any::TypeId::of::<ComplexValue<f64>>() {
            return Ok(Self::Complex64);
        }
        if std::any::TypeId::of::<R>() == std::any::TypeId::of::<bool>() {
            return Ok(Self::Boolean);
        }
        if std::any::TypeId::of::<R>() == std::any::TypeId::of::<isize>() {
            return Ok(Self::Isize {
                bytes: size_of::<isize>() as u8,
            });
        }
        if std::any::TypeId::of::<R>() == std::any::TypeId::of::<usize>() {
            return Ok(Self::Usize {
                bytes: size_of::<usize>() as u8,
            });
        }
        Err(Error::new(
            ErrorKind::Representation,
            "unregistered encoded source representation",
        ))
    }
    pub(super) fn source(
        self,
        bytes: Arc<[u8]>,
        order: ByteOrder,
        portable_conversion: bool,
    ) -> Result<crate::initialization::NativeValues> {
        fn typed<R: EncodedRepresentation>(
            bytes: Arc<[u8]>,
            order: ByteOrder,
        ) -> Result<crate::initialization::NativeValues> {
            let input = encoded_values::<R>(bytes, order)?;
            Ok(crate::initialization::NativeValues::deferred::<R>(
                input.len(),
                move || input.decode(),
            ))
        }
        match self {
            Self::I8 => typed::<i8>(bytes, order),
            Self::I16 => typed::<i16>(bytes, order),
            Self::I32 => typed::<i32>(bytes, order),
            Self::I64 => typed::<i64>(bytes, order),
            Self::I128 => typed::<i128>(bytes, order),
            Self::U8 => typed::<u8>(bytes, order),
            Self::U16 => typed::<u16>(bytes, order),
            Self::U32 => typed::<u32>(bytes, order),
            Self::U64 => typed::<u64>(bytes, order),
            Self::U128 => typed::<u128>(bytes, order),
            Self::F32 => typed::<f32>(bytes, order),
            Self::F64 => typed::<f64>(bytes, order),
            Self::Complex32 => typed::<ComplexValue<f32>>(bytes, order),
            Self::Complex64 => typed::<ComplexValue<f64>>(bytes, order),
            Self::Boolean => typed::<bool>(bytes, order),
            Self::Isize { bytes: width } | Self::Usize { bytes: width } => {
                let signed = matches!(self, Self::Isize { .. });
                if portable_conversion {
                    return match (signed, width) {
                        (true, 2) => typed::<i16>(bytes, order),
                        (true, 4) => typed::<i32>(bytes, order),
                        (true, 8) => typed::<i64>(bytes, order),
                        (false, 2) => typed::<u16>(bytes, order),
                        (false, 4) => typed::<u32>(bytes, order),
                        (false, 8) => typed::<u64>(bytes, order),
                        _ => Err(Error::new(
                            ErrorKind::Representation,
                            "unsupported pointer-width source",
                        )),
                    };
                }
                if usize::from(width) != size_of::<usize>() {
                    return Err(Error::new(
                        ErrorKind::Representation,
                        "saved pointer-width integer differs from this host; request an explicit conversion",
                    ));
                }
                if signed {
                    typed::<isize>(bytes, order)
                } else {
                    typed::<usize>(bytes, order)
                }
            }
        }
    }
    #[cfg(feature = "sparse")]
    pub(super) fn sparse_definition<D: Domain>(
        self,
        bytes: Arc<[u8]>,
        order: ByteOrder,
        axes: Arc<[Axis]>,
        portable_conversion: bool,
    ) -> Result<crate::object::ObjectDefinition<D>> {
        fn typed<R: EncodedRepresentation, D: Domain>(
            bytes: Arc<[u8]>,
            order: ByteOrder,
            axes: Arc<[Axis]>,
        ) -> Result<crate::object::ObjectDefinition<D>> {
            let mut definition = crate::object::ObjectDefinition::primitive(
                axes,
                vec![],
                crate::preparation::IndexedEncoded::<R>::new(bytes, order),
            )?;
            // The public frame contract already checked its mathematical domain.
            definition.representation = Some(std::any::type_name::<R>());
            Ok(definition)
        }
        match self {
            Self::I8 => typed::<i8, D>(bytes, order, axes),
            Self::I16 => typed::<i16, D>(bytes, order, axes),
            Self::I32 => typed::<i32, D>(bytes, order, axes),
            Self::I64 => typed::<i64, D>(bytes, order, axes),
            Self::I128 => typed::<i128, D>(bytes, order, axes),
            Self::U8 => typed::<u8, D>(bytes, order, axes),
            Self::U16 => typed::<u16, D>(bytes, order, axes),
            Self::U32 => typed::<u32, D>(bytes, order, axes),
            Self::U64 => typed::<u64, D>(bytes, order, axes),
            Self::U128 => typed::<u128, D>(bytes, order, axes),
            Self::F32 => typed::<f32, D>(bytes, order, axes),
            Self::F64 => typed::<f64, D>(bytes, order, axes),
            Self::Complex32 => typed::<ComplexValue<f32>, D>(bytes, order, axes),
            Self::Complex64 => typed::<ComplexValue<f64>, D>(bytes, order, axes),
            Self::Boolean => typed::<bool, D>(bytes, order, axes),
            Self::Isize { bytes: width } | Self::Usize { bytes: width } => {
                let signed = matches!(self, Self::Isize { .. });
                if portable_conversion {
                    return match (signed, width) {
                        (true, 2) => typed::<i16, D>(bytes, order, axes),
                        (true, 4) => typed::<i32, D>(bytes, order, axes),
                        (true, 8) => typed::<i64, D>(bytes, order, axes),
                        (false, 2) => typed::<u16, D>(bytes, order, axes),
                        (false, 4) => typed::<u32, D>(bytes, order, axes),
                        (false, 8) => typed::<u64, D>(bytes, order, axes),
                        _ => Err(Error::new(
                            ErrorKind::Representation,
                            "unsupported pointer-width source",
                        )),
                    };
                }
                if usize::from(width) != size_of::<usize>() {
                    return Err(Error::new(
                        ErrorKind::Representation,
                        "saved pointer-width integer differs from this host; request an explicit conversion",
                    ));
                }
                if signed {
                    typed::<isize, D>(bytes, order, axes)
                } else {
                    typed::<usize, D>(bytes, order, axes)
                }
            }
        }
    }
}
