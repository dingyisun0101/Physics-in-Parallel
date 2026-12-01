//! Object-boundary dispatch; each selected conversion loop has concrete widths.
use super::value::NativeSnapshot;
use crate::{
    Error, ErrorKind, Result,
    scalar::{ComplexValue, ExplicitConversion, Representation},
};
use std::any::Any;

/// Reuses the native scalar conversion matrix without an f64 or signed-integer hub.
pub(crate) fn convert<T: Representation>(
    source: &NativeSnapshot,
    representation: &str,
    exact: bool,
) -> Result<Vec<T>> {
    macro_rules! target { ($($target:ty),*) => {$(if std::any::TypeId::of::<T>() == std::any::TypeId::of::<$target>() {
        let converted = convert_to::<$target>(source, representation, exact)?;
        let erased: Box<dyn Any> = Box::new(converted);
        return erased.downcast::<Vec<T>>().map(|values| *values).map_err(|_| Error::new(ErrorKind::Representation, "internal conversion registry mismatch"));
    })*}; }
    target!(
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
        "unregistered conversion target",
    ))
}

/// Declares the complete closed native conversion matrix for one output width.
macro_rules! conversion_target {
    ($($source:ty),*) => {
        fn convert_to<T>(source: &NativeSnapshot, representation: &str, exact: bool) -> Result<Vec<T>>
        where T: Representation $(+ ExplicitConversion<$source>)*, $($source: ExplicitConversion<T>,)* {
            $(if representation == std::any::type_name::<$source>() {
                let entries = source.native_values::<$source>()?;
                let mut output = Vec::new();
                output.try_reserve_exact(entries.len()).map_err(|error| Error::new(ErrorKind::Execution, format!("conversion allocation failed: {error}")))?;
                for (entry, value) in entries.iter().enumerate() {
                    let converted = T::convert_explicitly(*value).map_err(|error| Error::new(error.kind(), format!("conversion at logical ordinal {}: {error}", entry + 1)))?;
                    if exact && <$source>::convert_explicitly(converted).ok() != Some(*value) {
                        return Err(Error::new(ErrorKind::Inexact, format!("exact conversion changes value at logical ordinal {}", entry + 1)));
                    }
                    output.push(converted);
                }
                return Ok(output);
            })*
            Err(Error::new(ErrorKind::Representation, "unregistered conversion source"))
        }
    };
}
conversion_target!(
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

/// Copies already observed native values while preserving their source dtype.
pub(crate) fn native_copy(
    source: &NativeSnapshot,
    representation: &str,
) -> Result<crate::initialization::NativeValues> {
    macro_rules! typed { ($($kind:ty),*) => {$(if representation == std::any::type_name::<$kind>() {
        return convert::<$kind>(source, representation, false).map(crate::initialization::NativeValues::new);
    })*}; }
    typed!(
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
        "unregistered copy representation",
    ))
}
