//! Primitive-owned sequential CPU lowering; compute owns only admission/storage.
mod data;
mod kernel;
pub(super) use data::NativeData;
