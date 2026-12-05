//! Tensor ownership and view capabilities share one checked numerical owner.
mod consuming;
mod definition;
mod operations;
mod views;
use super::Storage;
use crate::domain::{Axis, ResolvedSelection, Selection};
use crate::preparation::value::{NativeSnapshot, ObjectMetadata, ResidentValue};
use crate::{Error, ErrorKind, Result};
pub use definition::{ReadyTensorView, ReadyTensorViewMut, TensorObservation, TensorState};
use staged_compute::{Instance, KernelContext};
use std::{
    marker::PhantomData,
    sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard},
};
