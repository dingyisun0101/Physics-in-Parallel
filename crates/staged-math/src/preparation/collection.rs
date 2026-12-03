//! Collection ownership, placement and read-only derivation have separate private scopes.
mod owner;
pub(crate) use owner::{
    CollectionBindings, PreparedCollection, ResidentObjects, RootObservation, observe_root,
    prepare_collection,
};
#[cfg(feature = "structures")]
mod derivation;
mod hybrid;
use super::{
    collector::{CapturedObject, ObjectIdentity},
    graph,
    plan::{BindingReport, execution_error},
    value::{NativeObservation, ObjectMetadata, ResidentValue},
};
use crate::{Error, ErrorKind, Result};
#[cfg(all(feature = "structures", feature = "serde"))]
pub(crate) use derivation::observe_roots;
#[cfg(feature = "structures")]
pub(crate) use derivation::{convert_roots, derive_roots};
use staged_compute::{
    Definition, ExecutionContext, Input, Instance, KernelContext, Observation, Prepared, Value,
};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};
