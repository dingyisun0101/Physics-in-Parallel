//! Receiver-owned materialization, with shared alias identity and transactional publication.
use crate::{Error, ErrorKind, Result};
use std::sync::{
    Arc, Mutex, TryLockError,
    atomic::{AtomicBool, Ordering},
};

/// One numerical owner shared by aliases of a mathematical object.
///
/// Initialization runs outside the lock after reserving the transition. Failed
/// initialization restores the unmaterialized state. This holder adds no dispatch
/// inside a numerical kernel and never clones numerical buffers.
pub(crate) struct Materialization<T> {
    slot: Arc<Mutex<Slot<T>>>,
}

/// The intermediate state prevents duplicate or reentrant initialization.
enum Slot<T> {
    Unmaterialized,
    Materializing,
    Materialized {
        value: Box<T>,
        published: Arc<AtomicBool>,
    },
}

impl<T> Default for Materialization<T> {
    fn default() -> Self {
        Self {
            slot: Arc::new(Mutex::new(Slot::Unmaterialized)),
        }
    }
}
impl<T> Clone for Materialization<T> {
    fn clone(&self) -> Self {
        Self {
            slot: Arc::clone(&self.slot),
        }
    }
}
impl<T> std::fmt::Debug for Materialization<T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Materialization")
            .finish_non_exhaustive()
    }
}
impl<T> Materialization<T> {
    /// Reserves an alias identity before user callbacks or numerical allocation begin.
    pub(in crate::execution) fn reserve(&self) -> Result<Reservation<T>> {
        {
            let mut slot = self.slot.try_lock().map_err(access_error)?;
            match &*slot {
                Slot::Unmaterialized => *slot = Slot::Materializing,
                Slot::Materializing => {
                    return Err(Error::new(
                        ErrorKind::Execution,
                        "object materialization is already in progress",
                    ));
                }
                Slot::Materialized { .. } => {
                    return Err(Error::new(
                        ErrorKind::Execution,
                        "object is already materialized; create an independent instance to initialize again",
                    ));
                }
            }
        }
        Ok(Reservation {
            owner: self.clone(),
            published: false,
            publication: None,
        })
    }

    /// Rejects source/requirement changes after initialization starts.
    pub(crate) fn ensure_unmaterialized(&self) -> Result<()> {
        match &*self.slot.try_lock().map_err(access_error)? {
            Slot::Unmaterialized => Ok(()),
            _ => Err(Error::new(
                ErrorKind::Execution,
                "materialization has started; initialization and binding requirements cannot change",
            )),
        }
    }

    /// Borrows ready state for one observation without exposing a resident alias.
    pub(crate) fn with<R>(&self, action: impl FnOnce(&T) -> Result<R>) -> Result<R> {
        match &*self.slot.try_lock().map_err(access_error)? {
            Slot::Materialized { value, published } if published.load(Ordering::Acquire) => {
                action(value)
            }
            Slot::Materialized { .. } => Err(initializing()),
            Slot::Unmaterialized => Err(Error::new(
                ErrorKind::Execution,
                "object is not materialized; call materialize before observing or executing it",
            )),
            Slot::Materializing => Err(Error::new(
                ErrorKind::Execution,
                "object materialization has not finished",
            )),
        }
    }

    /// Exclusive numerical access remains confined to the existing execution owner.
    pub(crate) fn with_mut<R>(&self, action: impl FnOnce(&mut T) -> Result<R>) -> Result<R> {
        match &mut *self.slot.try_lock().map_err(access_error)? {
            Slot::Materialized { value, published } if published.load(Ordering::Acquire) => {
                action(value)
            }
            Slot::Materialized { .. } => Err(initializing()),
            Slot::Unmaterialized => Err(Error::new(
                ErrorKind::Execution,
                "object is not materialized; call materialize before observing or executing it",
            )),
            Slot::Materializing => Err(Error::new(
                ErrorKind::Execution,
                "object materialization has not finished",
            )),
        }
    }
}

/// Restores the transition if initialization fails or a user callback unwinds.
pub(in crate::execution) struct Reservation<T> {
    owner: Materialization<T>,
    published: bool,
    publication: Option<Arc<AtomicBool>>,
}
impl<T> Reservation<T> {
    /// Installs a provisional owner; dropping the uncommitted reservation rolls it back.
    pub(in crate::execution) fn store(&mut self, value: T) -> Result<()> {
        if self.publication.is_some() {
            return Err(Error::new(
                ErrorKind::Execution,
                "materialization reservation already contains a provisional owner",
            ));
        }
        let publication = Arc::new(AtomicBool::new(false));
        *self.owner.slot.lock().map_err(|_| poisoned())? = Slot::Materialized {
            value: Box::new(value),
            published: Arc::clone(&publication),
        };
        self.publication = Some(publication);
        Ok(())
    }
    /// Publication is infallible after every member of a batch has been installed.
    pub(in crate::execution) fn commit(&mut self) {
        if let Some(publication) = &self.publication {
            publication.store(true, Ordering::Release);
        }
        self.published = true;
    }
}
impl<T> Drop for Reservation<T> {
    fn drop(&mut self) {
        if !self.published {
            // Initialization never holds the slot lock, including user callbacks.
            if let Ok(mut slot) = self.owner.slot.lock() {
                *slot = Slot::Unmaterialized;
            }
        }
    }
}
fn poisoned() -> Error {
    Error::new(
        ErrorKind::Execution,
        "materialized object access was poisoned by an interrupted operation",
    )
}
fn initializing() -> Error {
    Error::new(
        ErrorKind::Execution,
        "the complete materialization transaction has not been published",
    )
}
fn access_error<T>(error: TryLockError<T>) -> Error {
    match error {
        TryLockError::Poisoned(_) => poisoned(),
        TryLockError::WouldBlock => Error::new(
            ErrorKind::Execution,
            "materialized object is already in use; concurrent or reentrant access requires synchronization",
        ),
    }
}

#[cfg(test)]
mod proofs {
    use super::*;
    #[test]
    fn provisional_owners_are_neither_observable_nor_executable() {
        let owner = Materialization::default();
        let mut reservation = owner.reserve().unwrap();
        reservation.store(11_u8).unwrap();
        assert!(owner.with(|value| Ok(*value)).is_err());
        assert!(
            owner
                .with_mut(|value| {
                    *value = 12;
                    Ok(())
                })
                .is_err()
        );
        reservation.commit();
        assert_eq!(owner.with(|value| Ok(*value)).unwrap(), 11);
    }
}
