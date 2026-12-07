//! Only mathematical owners and access capabilities participate in operation description.
/// Private source capability prevents blanket extension methods from shadowing native APIs.
#[doc(hidden)]
pub trait Source {}
impl<T: Source + ?Sized> Source for &T {}
impl<T: Source + ?Sized> Source for &mut T {}

/// A supported receiver/operation family; concrete arguments and destinations are checked by completion.
#[doc(hidden)]
pub trait Supports<Meaning>: Source {}
