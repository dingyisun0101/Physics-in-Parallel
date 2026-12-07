//! Repetitive type-level routing is shared; each layer retains its own numerical implementation.
/// Completes one supported ownership/argument/destination combination with no dynamic dispatch.
macro_rules! completion {
    ([$($generics:tt)*] ($source:ty, $meaning:ty, $arguments:ty, $workspace:ty) => $destination:ty;
     $output:ty; [$($bounds:tt)*]; |$this:ident, $destination_name:ident| $body:block) => {
        impl<$($generics)*> crate::destination::pending::Complete<$destination>
            for crate::destination::pending::PendingOperation<$source, $meaning, $arguments, $workspace>
            $($bounds)*
        {
            type Output = $output;
            #[inline]
            fn complete($this, $destination_name: $destination) -> Self::Output $body
        }
    };
}
pub(crate) use completion;
