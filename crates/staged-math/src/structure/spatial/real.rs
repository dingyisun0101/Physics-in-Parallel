//! Closed native geometry arithmetic avoids a binary64 hub for point values.
use crate::scalar::{Representation, ScalarArithmetic};
/// Registered real coordinate representation for spatial indexing, currently f32/f64.
#[allow(
    private_bounds,
    reason = "spatial arithmetic is a closed native precision protocol"
)]
pub trait SpatialReal:
    Representation<Domain = crate::domain::Real>
    + ScalarArithmetic
    + num_traits::Num
    + num_traits::NumCast
    + PartialOrd
    + sealed::Coordinate
{
}
mod sealed {
    pub(in crate::structure::spatial) trait Coordinate:
        Sized
    {
        fn spatial_finite(self) -> bool;
        fn spatial_ceiling(self) -> Self;
        fn spatial_floor(self) -> Self;
        fn spatial_clamp(self, minimum: Self, maximum: Self) -> Self;
        fn spatial_min(self, right: Self) -> Self;
        fn spatial_constant(value: f64) -> Self;
        fn spatial_diagnostic(self) -> f64;
        fn spatial_epsilon() -> Self;
    }
    macro_rules! real {($($native:ty),*)=>{$(
        impl Coordinate for $native {
            fn spatial_finite(self)->bool{self.is_finite()}
            fn spatial_ceiling(self)->Self{self.ceil()}
            fn spatial_floor(self)->Self{self.floor()}
            fn spatial_clamp(self,minimum:Self,maximum:Self)->Self{self.clamp(minimum,maximum)}
            fn spatial_min(self,right:Self)->Self{self.min(right)}
            fn spatial_constant(value:f64)->Self{value as Self}
            fn spatial_diagnostic(self)->f64{f64::from(self)}
            fn spatial_epsilon()->Self{Self::EPSILON}
        }
        impl super::SpatialReal for $native {}
    )*};}
    real!(f32, f64);
}
