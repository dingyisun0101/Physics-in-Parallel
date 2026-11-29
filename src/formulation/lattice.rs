//! A lattice expression contains a field and geometry, never an execution kernel.
use super::{Expression, Field};
use crate::space::SquareLatticeGeometry;

/// A mathematical lattice Laplacian. Preparation binds its spacing and precision.
#[derive(Clone, Debug)]
pub struct Laplacian {
    pub(super) field: Field,
    pub(super) geometry: SquareLatticeGeometry,
}

/// Forms a scalar lattice Laplacian without choosing real precision.
pub fn laplacian(field: Field, geometry: &SquareLatticeGeometry) -> Expression<Laplacian> {
    Expression(Laplacian {
        field,
        geometry: geometry.clone(),
    })
}
