//! Topology persistence validates axes/flags and never encodes cached native ordinals.
use super::CartesianLattice;
use crate::{Error, ErrorKind, Result, domain::Axis};
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Wire {
    schema_version: u32,
    axes: Vec<Axis>,
    periodic: Vec<bool>,
}
impl From<CartesianLattice> for Wire {
    fn from(value: CartesianLattice) -> Self {
        Self {
            schema_version: 1,
            axes: value.axes().to_vec(),
            periodic: value.periodic_axes().to_vec(),
        }
    }
}
impl TryFrom<Wire> for CartesianLattice {
    type Error = Error;
    fn try_from(wire: Wire) -> Result<Self> {
        if wire.schema_version != 1 {
            return Err(Error::new(
                ErrorKind::Domain,
                "unsupported Cartesian topology schema version",
            ));
        }
        Self::declare(wire.axes, wire.periodic)
    }
}
