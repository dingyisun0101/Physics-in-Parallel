struct Scalar;
struct Source;
impl From<Scalar> for Source { fn from(_: Scalar) -> Self { Self } }
fn materialize(_: Option<Source>) {}
fn main() { materialize(Some(Scalar)); }
