struct Scalar;
fn materialize(_: Option<Scalar>) {}
fn main() { materialize(None); materialize(Some(Scalar)); }
