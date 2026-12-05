trait Recipe {}
impl Recipe for u8 {}
impl Recipe for u16 {}
fn materialize(_: Option<impl Recipe>) {}
fn main() { materialize(None); }
