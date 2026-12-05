#![allow(dead_code)]
trait Representation {}
impl Representation for f32 {}
struct Initializer;
impl<R: Representation> From<R> for Initializer { fn from(_:R)->Self { Self } }
impl<R: Representation> From<Vec<R>> for Initializer { fn from(_:Vec<R>)->Self { Self } }
fn main() { let _:Initializer=1_f32.into(); let _:Initializer=vec![1_f32].into(); }
