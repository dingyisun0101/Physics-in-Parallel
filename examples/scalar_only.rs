//! Scalar arithmetic needs no tensor, model, preparation or thread pool.
use physics_in_parallel::math::scalar::{Complex, Number, Scalar};

fn square<T: Scalar>(value: T) -> T {
    value * value
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(square(3_i8), 9);
    assert_eq!(square(3_i128), 9);
    assert_eq!(square(0.5_f32), 0.25);
    assert_eq!(square(Complex::new(1.0, 1.0)), Complex::new(0.0, 2.0));

    // Retain an exact setup value when its eventual representation is unknown.
    let value = Number::from(123_u128);
    assert_eq!(value.try_cast::<u16>()?, 123);
    Ok(())
}
