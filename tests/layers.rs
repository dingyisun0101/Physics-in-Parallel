//! Public layers compose independently of mathematical model preparation.
#[test]
fn scalar_only_uses_one_contract_across_representations() {
    use physics_in_parallel::math::scalar::{Complex, Number, Scalar};
    fn square<T: Scalar>(x: T) -> T {
        x * x
    }
    macro_rules! integers {
        ($($ty:ty),*) => {$(assert_eq!(square(3 as $ty), 9 as $ty);)*};
    }
    integers!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
    assert_eq!(square(0.5_f32), 0.25);
    assert_eq!(square(0.5_f64), 0.25);
    assert_eq!(square(Complex::new(1.0_f32, 1.0)), Complex::new(0.0, 2.0));
    assert_eq!(square(Complex::new(1.0_f64, 1.0)), Complex::new(0.0, 2.0));
    assert_eq!(
        Number::from(u128::MAX).try_cast::<u128>().unwrap(),
        u128::MAX
    );
    assert!(Number::from(256).try_cast::<u8>().is_err());
}

#[test]
fn direct_containers_rng_geometry_and_dynamics_need_no_model() {
    use physics_in_parallel::math::{Backend, Tensor};
    use physics_in_parallel::models::{ExplicitEuler, Integrator, create_template};
    use physics_in_parallel::rng::{IndexedRng, ResolvedRng, RngMethod, domain};
    use physics_in_parallel::space::SquareLatticeGeometry;

    let a = Tensor::from_values(&[3], Backend::Dense, vec![1_i16, 2, 3]).unwrap();
    let mut out = Tensor::zeros(&[3], Backend::Dense).unwrap();
    a.add_into(&a, &mut out).unwrap();
    assert_eq!(out.values().collect::<Vec<_>>(), [2, 4, 6]);

    let rng = IndexedRng::new(ResolvedRng::new(17, RngMethod::IndexedSplitMix64)).unwrap();
    let sample = rng.unit_f64(1, domain("pip.tests.layers.v1"), 2, 3, 0);
    assert!((0.0..1.0).contains(&sample));

    let geometry = SquareLatticeGeometry::periodic(&[3]).unwrap();
    let mut delta = [0.0; 3];
    geometry.laplacian(&[0.0, 1.0, 0.0], 1, &mut delta).unwrap();
    assert_eq!(delta, [1.0, -2.0, 1.0]);

    let mut particles = create_template(2, 3).unwrap();
    ExplicitEuler.apply(&mut particles, 0.01).unwrap();
}
