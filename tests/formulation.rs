//! Independent numerical and domain checks for representation binding.

use physics_in_parallel::formulation::laplacian;
use physics_in_parallel::formulation::{
    Domain, Field, Formulation, Model, ModelError, Prepared, Representation, number,
};
use physics_in_parallel::math::Tensor;
use physics_in_parallel::space::{BoundaryCondition, SquareLatticeGeometry};

fn model_factory() -> Result<(impl Formulation, Field), ModelError> {
    let mut model = Model::new();
    let x = model.field("x", &[3], [1.0, 2.0, 3.0])?;
    Ok((model.evolve(x, 2 * x + 1), x))
}

struct Driver<S: Prepared> {
    run: S,
}
impl<S: Prepared> Driver<S> {
    fn advance(&mut self) {
        self.run.advance(3);
    }
    fn field<D: Domain>(&self, field: Field<D>) -> &Tensor<D::Element<S::Representation>> {
        self.run.field(field).unwrap()
    }
}

#[test]
fn factories_and_application_owners_use_only_public_contracts() {
    let (model, x) = model_factory().unwrap();
    let mut double = Driver {
        run: model.clone().prepare_with(Representation::F64).unwrap(),
    };
    let mut single = Driver {
        run: model.prepare_with(Representation::F32).unwrap(),
    };
    double.advance();
    single.advance();
    let _: &Tensor<f64> = double.field(x);
    let _: &Tensor<f32> = single.field(x);
    assert_eq!(double.field(x).get(&[0]).unwrap(), 15.0);
    assert_eq!(single.field(x).get(&[2]).unwrap(), 31.0_f32);
}

#[test]
fn one_formulation_selects_precision_only_when_prepared() {
    let mut model = Model::new();
    let x = model.field("x", &[3], [1.0, -2.0, 0.25]).unwrap();
    let velocity = model.field("velocity", &[3], [0.125, 0.5, -1.0]).unwrap();
    let model = model.evolve(x, x + number(0.01) * velocity);
    let mut double = model.clone().prepare_with(Representation::F64).unwrap();
    let mut single = model.prepare_with(Representation::F32).unwrap();
    double.advance(100);
    single.advance(100);
    let double_values: &Tensor<f64> = double.field(x).unwrap();
    let single_values: &Tensor<f32> = single.field(x).unwrap();
    for index in 0..3 {
        let mut expected64 = [1.0_f64, -2.0, 0.25][index];
        let mut expected32 = [1.0_f32, -2.0, 0.25][index];
        for _ in 0..100 {
            expected64 += 0.01 * [0.125_f64, 0.5, -1.0][index];
            expected32 += 0.01_f32 * [0.125_f32, 0.5, -1.0][index];
        }
        assert_eq!(
            double_values.get(&[index]).unwrap().to_bits(),
            expected64.to_bits()
        );
        assert_eq!(
            single_values.get(&[index]).unwrap().to_bits(),
            expected32.to_bits()
        );
    }
    assert_eq!(single.steps(), 100);
}

#[test]
fn coupled_assignments_are_simultaneous() {
    let mut model = Model::new();
    let x = model.field("x", &[1], [1.0]).unwrap();
    let y = model.field("y", &[1], [2.0]).unwrap();
    let mut prepared = model.evolve(x, y).evolve(y, x).prepare().unwrap();
    prepared.advance(1);
    assert_eq!(prepared.field(x).unwrap().get(&[0]).unwrap(), 2.0);
    assert_eq!(prepared.field(y).unwrap().get(&[0]).unwrap(), 1.0);
}

#[test]
fn integer_widths_preserve_exact_values() {
    macro_rules! signed {
        ($($ty:ty),* $(,)?) => {$({
            let mut model = Model::new();
            let x = model.integers("x", &[2], [<$ty>::MIN, <$ty>::MAX - 1]).unwrap();
            let mut prepared = model.evolve(x, x + 1).prepare_with(Representation::F64.with_integer::<$ty>()).unwrap();
            prepared.advance(1);
            let values: &Tensor<$ty> = prepared.field(x).unwrap();
            assert_eq!(values.get(&[0]).unwrap(), <$ty>::MIN + 1);
            assert_eq!(values.get(&[1]).unwrap(), <$ty>::MAX);
        })*};
    }
    macro_rules! unsigned {
        ($($ty:ty),* $(,)?) => {$({
            let mut model = Model::new();
            let x = model.counts("x", &[2], [0, <$ty>::MAX - 1]).unwrap();
            let mut prepared = model.evolve(x, x + 1).prepare_with(Representation::F64.with_count::<$ty>()).unwrap();
            prepared.advance(1);
            let values: &Tensor<$ty> = prepared.field(x).unwrap();
            assert_eq!(values.get(&[0]).unwrap(), 1);
            assert_eq!(values.get(&[1]).unwrap(), <$ty>::MAX);
        })*};
    }
    signed!(i8, i16, i32, i64, i128, isize);
    unsigned!(u8, u16, u32, u64, u128, usize);
}

#[test]
fn invalid_domains_and_unrepresentable_profiles_are_rejected() {
    let mut model = Model::new();
    assert!(matches!(
        model.integers("fraction", &[1], [0.5]),
        Err(ModelError::InvalidDomain("integer"))
    ));
    assert!(matches!(
        model.counts("negative", &[1], [-1]),
        Err(ModelError::InvalidDomain("count"))
    ));
    model.integers("wide", &[1], [128]).unwrap();
    assert!(matches!(
        model.prepare_with(Representation::F32.with_integer::<i8>()),
        Err(ModelError::Cast(_))
    ));
}

#[test]
fn invalid_field_composition_fails_before_execution() {
    let mut model = Model::new();
    let x = model.field("x", &[1], [1]).unwrap();
    let y = model.field("y", &[2], [2, 3]).unwrap();
    assert!(matches!(
        model.clone().evolve(x, y).prepare(),
        Err(ModelError::ExpressionShape { .. })
    ));
    assert!(matches!(
        model.clone().evolve(x, x).evolve(x, x).prepare(),
        Err(ModelError::DuplicateWrite)
    ));
    let mut other = Model::new();
    let foreign = other.field("x", &[1], [1]).unwrap();
    assert!(matches!(
        model.evolve(x, foreign).prepare(),
        Err(ModelError::ForeignField)
    ));
}

#[test]
fn cloned_models_share_existing_handles_but_not_new_field_identities() {
    let mut first = Model::new();
    let shared = first.field("shared", &[1], [1]).unwrap();
    let mut second = first.clone();
    let a = first.field("a", &[1], [2]).unwrap();
    let b = second.field("b", &[1], [3]).unwrap();
    assert!(matches!(
        first.clone().evolve(a, b).prepare(),
        Err(ModelError::ForeignField)
    ));
    assert!(matches!(
        first.clone().evolve(b, a).prepare(),
        Err(ModelError::ForeignField)
    ));
    let prepared = first.prepare().unwrap();
    assert_eq!(prepared.field(shared).unwrap().get(&[0]).unwrap(), 1.0);
    assert!(matches!(prepared.field(b), Err(ModelError::ForeignField)));
    assert_eq!(
        second
            .prepare()
            .unwrap()
            .field(shared)
            .unwrap()
            .get(&[0])
            .unwrap(),
        1.0
    );
}

#[test]
fn complex_components_follow_the_selected_real_profile() {
    use physics_in_parallel::math::Complex;
    let initial = [Complex::new(1.25, -0.75), Complex::new(-0.125, 0.5)];
    let multiplier = Complex::new(0.875, 0.125);
    let mut model = Model::new();
    let z = model.complex("wave", &[2], initial).unwrap();
    let model = model.evolve(z, z * number(multiplier) + 0.125);
    let mut double = model.clone().prepare_with(Representation::F64).unwrap();
    let mut single = model.prepare_with(Representation::F32).unwrap();
    let mut expected64 = initial;
    let mut expected32 = initial.map(|v| Complex::new(v.re as f32, v.im as f32));
    for _ in 0..30 {
        for v in &mut expected64 {
            *v = *v * multiplier + Complex::new(0.125, 0.0);
        }
        for v in &mut expected32 {
            *v = *v * Complex::new(0.875_f32, 0.125) + Complex::new(0.125, 0.0);
        }
    }
    double.advance(30);
    single.advance(30);
    assert_eq!(
        double.field(z).unwrap().values().collect::<Vec<_>>(),
        expected64
    );
    let actual: &Tensor<Complex<f32>> = single.field(z).unwrap();
    assert_eq!(actual.values().collect::<Vec<_>>(), expected32);
}

#[test]
fn binary_bulk_paths_preserve_bits_and_scalar_tails_in_both_pools() {
    for workers in [1, 4] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                macro_rules! check {
                    ($profile:expr, $ty:ty) => {{
                        let a: Vec<$ty> = (0..100_003).map(|i| (i % 101) as $ty - 50.0).collect();
                        let b: Vec<$ty> = (0..100_003).map(|i| (i % 37) as $ty + 0.125).collect();
                        let mut model = Model::new();
                        let x = model.field("a", &[a.len()], &a).unwrap();
                        let y = model.field("b", &[b.len()], &b).unwrap();
                        let mut prepared = model.evolve(x, x / y).prepare_with($profile).unwrap();
                        prepared.advance(1);
                        for ((actual, a), b) in prepared.field(x).unwrap().values().zip(a).zip(b) {
                            assert_eq!(actual.to_bits(), (a / b).to_bits());
                        }
                    }};
                }
                check!(Representation::F64, f64);
                check!(Representation::F32, f32);
            });
    }
}

#[test]
fn prepared_diffusion_matches_existing_f64_kernel_and_independent_f32_arithmetic() {
    for boundary in [
        BoundaryCondition::Periodic,
        BoundaryCondition::Reflective,
        BoundaryCondition::Neumann,
    ] {
        for shape in [&[7, 5][..], &[1, 5][..], &[9][..]] {
            let geometry =
                SquareLatticeGeometry::new(shape, boundary, Some(&vec![0.75; shape.len()]))
                    .unwrap();
            let initial: Vec<f64> = (0..geometry.num_sites())
                .map(|i| ((i * 17 % 31) as f64 - 15.0) / 19.0)
                .collect();
            let mut model = Model::new();
            let u = model.field("u", shape, initial.clone()).unwrap();
            let model = model.evolve(u, u + number(0.01) * laplacian(u, &geometry));
            let mut double = model.clone().prepare_with(Representation::F64).unwrap();
            let mut single = model.prepare_with(Representation::F32).unwrap();
            let mut expected64 = initial.clone();
            let mut scratch = vec![0.0; initial.len()];
            let mut expected32: Vec<f32> = initial.iter().map(|&v| v as f32).collect();
            for step in 0..30 {
                geometry.laplacian(&expected64, 1, &mut scratch).unwrap();
                for (value, &delta) in expected64.iter_mut().zip(&scratch) {
                    *value += 0.01 * delta;
                }
                let previous = expected32.clone();
                for (site, value) in expected32.iter_mut().enumerate() {
                    let mut delta = 0.0_f32;
                    for axis in 0..shape.len() {
                        let plus = geometry.neighbor(site as isize, axis, 1).unwrap();
                        let minus = geometry.neighbor(site as isize, axis, -1).unwrap();
                        delta += (previous[plus] + previous[minus] - 2.0_f32 * previous[site])
                            * (1.0_f32 / (0.75_f32 * 0.75_f32));
                    }
                    *value = previous[site] + 0.01_f32 * delta;
                }
                double.advance(1);
                single.advance(1);
                for index in 0..initial.len() {
                    let actual64 = double.field(u).unwrap().values().nth(index).unwrap();
                    let actual32 = single.field(u).unwrap().values().nth(index).unwrap();
                    assert_eq!(
                        actual64.to_bits(),
                        expected64[index].to_bits(),
                        "f64 step={step} site={index}"
                    );
                    assert_eq!(
                        actual32.to_bits(),
                        expected32[index].to_bits(),
                        "f32 step={step} site={index}"
                    );
                }
            }
        }
    }
}

#[test]
fn nested_pointwise_and_multiple_stencils_preserve_order_and_simultaneous_reads() {
    // Crosses the parallel threshold and splits chunks inside lattice rows.
    let shape = [129, 127];
    let geometry =
        SquareLatticeGeometry::new(&shape, BoundaryCondition::Periodic, Some(&[0.75, 1.25]))
            .unwrap();
    for workers in [1, 4] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                macro_rules! check {
                    ($profile:expr, $ty:ty) => {{
                        let mut u_values: Vec<$ty> = (0..geometry.num_sites())
                            .map(|i| (i % 31) as $ty / 37.0)
                            .collect();
                        let mut v_values: Vec<$ty> = (0..geometry.num_sites())
                            .map(|i| (i % 17) as $ty / 19.0 - 0.5)
                            .collect();
                        let mut w_values = vec![0.25 as $ty; geometry.num_sites()];
                        let mut model = Model::new();
                        let u = model.field("u", &shape, &u_values).unwrap();
                        let v = model.field("v", &shape, &v_values).unwrap();
                        let w = model.field("w", &shape, &w_values).unwrap();
                        let mut run = model
                            .evolve(u, u + 0.01 * laplacian(u, &geometry))
                            .evolve(v, (v + 0.0) + 0.01 * laplacian(v, &geometry))
                            .evolve(
                                w,
                                w + 0.001
                                    * (laplacian(u, &geometry)
                                        - laplacian(v, &geometry) / (2.0 + u * u)),
                            )
                            .prepare_with($profile)
                            .unwrap();
                        // Independent neighbor-based reference: no prepared evaluator.
                        let delta = |values: &[$ty], site: usize| {
                            let mut sum = 0.0 as $ty;
                            for (axis, spacing) in [0.75 as $ty, 1.25].into_iter().enumerate() {
                                let plus = geometry.neighbor(site as isize, axis, 1).unwrap();
                                let minus = geometry.neighbor(site as isize, axis, -1).unwrap();
                                sum += (values[plus] + values[minus] - 2.0 * values[site])
                                    * (1.0 / (spacing * spacing));
                            }
                            sum
                        };
                        for _ in 0..12 {
                            let previous_u = u_values.clone();
                            let previous_v = v_values.clone();
                            for site in 0..geometry.num_sites() {
                                let du = delta(&previous_u, site);
                                let dv = delta(&previous_v, site);
                                u_values[site] = previous_u[site] + 0.01 * du;
                                v_values[site] = (previous_v[site] + 0.0) + 0.01 * dv;
                                w_values[site] +=
                                    0.001 * (du - dv / (2.0 + previous_u[site] * previous_u[site]));
                            }
                            run.advance(1);
                            for (field, expected) in
                                [(u, &u_values), (v, &v_values), (w, &w_values)]
                            {
                                for (actual, expected) in
                                    run.field(field).unwrap().values().zip(expected)
                                {
                                    assert_eq!(actual.to_bits(), expected.to_bits());
                                }
                            }
                        }
                    }};
                }
                check!(Representation::F64, f64);
                check!(Representation::F32, f32);
            });
    }
}
