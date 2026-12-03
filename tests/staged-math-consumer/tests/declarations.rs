//! Declaration identities remain reusable while launch sources are independent.
#![cfg(feature = "cpu")]
use staged_math::{
    Result,
    domain::{Axis, Real},
    execution::ExecutionContext,
    initialization::{self, InitializerRecipe},
    input, real,
    tensor::Vector,
};

#[test]
fn late_initialization_preserves_definition_and_creates_independent_runs() {
    let context = ExecutionContext::cpu().unwrap();
    let positions = Vector::<Real>::on_axis(Axis::with_length(3).unwrap())
        .declare()
        .unwrap();
    assert!(positions.prepare(&context).is_err());
    assert_eq!(context.resident_bytes(), 0);
    let mut first = positions
        .initialize_from(initialization::constant(real!(2)), &context)
        .unwrap();
    let second = positions
        .initialize_from(initialization::constant(real!(5)), &context)
        .unwrap();
    first.write_native_element(2, 7_f32).unwrap();
    assert_eq!(
        first.observe().unwrap().native_values::<f32>().unwrap(),
        [2., 7., 2.]
    );
    assert_eq!(
        second.observe().unwrap().native_values::<f32>().unwrap(),
        [5., 5., 5.]
    );
    assert!(positions.prepare(&context).is_err());
}

#[test]
fn input_cycles_and_initializer_overrides_error_before_numerical_allocation() {
    struct SelfSource(Vector<Real>);
    impl InitializerRecipe<Vector<Real>> for SelfSource {
        fn define(self, _: &[Axis]) -> Result<Vector<Real>> {
            Ok(self.0)
        }
    }
    let context = ExecutionContext::cpu().unwrap();
    let positions = Vector::<Real>::on_axis(Axis::with_length(2).unwrap())
        .declare()
        .unwrap();
    let error = positions
        .initialize_from(SelfSource(positions.clone()), &context)
        .err()
        .unwrap();
    assert!(error.to_string().contains("cycle"), "{error}");
    assert_eq!(context.resident_bytes(), 0);
    let initialized = Vector::on_axis(Axis::with_length(2).unwrap())
        .with_initializer(initialization::constant(real!(1)))
        .unwrap();
    assert!(
        initialized
            .initialize_from(initialization::ones(), &context)
            .is_err()
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn native_sources_do_not_silently_change_declared_precision() {
    let context = ExecutionContext::cpu().unwrap();
    let positions = Vector::<Real>::on_axis(Axis::with_length(2).unwrap())
        .declare()
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    assert!(
        positions
            .initialize_from(input::native_values(vec![1_f64, 2.]), &context)
            .is_err()
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn named_progression_parameters_and_positional_argument_selection_compose() {
    let context = ExecutionContext::cpu().unwrap();
    let coordinates = Vector::on_axis(Axis::with_integer_indices(-1..=1).unwrap())
        .with_initializer(
            initialization::arithmetic_progression()
                .first_term(real!(1))
                .common_difference(real!(0.5))
                .along_axis(1),
        )
        .unwrap()
        .initialize(&context)
        .unwrap();
    assert_eq!(
        coordinates
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        [1., 1.5, 2.]
    );
    assert!(
        Vector::on_axis(Axis::with_length(3).unwrap())
            .with_initializer(initialization::arithmetic_progression().first_term(real!(1)))
            .is_err()
    );
}

#[cfg(feature = "formulations")]
#[test]
fn fields_use_the_same_late_source_and_trailing_component_signature() {
    use staged_math::{formulation::Field, structure::CartesianLattice};
    let context = ExecutionContext::cpu().unwrap();
    let lattice = CartesianLattice::periodic([Axis::with_length(2).unwrap()]).unwrap();
    let velocity = Field::<Real>::on_lattice(lattice)
        .with_component_axes([Axis::with_length(3).unwrap()])
        .declare()
        .unwrap();
    let state = velocity
        .initialize_from(initialization::constant(real!(4)), &context)
        .unwrap();
    assert_eq!(state.values().axes().len(), 2);
    assert_eq!(
        state.observe().unwrap().native_values::<f32>().unwrap(),
        [4.; 6]
    );
}
