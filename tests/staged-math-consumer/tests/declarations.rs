//! Declaration identities remain reusable while launch sources are independent.
#![cfg(feature = "cpu")]
use staged_math::{
    Result,
    domain::Axis,
    execution::ExecutionContext,
    initialization::{self, InitializerRecipe},
    input, real,
    tensor::Vector,
};

#[test]
fn late_initialization_preserves_definition_and_creates_independent_runs() {
    let context = ExecutionContext::cpu().unwrap();
    let positions = Vector::on_axis(Axis::with_length(3).unwrap())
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
    struct SelfSource(Vector);
    impl InitializerRecipe<Vector> for SelfSource {
        fn define(self, _: &[Axis]) -> Result<Vector> {
            Ok(self.0)
        }
    }
    let context = ExecutionContext::cpu().unwrap();
    let positions = Vector::on_axis(Axis::with_length(2).unwrap())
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
    let positions = Vector::on_axis(Axis::with_length(2).unwrap())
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
    let velocity = Field::on_lattice(lattice)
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

#[test]
fn late_preparation_for_all_container_roles_runs_no_generator_until_initialization() {
    use staged_math::{
        scalar::ScalarValue,
        tensor::{Matrix, Tensor},
    };
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let context = ExecutionContext::cpu().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let recipe = || {
        let count = Arc::clone(&calls);
        initialization::generated_native(move |_| {
            count.fetch_add(1, Ordering::SeqCst);
            ScalarValue::try_from_native(2_f32)
        })
    };
    let vector = Vector::on_axis(Axis::with_length(2).unwrap())
        .declare()
        .unwrap();
    let matrix = Matrix::on_axes(Axis::with_length(2).unwrap(), Axis::with_length(2).unwrap())
        .declare()
        .unwrap();
    let tensor = Tensor::on_axes([Axis::with_length(3).unwrap()])
        .declare()
        .unwrap();
    let vector = vector.prepare_from(recipe(), &context).unwrap();
    let matrix = matrix.prepare_from(recipe(), &context).unwrap();
    let tensor = tensor.prepare_from(recipe(), &context).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(context.resident_bytes(), 0);
    let first = vector.initialize().unwrap();
    let second = vector.initialize().unwrap();
    let matrix = matrix.initialize().unwrap();
    let tensor = tensor.initialize().unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 11);
    assert_eq!(
        first.observe().unwrap().native_values::<f32>().unwrap(),
        &[2.; 2]
    );
    assert_eq!(
        second.observe().unwrap().native_values::<f32>().unwrap(),
        &[2.; 2]
    );
    assert_eq!(
        matrix.observe().unwrap().native_values::<f32>().unwrap(),
        &[2.; 4]
    );
    assert_eq!(
        tensor.observe().unwrap().native_values::<f32>().unwrap(),
        &[2.; 3]
    );
    drop(first);
    drop(second);
    drop(matrix);
    drop(tensor);
    assert_eq!(context.resident_bytes(), 0);
}

#[cfg(feature = "serde")]
#[test]
fn serialized_late_sources_keep_the_declarations_local_names_and_fixed_precision() {
    use staged_math::{
        serialization::{reader, writer},
        tensor::Tensor,
    };
    let context = ExecutionContext::cpu().unwrap();
    let mut bytes = Vec::new();
    {
        let original = Tensor::on_axes([Axis::with_length(2)
            .unwrap()
            .with_name("saved_axis")
            .unwrap()])
        .with_initializer(input::native_values(vec![2_f32, 3.]))
        .unwrap()
        .initialize(&context)
        .unwrap();
        original
            .prepare_serialization_to(writer(&mut bytes))
            .unwrap()
            .execute()
            .unwrap();
    }
    assert_eq!(context.resident_bytes(), 0);
    let target = Tensor::on_axes([Axis::with_length(2)
        .unwrap()
        .with_name("runtime_axis")
        .unwrap()])
    .declare()
    .unwrap();
    let source =
        Tensor::prepare_deserialization_from(reader(std::io::Cursor::new(bytes.clone()))).unwrap();
    let prepared = target.prepare_from(source, &context).unwrap();
    assert_eq!(context.resident_bytes(), 0);
    let state = prepared.initialize().unwrap();
    assert_eq!(state.axes()[0].name(), Some("runtime_axis"));
    assert_eq!(
        state.observe().unwrap().native_values::<f32>().unwrap(),
        &[2., 3.]
    );
    drop(state);
    let wider = target.with_representation::<f64>().unwrap();
    let unchanged =
        Tensor::prepare_deserialization_from(reader(std::io::Cursor::new(bytes.clone()))).unwrap();
    assert!(wider.prepare_from(unchanged, &context).is_err());
    assert_eq!(context.resident_bytes(), 0);
    let converted = Tensor::prepare_deserialization_from(reader(std::io::Cursor::new(bytes)))
        .unwrap()
        .with_exact_conversion_to::<f64>()
        .unwrap();
    let state = wider.initialize_from(converted, &context).unwrap();
    assert_eq!(
        state.observe().unwrap().native_values::<f64>().unwrap(),
        &[2., 3.]
    );
}
