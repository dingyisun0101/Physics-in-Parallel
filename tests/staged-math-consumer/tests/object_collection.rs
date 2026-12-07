#![cfg(feature = "scalar-cpu")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject,
    execution::{ExecutionContext, ObjectCollection},
    integer, real,
    scalar::{IntegerBounds, Scalar},
};

#[test]
fn independent_scalar_objects_select_their_own_minimal_representations() {
    let context = ExecutionContext::cpu().unwrap();
    let mut temperature = staged_math::scalar::Scalar::declare().unwrap();
    temperature.with_initializer(real!(0.25)).unwrap();
    let mut large_value = staged_math::scalar::Scalar::declare().unwrap();
    large_value.with_initializer(real!(1e300)).unwrap();
    let mut count = staged_math::scalar::Scalar::declare().unwrap();
    count.with_initializer(integer!(7)).unwrap();
    let count = count
        .with_integer_bounds(IntegerBounds::inclusive(0..=100).unwrap())
        .unwrap();
    let mut large_count = staged_math::scalar::Scalar::declare().unwrap();
    large_count.with_initializer(integer!(1000)).unwrap();
    let large_count = large_count
        .with_integer_bounds(IntegerBounds::inclusive(0..=1000).unwrap())
        .unwrap();
    let mut active = Scalar::declare().unwrap();
    active.with_initializer(true).unwrap();
    let definitions = ObjectCollection::new()
        .include(&temperature)
        .include(&large_value)
        .include(&count)
        .include(&large_count)
        .include(&active);
    let prepared = definitions.prepare(&context).unwrap();
    assert_eq!(context.resident_bytes(), 0);
    assert_eq!(prepared.representation_of(&temperature).unwrap(), "f32");
    assert_eq!(prepared.representation_of(&large_value).unwrap(), "f64");
    assert_eq!(prepared.representation_of(&count).unwrap(), "u8");
    assert_eq!(prepared.representation_of(&large_count).unwrap(), "u16");
    assert_eq!(prepared.representation_of(&active).unwrap(), "bool");
    assert_eq!(prepared.binding_report().outputs.len(), 5);
    let first = prepared.instantiate().unwrap();
    let second = prepared.instantiate().unwrap();
    assert_eq!(context.resident_bytes(), 2 * (4 + 8 + 1 + 2 + 1));
    assert_eq!(
        first
            .observe(&temperature)
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        0.25
    );
    assert_eq!(
        first
            .observe(&large_value)
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        1e300
    );
    assert_eq!(
        first.observe(&count).unwrap().native_value::<u8>().unwrap(),
        7
    );
    assert_eq!(
        first
            .observe(&large_count)
            .unwrap()
            .native_value::<u16>()
            .unwrap(),
        1000
    );
    assert!(
        first
            .observe(&active)
            .unwrap()
            .native_value::<bool>()
            .unwrap()
    );
    assert_eq!(
        second
            .observe(&temperature)
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        0.25
    );
    assert!(
        first
            .observe(&temperature)
            .unwrap()
            .native_value::<f64>()
            .is_err()
    );
    drop((first, second));
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn all_alias_constraints_resolve_before_selection_and_never_rebind_ready_values() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = staged_math::scalar::Scalar::declare().unwrap();
    source.with_initializer(real!(0.25)).unwrap();
    let doubled = (&source)
        .scalar_addition(&source)
        .write_result_to(NewObject)
        .unwrap();
    let requested_double = source.clone().with_representation::<f64>().unwrap();
    let definitions = ObjectCollection::new()
        .include(&source)
        .include(&doubled)
        .include(&requested_double);
    let prepared = definitions.prepare(&context).unwrap();
    assert_eq!(prepared.binding_report().objects.len(), 2);
    assert_eq!(prepared.binding_report().outputs.len(), 2);
    assert!(
        prepared
            .binding_report()
            .objects
            .iter()
            .all(|binding| binding.representation == "f64" && binding.component == 0)
    );
    let state = prepared.instantiate().unwrap();
    assert_eq!(
        state
            .observe(&source)
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        0.25
    );
    assert_eq!(
        state
            .observe(&requested_double)
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        0.25
    );
    assert_eq!(
        state
            .observe(&doubled)
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        0.5
    );
    assert_eq!(context.resident_bytes(), 16);
    let requested_single = source.clone().with_representation::<f32>().unwrap();
    assert_eq!(
        state.observe(&requested_single).unwrap_err().kind(),
        ErrorKind::Representation
    );
    assert_eq!(
        prepared
            .representation_of(&requested_single)
            .unwrap_err()
            .kind(),
        ErrorKind::Representation
    );
    assert_eq!(
        ObjectCollection::new()
            .include(&requested_double)
            .include(&requested_single)
            .prepare(&context)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Representation
    );
    let mut outsider = staged_math::scalar::Scalar::declare().unwrap();
    outsider.with_initializer(real!(0.25)).unwrap();
    assert_eq!(
        state.observe(&outsider).unwrap_err().kind(),
        ErrorKind::Execution
    );
    drop(state);
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn late_alias_bounds_participate_in_derived_integer_result_requirements() {
    let context = ExecutionContext::cpu().unwrap();
    let mut count = staged_math::scalar::Scalar::declare().unwrap();
    count.with_initializer(integer!(100)).unwrap();
    let doubled = (&count)
        .scalar_addition(&count)
        .write_result_to(NewObject)
        .unwrap();
    let bounded = count
        .clone()
        .with_integer_bounds(IntegerBounds::inclusive(0..=200).unwrap())
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&doubled)
        .include(&bounded)
        .prepare(&context)
        .unwrap();
    assert_eq!(prepared.representation_of(&doubled).unwrap(), "u16");
    assert_eq!(
        prepared
            .instantiate()
            .unwrap()
            .observe(&doubled)
            .unwrap()
            .native_value::<u16>()
            .unwrap(),
        200
    );
    let different = count
        .clone()
        .with_integer_bounds(IntegerBounds::inclusive(0..=100).unwrap())
        .unwrap();
    assert_eq!(
        ObjectCollection::new()
            .include(&bounded)
            .include(&different)
            .prepare(&context)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Domain
    );
    let state = prepared.instantiate().unwrap();
    assert_eq!(
        state.observe(&different).unwrap_err().kind(),
        ErrorKind::Domain
    );
    assert_eq!(
        ObjectCollection::new()
            .prepare(&context)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Domain
    );
    drop(state);
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn any_component_failure_releases_already_initialized_outputs() {
    let context = ExecutionContext::cpu().unwrap();
    let mut finite = staged_math::scalar::Scalar::declare().unwrap();
    finite.with_initializer(real!(1.0)).unwrap();
    let mut invalid = Scalar::declare()
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    invalid.with_initializer(f32::NAN).unwrap();
    let prepared = ObjectCollection::new()
        .include(&finite)
        .include(&invalid)
        .prepare(&context)
        .unwrap();
    for _ in 0..2 {
        let error = prepared.instantiate().err().unwrap();
        assert_eq!(error.kind(), ErrorKind::NonFinite);
        assert!(error.to_string().contains("object 1"));
        assert_eq!(context.resident_bytes(), 0);
    }
    let mut maximum = Scalar::declare()
        .unwrap()
        .with_representation::<i8>()
        .unwrap();
    maximum.with_initializer(i8::MAX).unwrap();
    let mut one = Scalar::declare()
        .unwrap()
        .with_representation::<i8>()
        .unwrap();
    one.with_initializer(1_i8).unwrap();
    let overflow = (&maximum)
        .scalar_addition(&one)
        .write_result_to(NewObject)
        .unwrap();
    let prepared = ObjectCollection::new()
        .include(&finite)
        .include(&overflow)
        .prepare(&context)
        .unwrap();
    let error = prepared.instantiate().err().unwrap();
    assert_eq!(error.kind(), ErrorKind::Overflow);
    assert!(error.to_string().contains("object 3"), "{error}");
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn every_native_representation_stays_independent_of_default_real_precision() {
    use staged_math::scalar::{ComplexValue, Representation};
    fn check<R: Representation>(value: R) {
        let context = ExecutionContext::cpu().unwrap();
        let mut typed = Scalar::declare()
            .unwrap()
            .with_representation::<R>()
            .unwrap();
        typed.with_initializer(value).unwrap();
        let mut ordinary_real = staged_math::scalar::Scalar::declare().unwrap();
        ordinary_real.with_initializer(real!(0.25)).unwrap();
        let prepared = ObjectCollection::new()
            .include(&typed)
            .include(&ordinary_real)
            .prepare(&context)
            .unwrap();
        assert_eq!(
            prepared.representation_of(&typed).unwrap(),
            std::any::type_name::<R>()
        );
        assert_eq!(prepared.representation_of(&ordinary_real).unwrap(), "f32");
        let state = prepared.instantiate().unwrap();
        assert_eq!(
            state.observe(&typed).unwrap().native_value::<R>().unwrap(),
            value
        );
        assert_eq!(
            state
                .observe(&ordinary_real)
                .unwrap()
                .native_value::<f32>()
                .unwrap(),
            0.25
        );
        drop(state);
        assert_eq!(context.resident_bytes(), 0);
    }
    macro_rules! integers { ($($kind:ty),*) => {$(check(<$kind>::MAX);)*}; }
    integers!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
    check(-0.0_f32);
    check(-0.0_f64);
    check(ComplexValue::new(1_f32, -2.0));
    check(ComplexValue::new(1_f64, -2.0));
    check(true);
}

#[test]
fn memory_admission_failure_in_a_later_component_drops_earlier_outputs() {
    use staged_math::execution::CpuResources;
    let context = ExecutionContext::builder()
        .cpu_resources(CpuResources::process().unwrap().with_memory_limit(4))
        .build()
        .unwrap();
    let mut real_value = staged_math::scalar::Scalar::declare().unwrap();
    real_value.with_initializer(real!(1.0)).unwrap();
    let mut flag = Scalar::declare().unwrap();
    flag.with_initializer(true).unwrap();
    let prepared = ObjectCollection::new()
        .include(&real_value)
        .include(&flag)
        .prepare(&context)
        .unwrap();
    for _ in 0..2 {
        let error = prepared.instantiate().err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Execution);
        assert!(error.to_string().contains("Resource"));
        assert_eq!(context.resident_bytes(), 0);
    }
}

#[test]
fn interleaved_outputs_keep_include_order_while_shared_components_are_evaluated_once() {
    let context = ExecutionContext::cpu().unwrap();
    let mut source = staged_math::scalar::Scalar::declare().unwrap();
    source.with_initializer(real!(0.25)).unwrap();
    let doubled = (&source)
        .scalar_addition(&source)
        .write_result_to(NewObject)
        .unwrap();
    let mut count = staged_math::scalar::Scalar::declare().unwrap();
    count.with_initializer(integer!(7)).unwrap();
    let count = count
        .with_integer_bounds(IntegerBounds::inclusive(0..=100).unwrap())
        .unwrap();
    let double_source = source.clone().with_representation::<f64>().unwrap();
    let prepared = ObjectCollection::new()
        .include(&doubled)
        .include(&count)
        .include(&double_source)
        .prepare(&context)
        .unwrap();
    assert_eq!(prepared.binding_report().outputs, [1, 2, 0]);
    let state = prepared.instantiate().unwrap();
    assert_eq!(
        state
            .observe(&doubled)
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        0.5
    );
    assert_eq!(
        state.observe(&count).unwrap().native_value::<u8>().unwrap(),
        7
    );
    assert_eq!(
        state
            .observe(&double_source)
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        0.25
    );
    assert_eq!(context.resident_bytes(), 17);
}

#[cfg(feature = "cpu")]
#[test]
fn roots_sharing_a_component_and_views_retain_one_allocation() {
    use staged_math::{
        execution::CpuResources,
        tensor::{Axis, Matrix, Selection, Tensor, Vector},
    };
    let context = ExecutionContext::builder()
        .cpu_resources(
            CpuResources::process()
                .unwrap()
                .with_memory_limit(6 * 8 + 8),
        )
        .build()
        .unwrap();
    let mut matrix = Matrix::declare(
        Axis::with_integer_indices(-1..=0)
            .and_then(|declared_axis| declared_axis.with_name("site"))
            .unwrap(),
        Axis::with_labels(["x", "y", "z"])
            .and_then(|declared_axis| declared_axis.with_name("component"))
            .unwrap(),
    )
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    matrix
        .with_initializer(vec![1_f64, 2.0, 4.0, 8.0, 16.0, 32.0])
        .unwrap();
    let column = matrix
        .view(Selection::new().fix_index("component", "y").unwrap())
        .unwrap();
    let vector = Vector::from_tensor(&column).unwrap();
    let total = (&vector).summation().write_result_to(NewObject).unwrap();
    let prepared = ObjectCollection::new()
        .include(&matrix)
        .include(matrix.as_tensor())
        .include(&column)
        .include(&vector)
        .include(&total)
        .prepare(&context)
        .unwrap();
    assert_eq!(prepared.binding_report().objects.len(), 3);
    assert_eq!(prepared.binding_report().outputs.len(), 3);
    let state = prepared.instantiate().unwrap();
    assert_eq!(context.resident_bytes(), 56);
    assert_eq!(
        state
            .observe(&matrix)
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[1., 2., 4., 8., 16., 32.]
    );
    assert_eq!(
        state
            .observe(&vector)
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[2., 16.]
    );
    assert_eq!(
        state
            .observe(&column)
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[2., 16.]
    );
    assert_eq!(
        state
            .observe(&total)
            .unwrap()
            .native_value::<f64>()
            .unwrap(),
        18.0
    );
    let mut unrelated = Tensor::declare([Axis::with_length(1)
        .and_then(|declared_axis| declared_axis.with_name("sample"))
        .unwrap()])
    .unwrap()
    .with_representation::<f64>()
    .unwrap();
    unrelated.with_initializer(vec![1_f64]).unwrap();
    assert_eq!(
        state.observe(&unrelated).unwrap_err().kind(),
        ErrorKind::Execution
    );
    drop(state);
    assert_eq!(context.resident_bytes(), 0);
}
