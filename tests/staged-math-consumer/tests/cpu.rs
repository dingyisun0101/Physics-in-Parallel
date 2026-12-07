#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject,
    execution::ExecutionContext,
    initialization, real,
    tensor::{Axis, IndexSet, Selection, Tensor},
};

#[test]
fn prepare_does_not_fill_and_initializations_have_independent_admission() {
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length(3)
        .and_then(|declared_axis| declared_axis.with_name("sample"))
        .unwrap();
    let mut values = Tensor::declare([axis.clone()]).unwrap();
    values
        .with_initializer(initialization::constant(real!(0.1)))
        .unwrap();
    let mut offsets = Tensor::declare([axis]).unwrap();
    offsets
        .with_initializer(initialization::constant(real!(0.25)))
        .unwrap();
    let combined = (&values)
        .tensor_addition(&offsets)
        .write_result_to(NewObject)
        .unwrap();
    let plan = combined.prepare(&context).unwrap();
    assert_eq!(context.resident_bytes(), 0);
    assert_eq!(plan.binding_report().objects.len(), 5);
    assert!(
        plan.binding_report()
            .objects
            .iter()
            .all(|object| object.representation == "f32")
    );
    let first = plan.instantiate().unwrap();
    let second = plan.instantiate().unwrap();
    assert_eq!(context.resident_bytes(), 24);
    assert_eq!(
        first.observe().unwrap().native_values::<f32>().unwrap(),
        &[0.35_f32; 3]
    );
    assert_eq!(
        second.observe().unwrap().native_values::<f32>().unwrap(),
        &[0.35_f32; 3]
    );
    drop(first);
    assert_eq!(context.resident_bytes(), 12);
    drop(second);
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn hard_precision_and_typed_source_constraints_are_not_casts() {
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("sample"))
        .unwrap();
    let mut definition = Tensor::declare([axis.clone()]).unwrap();
    definition
        .with_initializer(initialization::constant(real!(0.10000000000000001)))
        .unwrap();
    let doubles = definition.clone().with_representation::<f64>().unwrap();
    assert_eq!(
        doubles
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[0.1_f64; 2]
    );
    let singles = definition.with_representation::<f32>().unwrap();
    let conflicting = (&singles)
        .tensor_addition(&doubles)
        .write_result_to(NewObject)
        .unwrap();
    assert_eq!(
        conflicting.prepare(&context).err().unwrap().kind(),
        ErrorKind::Representation
    );
    let mut typed = Tensor::declare([axis])
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    typed.with_initializer(vec![0.1_f64, -0.0]).unwrap();
    assert!(typed.clone().with_representation::<f32>().is_err());
    let observation = typed
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap()
        .observe()
        .unwrap();
    assert!(observation.native_values::<f32>().is_err());
    assert_eq!(
        observation.native_values::<f64>().unwrap()[1].to_bits(),
        (-0_f64).to_bits()
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn selected_definitions_preserve_alias_payload_and_signed_index_labels() {
    let context = ExecutionContext::cpu().unwrap();
    let rows = Axis::with_integer_indices(-2..=0)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap();
    let components = Axis::with_labels(["x", "y"])
        .and_then(|declared_axis| declared_axis.with_name("component"))
        .unwrap();
    let mut source = Tensor::declare([rows, components])
        .unwrap()
        .with_representation::<f64>()
        .unwrap();
    source
        .with_initializer(vec![0_f64, 1., 2., 3., 4., 5.])
        .unwrap();
    let selected = source
        .view(
            Selection::new()
                .select_range("site", -1..=0)
                .unwrap()
                .fix_index("component", "y")
                .unwrap(),
        )
        .unwrap();
    let mut owner = selected
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(
        context.resident_bytes(),
        48,
        "a view retains its original allocation; it does not make an independent packed value"
    );
    let observed = owner.observe().unwrap();
    assert_eq!(observed.native_values::<f64>().unwrap(), &[3., 5.]);
    let last_site = owner
        .view(Selection::new().select_range("site", 0..=0).unwrap())
        .unwrap();
    let region = last_site.observe().unwrap();
    assert_eq!(region.native_values::<f64>().unwrap(), &[5.]);
    assert_eq!(region.byte_len(), 8);
    drop(last_site);
    assert_eq!(
        observed.axes()[0].index_set(),
        &IndexSet::Integers {
            first: -1,
            length: 2
        }
    );
    let regions = owner
        .split_views_mut([
            Selection::new().select_range("site", -1..=-1).unwrap(),
            Selection::new().select_range("site", 0..=0).unwrap(),
        ])
        .unwrap();
    assert_eq!(regions.len(), 2);
    drop(regions);
    assert_eq!(
        owner
            .split_views_mut([Selection::new(), Selection::new()])
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Aliasing
    );
    drop(owner);
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn invalid_input_or_overflow_cannot_expose_ready_state_or_leak_admission() {
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length(1)
        .and_then(|declared_axis| declared_axis.with_name("sample"))
        .unwrap();
    let mut invalid = Tensor::declare([axis.clone()])
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    invalid.with_initializer(vec![f32::NAN]).unwrap();
    assert!(
        invalid
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap()
            .to_string()
            .contains("NonFinite")
    );
    assert_eq!(context.resident_bytes(), 0);
    let mut maximum = Tensor::declare([axis])
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    maximum.with_initializer(vec![f32::MAX]).unwrap();
    let overflow = (&maximum)
        .tensor_addition(&maximum)
        .write_result_to(NewObject)
        .unwrap();
    assert!(
        overflow
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .err()
            .unwrap()
            .to_string()
            .contains("Overflow")
    );
    assert_eq!(context.resident_bytes(), 0);
    let mut empty = Tensor::declare([Axis::with_length(0)
        .and_then(|declared_axis| declared_axis.with_name("sample"))
        .unwrap()])
    .unwrap();
    empty.with_initializer(initialization::zeros()).unwrap();
    assert!(
        empty
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap()
            .is_empty()
    );
}

#[test]
fn finite_range_proofs_preserve_native_results_and_inconclusive_cases_fall_back() {
    let context = ExecutionContext::cpu().unwrap();
    for (left, right, expected) in [
        (
            vec![-8_f32, -0.0, 3.0],
            vec![2_f32, 0.0, 7.0],
            vec![-6_f32, 0.0, 10.0],
        ),
        // Independent extrema can overflow even when every paired sum is finite.
        (vec![f32::MAX, 0.0], vec![0.0, f32::MAX], vec![f32::MAX; 2]),
    ] {
        let axis = Axis::with_length(left.len())
            .and_then(|declared_axis| declared_axis.with_name("sample"))
            .unwrap();
        let left_values = left;
        let mut left = Tensor::declare([axis.clone()]).unwrap();
        left.with_initializer(left_values).unwrap();
        let right_values = right;
        let mut right = Tensor::declare([axis]).unwrap();
        right.with_initializer(right_values).unwrap();
        let sum = (&left)
            .tensor_addition(&right)
            .write_result_to(NewObject)
            .unwrap();
        let observed = sum
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap();
        let values = observed.native_values::<f32>().unwrap();
        assert_eq!(
            values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
    assert_eq!(context.resident_bytes(), 0);
    let forged = staged_math::initialization::Initializer::from_real_token("1 2");
    let mut invalid = Tensor::declare([Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("sample"))
        .unwrap()])
    .unwrap();
    invalid
        .with_initializer(initialization::constant(forged))
        .unwrap();
    assert!(
        invalid
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .is_err()
    );
    assert_eq!(context.resident_bytes(), 0);
}

#[test]
fn the_same_dense_algorithm_preserves_every_native_numerical_representation() {
    use staged_math::{
        domain::NumericDomain,
        scalar::{ComplexValue, Representation, ScalarArithmetic},
    };
    fn check<R: Representation + ScalarArithmetic>(left: Vec<R>, right: Vec<R>, expected: &[R])
    where
        R::Domain: NumericDomain,
    {
        let context = ExecutionContext::cpu().unwrap();
        let axis = Axis::with_length(left.len())
            .and_then(|declared_axis| declared_axis.with_name("sample"))
            .unwrap();
        let left_values = left;
        let mut left = Tensor::declare([axis.clone()])
            .unwrap()
            .with_representation::<R>()
            .unwrap();
        left.with_initializer(left_values).unwrap();
        let right_values = right;
        let mut right = Tensor::declare([axis])
            .unwrap()
            .with_representation::<R>()
            .unwrap();
        right.with_initializer(right_values).unwrap();
        let sum = (&left)
            .tensor_addition(&right)
            .write_result_to(NewObject)
            .unwrap();
        let plan = sum.prepare(&context).unwrap();
        assert_eq!(context.resident_bytes(), 0);
        assert!(
            plan.binding_report()
                .objects
                .iter()
                .all(|object| object.representation == std::any::type_name::<R>())
        );
        let first = plan.instantiate().unwrap();
        let second = plan.instantiate().unwrap();
        assert_eq!(
            context.resident_bytes(),
            std::mem::size_of_val(expected) * 2
        );
        assert_eq!(
            first.observe().unwrap().native_values::<R>().unwrap(),
            expected
        );
        assert_eq!(
            second.observe().unwrap().native_values::<R>().unwrap(),
            expected
        );
        drop((first, second));
        assert_eq!(context.resident_bytes(), 0);
    }
    macro_rules! integer {
        ($($representation:ty),*) => {$(check(vec![<$representation>::MAX - 1, 0], vec![1, 2], &[<$representation>::MAX, 2]);)*};
    }
    integer!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
    check(vec![0.25_f32, -0.5], vec![0.5, 1.0], &[0.75, 0.5]);
    check(vec![0.25_f64, -0.5], vec![0.5, 1.0], &[0.75, 0.5]);
    check(
        vec![ComplexValue::new(1_f32, -2.0)],
        vec![ComplexValue::new(3_f32, 4.0)],
        &[ComplexValue::new(4_f32, 2.0)],
    );
    check(
        vec![ComplexValue::new(1_f64, -2.0)],
        vec![ComplexValue::new(3_f64, 4.0)],
        &[ComplexValue::new(4_f64, 2.0)],
    );
}

#[test]
fn boolean_inputs_and_large_real_literals_bind_without_casting() {
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length(2)
        .and_then(|declared_axis| declared_axis.with_name("sample"))
        .unwrap();
    let mut flags = Tensor::declare([axis.clone()])
        .unwrap()
        .with_representation::<bool>()
        .unwrap();
    flags.with_initializer(vec![false, true]).unwrap();
    assert_eq!(
        flags
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<bool>()
            .unwrap(),
        &[false, true]
    );
    let mut large = Tensor::declare([axis]).unwrap();
    large
        .with_initializer(initialization::constant(real!(1e300)))
        .unwrap();
    let plan = large.prepare(&context).unwrap();
    assert_eq!(plan.binding_report().objects[0].representation, "f64");
    assert_eq!(context.resident_bytes(), 0);
    assert_eq!(
        plan.instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[1e300; 2]
    );
    assert_eq!(
        large
            .with_representation::<f32>()
            .unwrap()
            .prepare(&context)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Representation
    );
}

#[test]
fn integer_lifetime_bounds_select_minimal_width_and_cover_derived_results() {
    use staged_math::{integer, scalar::IntegerBounds};
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length(3)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap();
    let mut zero = Tensor::declare([axis.clone()]).unwrap();
    zero.with_initializer(initialization::constant(integer!(-0)))
        .unwrap();
    let zero = zero
        .with_integer_bounds(IntegerBounds::inclusive(0..=0).unwrap())
        .unwrap();
    assert_eq!(
        zero.prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<u8>()
            .unwrap(),
        &[0; 3]
    );
    let mut counts = Tensor::declare([axis.clone()]).unwrap();
    counts
        .with_initializer(initialization::constant(integer!(100)))
        .unwrap();
    let counts = counts
        .with_integer_bounds(IntegerBounds::inclusive(0..=200).unwrap())
        .unwrap();
    let doubled = (&counts)
        .tensor_addition(&counts)
        .write_result_to(NewObject)
        .unwrap();
    let plan = doubled.prepare(&context).unwrap();
    assert!(
        plan.binding_report()
            .objects
            .iter()
            .all(|object| object.representation == "u16")
    );
    assert_eq!(context.resident_bytes(), 0);
    assert_eq!(
        plan.instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<u16>()
            .unwrap(),
        &[200; 3]
    );
    assert!(
        counts
            .clone()
            .with_representation::<u8>()
            .unwrap()
            .prepare(&context)
            .is_ok()
    );
    assert!(
        doubled
            .with_representation::<u8>()
            .unwrap()
            .prepare(&context)
            .is_err()
    );
    let mut outside = Tensor::declare([axis.clone()]).unwrap();
    outside
        .with_initializer(initialization::constant(integer!(201)))
        .unwrap();
    let outside = outside
        .with_integer_bounds(IntegerBounds::inclusive(0..=200).unwrap())
        .unwrap();
    assert!(
        outside
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .is_err()
    );
    assert_eq!(context.resident_bytes(), 0);
    let mut negative = Tensor::declare([axis]).unwrap();
    negative
        .with_initializer(initialization::constant(integer!(-128)))
        .unwrap();
    let negative = negative
        .with_integer_bounds(IntegerBounds::inclusive(-128..=127).unwrap())
        .unwrap();
    let plan = negative.prepare(&context).unwrap();
    assert_eq!(plan.binding_report().objects[0].representation, "i8");
    assert_eq!(
        plan.instantiate()
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<i8>()
            .unwrap(),
        &[-128; 3]
    );
    assert_eq!(
        IntegerBounds::inclusive(0_u128..=u128::MAX)
            .unwrap()
            .representation_name(),
        "u128"
    );
    assert!(
        IntegerBounds::inclusive(0_u128..=u128::MAX)
            .unwrap()
            .contains(u128::MAX)
    );
    assert_eq!(
        IntegerBounds::inclusive(i128::MIN..=i128::MAX)
            .unwrap()
            .representation_name(),
        "i128"
    );
    assert!(IntegerBounds::inclusive(std::ops::RangeInclusive::new(2, 1)).is_err());
}

#[test]
fn empty_index_products_are_empty_independently_of_axis_order() {
    let context = ExecutionContext::cpu().unwrap();
    for empty_position in 0..3 {
        let axes: Vec<_> = (0..3)
            .map(|axis| {
                Axis::with_length(if axis == empty_position {
                    0
                } else {
                    usize::MAX
                })
                .and_then(|declared_axis| declared_axis.with_name(&format!("axis_{axis}")))
                .unwrap()
            })
            .collect();
        let mut definition = Tensor::declare(axes).unwrap();
        definition
            .with_initializer(initialization::zeros())
            .unwrap();
        let state = definition
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap();
        assert_eq!(state.representation_name(), "f32");
        assert!(
            state
                .view(Selection::new())
                .unwrap()
                .observe()
                .unwrap()
                .native_values::<f32>()
                .unwrap()
                .is_empty()
        );
        assert_eq!(context.resident_bytes(), 0);
    }
}

#[test]
fn consumed_intermediates_release_budget_without_invalidating_shared_inputs() {
    use staged_math::execution::CpuResources;
    let length = 257;
    let context = ExecutionContext::builder()
        .cpu_resources(
            CpuResources::process()
                .unwrap()
                .with_memory_limit(3 * length * 4),
        )
        .build()
        .unwrap();
    let mut source = Tensor::declare([Axis::with_length(length)
        .and_then(|declared_axis| declared_axis.with_name("sample"))
        .unwrap()])
    .unwrap()
    .with_representation::<f32>()
    .unwrap();
    source.with_initializer(vec![1_f32; length]).unwrap();
    let mut total = source.clone();
    for _ in 0..64 {
        total = (&total)
            .tensor_addition(&source)
            .write_result_to(NewObject)
            .unwrap();
    }
    let prepared = total.prepare(&context).unwrap();
    assert_eq!(context.resident_bytes(), 0);
    for _ in 0..2 {
        let state = prepared.instantiate().unwrap();
        assert_eq!(context.resident_bytes(), length * 4);
        assert_eq!(
            state.observe().unwrap().native_values::<f32>().unwrap(),
            &vec![65_f32; length]
        );
        drop(state);
        assert_eq!(context.resident_bytes(), 0);
    }
}
