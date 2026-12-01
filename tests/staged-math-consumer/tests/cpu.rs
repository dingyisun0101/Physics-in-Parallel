#![cfg(feature = "cpu")]
use staged_math::{
    ErrorKind, NewObject, WriteResultTo,
    domain::Real,
    execution::ExecutionContext,
    initialization, input, real,
    tensor::{Axis, IndexSet, Selection, Tensor},
};

#[test]
fn prepare_does_not_fill_and_initializations_have_independent_admission() {
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length("sample", 3).unwrap();
    let values =
        Tensor::<Real>::from_initializer([axis.clone()], initialization::constant(real!(0.1)))
            .unwrap();
    let offsets =
        Tensor::<Real>::from_initializer([axis], initialization::constant(real!(0.25))).unwrap();
    let combined = (&values)
        .write_result_to(NewObject)
        .tensor_addition(&offsets)
        .unwrap();
    let plan = combined.prepare(&context).unwrap();
    assert_eq!(context.resident_bytes(), 0);
    assert_eq!(plan.binding_report().objects.len(), 3);
    assert!(
        plan.binding_report()
            .objects
            .iter()
            .all(|object| object.representation == "f32")
    );
    let first = plan.initialize().unwrap();
    let second = plan.initialize().unwrap();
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
    let axis = Axis::with_length("sample", 2).unwrap();
    let definition = Tensor::<Real>::from_initializer(
        [axis.clone()],
        initialization::constant(real!(0.10000000000000001)),
    )
    .unwrap();
    let doubles = definition.clone().with_representation::<f64>().unwrap();
    assert_eq!(
        doubles
            .initialize(&context)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f64>()
            .unwrap(),
        &[0.1_f64; 2]
    );
    let singles = definition.with_representation::<f32>().unwrap();
    let conflicting = (&singles)
        .write_result_to(NewObject)
        .tensor_addition(&doubles)
        .unwrap();
    assert_eq!(
        conflicting.prepare(&context).err().unwrap().kind(),
        ErrorKind::Representation
    );
    let typed = Tensor::<Real>::from_initializer([axis], input::native_values(vec![0.1_f64, -0.0]))
        .unwrap();
    assert!(
        typed
            .clone()
            .with_representation::<f32>()
            .unwrap()
            .prepare(&context)
            .is_err()
    );
    let observation = typed.initialize(&context).unwrap().observe().unwrap();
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
    let rows = Axis::with_integer_indices("site", -2..=0).unwrap();
    let components = Axis::with_labels("component", ["x", "y"]).unwrap();
    let source = Tensor::<Real>::from_initializer(
        [rows, components],
        input::native_values(vec![0_f64, 1., 2., 3., 4., 5.]),
    )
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
    let mut owner = selected.initialize(&context).unwrap();
    assert_eq!(
        context.resident_bytes(),
        48,
        "a view retains its original allocation; it does not make an independent packed value"
    );
    let observed = owner.observe().unwrap();
    assert_eq!(observed.native_values::<f64>().unwrap(), &[3., 5.]);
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
    let axis = Axis::with_length("sample", 1).unwrap();
    let invalid =
        Tensor::<Real>::from_initializer([axis.clone()], input::native_values(vec![f32::NAN]))
            .unwrap();
    assert!(
        invalid
            .initialize(&context)
            .err()
            .unwrap()
            .to_string()
            .contains("NonFinite")
    );
    assert_eq!(context.resident_bytes(), 0);
    let maximum =
        Tensor::<Real>::from_initializer([axis], input::native_values(vec![f32::MAX])).unwrap();
    let overflow = (&maximum)
        .write_result_to(NewObject)
        .tensor_addition(&maximum)
        .unwrap();
    assert!(
        overflow
            .initialize(&context)
            .err()
            .unwrap()
            .to_string()
            .contains("Overflow")
    );
    assert_eq!(context.resident_bytes(), 0);
    let empty = Tensor::<Real>::from_initializer(
        [Axis::with_length("sample", 0).unwrap()],
        initialization::zeros(),
    )
    .unwrap();
    assert!(
        empty
            .initialize(&context)
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap()
            .is_empty()
    );
}
