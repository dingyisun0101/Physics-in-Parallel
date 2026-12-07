#![cfg(feature = "tensor")]
use staged_math::{
    ErrorKind, MathematicalOperations, NewObject, ThisObject, initialization, real,
    tensor::{Axis, IndexSet, Selection, Tensor},
};

#[test]
fn logical_labels_are_preserved_and_index_sets_must_match() {
    let sites = Axis::with_integer_indices(-2..=2)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap();
    let components = Axis::with_labels(["x", "y", "z"])
        .and_then(|declared_axis| declared_axis.with_name("component"))
        .unwrap();
    let mut field = Tensor::declare([sites, components]).unwrap();
    field.with_initializer(initialization::zeros()).unwrap();
    let selected = field
        .view(
            Selection::new()
                .select_range("site", -1..=1)
                .unwrap()
                .fix_index("component", "y")
                .unwrap(),
        )
        .unwrap();
    assert_eq!(selected.axes().len(), 1);
    assert_eq!(
        selected.axes()[0].index_set(),
        &IndexSet::Integers {
            first: -1,
            length: 3
        }
    );
    let mut rebased = Tensor::declare([Axis::with_length(3)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap()])
    .unwrap();
    rebased.with_initializer(initialization::zeros()).unwrap();
    assert_eq!(
        (&selected)
            .tensor_addition(&rebased)
            .write_result_to(NewObject)
            .unwrap_err()
            .kind(),
        ErrorKind::Indices
    );
    assert!(
        field
            .view(Selection::new().select_range("site", -3..=1).unwrap())
            .is_err()
    );
    assert!(
        Axis::with_integer_indices(std::ops::RangeInclusive::new(1, 0))
            .and_then(|declared_axis| declared_axis.with_name("site"))
            .is_err()
    );
}

#[test]
fn construction_does_not_fill_values_and_update_outlives_construction_borrow() {
    assert!(staged_math::scalar::valid_literal_token("- 1.25e-2", true));
    assert!(!staged_math::scalar::valid_literal_token("1 2", true));
    assert!(!staged_math::scalar::valid_literal_token("1e 2", true));
    assert!(
        real!(-1.25)
            .literal_descriptor()
            .unwrap()
            .token()
            .contains("1.25")
    );
    let literal_initializer = real!(0.10000000000000000000000000000001);
    assert_eq!(
        literal_initializer.literal_descriptor().unwrap().token(),
        "0.10000000000000000000000000000001"
    );
    let mut literal = staged_math::scalar::Scalar::declare().unwrap();
    literal.with_initializer(literal_initializer).unwrap();
    let axis = Axis::with_length(3)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap();
    let mut target = Tensor::declare([axis.clone()]).unwrap();
    target
        .with_initializer(initialization::constant(literal))
        .unwrap();
    let mut increment = Tensor::declare([axis]).unwrap();
    increment.with_initializer(initialization::ones()).unwrap();
    let update = {
        let mut selected = target.view_mut(Selection::new()).unwrap();
        (&mut selected)
            .tensor_addition(&increment)
            .write_result_to(ThisObject)
            .unwrap()
    };
    fn owned<T: Send + Sync + 'static>(_: &T) {}
    owned(&update);
    assert_eq!(update.destination_axes(), target.axes());
    assert_eq!(update.value_axes(), target.axes());
}
