#![cfg(feature = "tensor")]
use staged_math::{
    ErrorKind, NewObject, ThisObject, WriteResultTo,
    domain::Real,
    initialization, real,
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
    let field =
        Tensor::<Real>::from_initializer([sites, components], initialization::zeros()).unwrap();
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
    let rebased = Tensor::<Real>::from_initializer(
        [Axis::with_length(3)
            .and_then(|declared_axis| declared_axis.with_name("site"))
            .unwrap()],
        initialization::zeros(),
    )
    .unwrap();
    assert_eq!(
        (&selected)
            .write_result_to(NewObject)
            .tensor_addition(&rebased)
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
    let literal = real!(0.10000000000000000000000000000001);
    assert_eq!(
        literal.literal_descriptor().unwrap().token(),
        "0.10000000000000000000000000000001"
    );
    let axis = Axis::with_length(3)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap();
    let mut target =
        Tensor::<Real>::from_initializer([axis.clone()], initialization::constant(literal))
            .unwrap();
    let increment = Tensor::<Real>::from_initializer([axis], initialization::ones()).unwrap();
    let update = {
        let mut selected = target.view_mut(Selection::new()).unwrap();
        (&mut selected)
            .write_result_to(ThisObject)
            .tensor_addition(&increment)
            .unwrap()
    };
    fn owned<T: Send + Sync + 'static>(_: &T) {}
    owned(&update);
    assert_eq!(update.destination_axes(), target.axes());
    assert_eq!(update.value_axes(), target.axes());
}
