//! Fresh result geometry must never retain an alias's original-owner coordinates.
use super::layout::Layout;
use crate::domain::{Axis, Selection};

#[test]
fn only_complete_canonical_geometry_can_be_shared_by_new_pointwise_owners() {
    for lengths in [vec![], vec![6], vec![2, 3], vec![0, 3], vec![2, 0, 3]] {
        let axes: Vec<_> = lengths
            .into_iter()
            .map(|length| Axis::with_length(length).unwrap())
            .collect();
        assert!(Layout::dense(&axes).is_canonical_dense(&axes));
    }
    let axes = [Axis::with_length(2).unwrap(), Axis::with_length(3).unwrap()];
    let layout = Layout::dense(&axes);
    let reversed_axes = [axes[1].clone(), axes[0].clone()];
    assert!(!layout.permuted(&[1, 0]).is_canonical_dense(&reversed_axes));
    for selection in [
        Selection::new().select_range(1, 1..=1).unwrap(),
        Selection::new().select_progression(2, 3, -1, 3).unwrap(),
        Selection::new().select_progression(1, 99, 1, 0).unwrap(),
    ] {
        let selection = selection.resolve(&axes).unwrap();
        let selected = layout.selected(&axes, &selection);
        assert!(!selected.is_canonical_dense(&selection.axes));
    }
    assert!(!layout.is_canonical_dense(&reversed_axes));
    let square = [Axis::with_length(3).unwrap(), Axis::with_length(3).unwrap()];
    assert!(
        !Layout::dense(&square)
            .permuted(&[1, 0])
            .is_canonical_dense(&square)
    );
}
