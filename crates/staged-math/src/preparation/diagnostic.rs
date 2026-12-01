use crate::{
    Error,
    domain::{Axis, Index},
    scalar::Representation,
};

/// Builds detailed coordinates only on a failing path, outside successful loops.
pub(crate) fn at_entry<R: Representation>(
    error: Error,
    object: usize,
    operation: &str,
    mut ordinal: usize,
    axes: &[Axis],
) -> Error {
    let mut indices = Vec::with_capacity(axes.len());
    for axis in axes.iter().rev() {
        // An entry exists only in a nonempty Cartesian product.
        let position = ordinal % axis.len();
        ordinal /= axis.len();
        let label = match axis
            .index_set()
            .at_position(position)
            .expect("validated mathematical coordinate")
        {
            Index::Integer(index) => index.to_string(),
            Index::Label(label) => format!("{label:?}"),
        };
        indices.push(format!("{}={label}", axis.name()));
    }
    indices.reverse();
    Error::new(
        error.kind(),
        format!(
            "{operation}, object {object}, {} entry [{}]: {error}",
            std::any::type_name::<R>(),
            indices.join(", ")
        ),
    )
}
