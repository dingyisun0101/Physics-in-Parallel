use crate::{
    Error,
    domain::{Axis, Index},
    scalar::Representation,
};

/// The graph supplies stable report ordinals independently of numerical kernels.
pub(super) struct ObjectDiagnostic {
    /// Preserved through component-local and retained-region lowering.
    object: usize,
    /// Selected mathematical operation, never a backend dispatch name.
    operation: &'static str,
}
impl ObjectDiagnostic {
    /// Captures one object's context once during preparation.
    pub(super) fn new(object: usize, operation: &'static str) -> Self {
        Self { object, operation }
    }
    /// Preserves a preparation category while identifying the affected report object.
    pub(super) fn preparation_failure(&self, error: Error) -> Error {
        Error::new(
            error.kind(),
            format!("{}, object {}: {error}", self.operation, self.object),
        )
    }
    /// Retains the entire original backend/numerical source chain on failure only.
    pub(super) fn execution_failure(&self, error: staged_compute::Error) -> staged_compute::Error {
        staged_compute::Error::caused_by(error.phase(), error)
            .in_operation(format!("{}, object {}", self.operation, self.object))
    }
}

/// Builds detailed coordinates only on a failing path, outside successful loops.
pub(super) fn at_entry<R: Representation>(
    error: Error,
    object: usize,
    operation: &str,
    ordinal: usize,
    axes: &[Axis],
) -> Error {
    describe_entry::<R>(error, Some(object), operation, ordinal, axes)
}

/// Primitive kernels know their mathematical operation and coordinates, while
/// the enclosing prepared graph owns report-local object identity.
pub(crate) fn at_local_entry<R: Representation>(
    error: Error,
    operation: &str,
    ordinal: usize,
    axes: &[Axis],
) -> Error {
    describe_entry::<R>(error, None, operation, ordinal, axes)
}

/// Coordinates are constructed only after a numerical failure.
fn describe_entry<R: Representation>(
    error: Error,
    object: Option<usize>,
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
        indices.push(format!(
            "{}={label}",
            axis.name()
                .map(str::to_owned)
                .unwrap_or_else(|| format!("argument {}", indices.len() + 1))
        ));
    }
    indices.reverse();
    let object = object.map_or_else(String::new, |object| format!(", object {object}"));
    Error::new(
        error.kind(),
        format!(
            "{operation}{object}, {} entry [{}]: {error}",
            std::any::type_name::<R>(),
            indices.join(", ")
        ),
    )
}
