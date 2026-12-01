use super::{Tensor, TensorState};
use crate::{
    Error, ErrorKind, NewObject, Result, ResultWriter,
    domain::{Axis, Domain},
};

/// Resolves simultaneous local renames, permitting a swap without intermediate collisions.
fn renamed_axes(
    axes: &[Axis],
    renamings: impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<str>)>,
) -> Result<Vec<Axis>> {
    let renamings = renamings
        .into_iter()
        .map(|(source, destination)| (source.as_ref().to_owned(), destination.as_ref().to_owned()))
        .collect::<Vec<_>>();
    let mut seen = std::collections::HashSet::new();
    for (source, _) in &renamings {
        if !seen.insert(source) {
            return Err(Error::new(
                ErrorKind::Indices,
                format!("axis {source:?} renamed more than once"),
            ));
        }
        if !axes.iter().any(|axis| axis.name() == source) {
            return Err(Error::new(
                ErrorKind::Indices,
                format!("unknown renamed axis {source:?}"),
            ));
        }
    }
    let result = axes
        .iter()
        .map(|axis| {
            let name = renamings
                .iter()
                .find(|(source, _)| source == axis.name())
                .map_or(axis.name(), |(_, destination)| destination.as_str());
            axis.renamed(name)
        })
        .collect::<Result<Vec<_>>>()?;
    crate::domain::validate_axes(&result)?;
    Ok(result)
}

/// Reindexing is an explicit ordinal-preserving bijection; it cannot resize an object.
fn reindexed_axes(source: &[Axis], axes: impl IntoIterator<Item = Axis>) -> Result<Vec<Axis>> {
    let axes = axes.into_iter().collect::<Vec<_>>();
    crate::domain::validate_axes(&axes)?;
    if source.len() != axes.len()
        || source
            .iter()
            .zip(&axes)
            .any(|(source, target)| source.len() != target.len())
    {
        return Err(Error::new(
            ErrorKind::Indices,
            "axis reindexing must preserve the number and cardinality of every argument",
        ));
    }
    Ok(axes)
}
impl<D: Domain> Tensor<D> {
    /// Defines an alias with explicitly replaced ordered labels of equal cardinality.
    /// Values retain their logical ordinals; no numerical permutation, cast or filling occurs.
    pub fn reindexed_view(&self, axes: impl IntoIterator<Item = Axis>) -> Result<Self> {
        let axes = reindexed_axes(self.axes(), axes)?;
        Ok(Tensor::from_definition(
            crate::object::ObjectDefinition::primitive(
                axes.into(),
                vec![crate::preparation::CapturedObject::new(
                    self.definition.clone(),
                )],
                crate::preparation::PermutationPrimitive((0..self.axes().len()).collect()),
            )?,
        ))
    }
    /// Defines an alias with simultaneous local-name changes and unchanged ordered labels.
    pub fn renamed_view(
        &self,
        renamings: impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<str>)>,
    ) -> Result<Self> {
        self.reindexed_view(renamed_axes(self.axes(), renamings)?)
    }
}
impl<D: Domain> ResultWriter<&Tensor<D>, NewObject> {
    /// Defines an independent result with explicit ordinal-preserving replacement labels.
    pub fn axis_reindexing(self, axes: impl IntoIterator<Item = Axis>) -> Result<Tensor<D>> {
        Ok(Tensor::from_definition(
            self.source
                .reindexed_view(axes)?
                .definition
                .independent_copy()?,
        ))
    }
    /// Defines an independent result with new local axis names and unchanged values/labels.
    pub fn axis_renaming(
        self,
        renamings: impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<str>)>,
    ) -> Result<Tensor<D>> {
        let axes = renamed_axes(self.source.axes(), renamings)?;
        self.axis_reindexing(axes)
    }
}
impl<D: Domain> ResultWriter<&TensorState<D>, NewObject> {
    /// Copies into a new owner with explicit replacement labels; the source binding is unchanged.
    pub fn axis_reindexing(self, axes: impl IntoIterator<Item = Axis>) -> Result<TensorState<D>> {
        self.source.derived(
            reindexed_axes(self.source.axes(), axes)?,
            self.source.representation_name(),
            crate::preparation::CopyPrimitive,
        )
    }
    /// Copies into a new owner with simultaneous local-name changes.
    pub fn axis_renaming(
        self,
        renamings: impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<str>)>,
    ) -> Result<TensorState<D>> {
        let axes = renamed_axes(self.source.axes(), renamings)?;
        self.axis_reindexing(axes)
    }
}

/// Consuming metadata changes recover the complete source owner/definition on failure.
macro_rules! consuming {
    ($object:ident) => {
        impl<D: Domain> ResultWriter<$object<D>, NewObject> {
            /// Consumes on success; invalid replacement labels return the original source.
            pub fn axis_reindexing(
                self,
                axes: impl IntoIterator<Item = Axis>,
            ) -> std::result::Result<$object<D>, Box<crate::OperationFailure<$object<D>>>> {
                ResultWriter {
                    source: &self.source,
                    destination: NewObject,
                }
                .axis_reindexing(axes)
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
            /// Consumes on success; a failed local rename returns the original source.
            pub fn axis_renaming(
                self,
                renamings: impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<str>)>,
            ) -> std::result::Result<$object<D>, Box<crate::OperationFailure<$object<D>>>> {
                ResultWriter {
                    source: &self.source,
                    destination: NewObject,
                }
                .axis_renaming(renamings)
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
    };
}
consuming!(Tensor);
consuming!(TensorState);

/// Ranked objects retain their order constraints while sharing tensor reindexing.
macro_rules! ranked {
    ($object:ident,$state:ident) => {
        impl<D: Domain> super::$object<D> {
            /// Defines a ranked alias with simultaneous local-name changes.
            pub fn renamed_view(
                &self,
                renamings: impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<str>)>,
            ) -> Result<Self> {
                Ok(Self {
                    tensor: self.tensor.renamed_view(renamings)?,
                })
            }
            /// Defines a ranked alias with ordinal-preserving replacement labels.
            pub fn reindexed_view(&self, axes: impl IntoIterator<Item = Axis>) -> Result<Self> {
                Ok(Self {
                    tensor: self.tensor.reindexed_view(axes)?,
                })
            }
        }
        ranked_writer!($object);
        ranked_writer!($state);
    };
}
/// Forwards new and consuming results without weakening fixed ready metadata.
macro_rules! ranked_writer {
    ($object:ident) => {
        impl<D: Domain> ResultWriter<&super::$object<D>, NewObject> {
            /// Creates an independent ranked result with explicit replacement labels.
            pub fn axis_reindexing(
                self,
                axes: impl IntoIterator<Item = Axis>,
            ) -> Result<super::$object<D>> {
                Ok(super::$object {
                    tensor: ResultWriter {
                        source: &self.source.tensor,
                        destination: NewObject,
                    }
                    .axis_reindexing(axes)?,
                })
            }
            /// Creates an independent ranked result with different local names.
            pub fn axis_renaming(
                self,
                renamings: impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<str>)>,
            ) -> Result<super::$object<D>> {
                Ok(super::$object {
                    tensor: ResultWriter {
                        source: &self.source.tensor,
                        destination: NewObject,
                    }
                    .axis_renaming(renamings)?,
                })
            }
        }
        impl<D: Domain> ResultWriter<super::$object<D>, NewObject> {
            /// Consumes on success; invalid replacement labels return the ranked source.
            pub fn axis_reindexing(
                self,
                axes: impl IntoIterator<Item = Axis>,
            ) -> std::result::Result<
                super::$object<D>,
                Box<crate::OperationFailure<super::$object<D>>>,
            > {
                ResultWriter {
                    source: &self.source,
                    destination: NewObject,
                }
                .axis_reindexing(axes)
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
            /// Consumes on success; a failed rename returns the complete ranked source.
            pub fn axis_renaming(
                self,
                renamings: impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<str>)>,
            ) -> std::result::Result<
                super::$object<D>,
                Box<crate::OperationFailure<super::$object<D>>>,
            > {
                ResultWriter {
                    source: &self.source,
                    destination: NewObject,
                }
                .axis_renaming(renamings)
                .map_err(|error| Box::new(crate::OperationFailure::new(error, self.source)))
            }
        }
    };
}
ranked!(Matrix, MatrixState);
ranked!(Vector, VectorState);
