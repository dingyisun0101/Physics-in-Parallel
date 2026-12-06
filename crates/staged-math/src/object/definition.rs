#[cfg(feature = "tensor")]
use crate::domain::{ResolvedSelection, Selection};
use crate::{
    Error, ErrorKind, Result,
    domain::{Axis, Domain, DomainKind, DomainSet, Inferred, compatible_axes, validate_axes},
    initialization::NativeValues,
    scalar::{IntegerBounds, Representation},
};
use std::{
    marker::PhantomData,
    sync::{Arc, OnceLock},
};

/// Stable mathematical identity and first-binding requirements, with shared optional live ownership.
#[derive(Clone, Debug)]
pub(crate) struct ObjectDefinition<D: Domain> {
    /// Shared definition identity is distinct from an independently initialized owner.
    pub(crate) node: Arc<ObjectNode>,
    /// Per-handle requirements intersect when aliases are collected.
    pub(crate) domains: DomainSet,
    marker: PhantomData<D>,
    /// Hard first binding never casts an existing input.
    pub(crate) representation: Option<&'static str>,
    /// Physical format requirement is distinct from numerical representation equality.
    pub(crate) storage: Option<super::Storage>,
    /// Lifetime bounds remain requirements on every initialized value and later write.
    pub(crate) integer_bounds: Option<IntegerBounds>,
}

/// Mathematical shape and meaning used by scalar and container frontends.
#[derive(Debug)]
pub(crate) struct ObjectNode {
    /// Aliases share one optional live numerical owner independently of immutable recipe data.
    pub(crate) materialized:
        OnceLock<crate::execution::Materialization<crate::execution::ReadyObject>>,
    /// Order-zero scalars have no axes and exactly one element.
    pub(crate) axes: Arc<[Axis]>,
    /// Numerical meaning, with no execution controller or backend handle.
    pub(crate) expression: ObjectExpression,
    /// Literal/native facts survive every erased descriptor and alias.
    pub(crate) domain: DomainKind,
}

/// Definition dependencies retain owned identities rather than construction borrows.
#[derive(Debug)]
pub(crate) enum ObjectExpression {
    /// A declared input whose source must be bound before preparation can succeed.
    Input(super::Declaration),
    /// Exact literal is interpreted directly in the eventual representation.
    Literal(Arc<str>),
    /// Typed immutable input cannot be silently converted.
    Native(NativeValues),
    /// A lowered mathematical operation may connect distinct domains explicitly.
    Primitive(super::PrimitiveNode),
    /// Entrywise addition ties operand and result representations.
    Addition(ObjectDefinition<Inferred>, ObjectDefinition<Inferred>),
    /// A scalar initializer fills an independent destination when executed.
    Broadcast(ObjectDefinition<Inferred>),
    /// A metadata-only alias; this is not an independent numerical copy.
    #[cfg(feature = "tensor")]
    View(ObjectDefinition<Inferred>, ResolvedSelection),
    /// Reduces every entry in logical order into an order-zero scalar.
    #[cfg(feature = "tensor")]
    Sum(ObjectDefinition<Inferred>),
}

impl ObjectNode {
    /// Ordinary definition construction allocates no separate runtime holder.
    /// A live transition creates it once, shared by every alias of this node.
    pub(crate) fn materialization(
        &self,
    ) -> &crate::execution::Materialization<crate::execution::ReadyObject> {
        self.materialized.get_or_init(Default::default)
    }
}

impl<D: Domain> ObjectDefinition<D> {
    /// Moves only descriptor metadata; numerical payload and graph identity are unchanged.
    pub(crate) fn into_inferred(self) -> ObjectDefinition<Inferred> {
        ObjectDefinition {
            node: self.node,
            domains: self.domains,
            marker: PhantomData,
            representation: self.representation,
            storage: self.storage,
            integer_bounds: self.integer_bounds,
        }
    }
    /// Erases only frontend metadata; the numerical graph and its identity stay shared.
    pub(crate) fn inferred(&self) -> ObjectDefinition<Inferred> {
        ObjectDefinition {
            node: Arc::clone(&self.node),
            domains: self.domains,
            marker: PhantomData,
            representation: self.representation,
            storage: self.storage,
            integer_bounds: self.integer_bounds,
        }
    }
    /// Narrows admissibility without changing source facts or numerical values.
    pub(crate) fn in_domain<E: Domain>(&self) -> Result<ObjectDefinition<E>> {
        Ok(ObjectDefinition {
            node: Arc::clone(&self.node),
            domains: self
                .domains
                .intersection(DomainKind::of::<E>()?.admissible())?,
            marker: PhantomData,
            representation: self.representation,
            storage: self.storage,
            integer_bounds: self.integer_bounds,
        })
    }
    /// Adds an operation constraint at the object boundary, never per element.
    pub(crate) fn with_domains(mut self, domains: DomainSet) -> Result<Self> {
        self.domains = self.domains.intersection(domains)?;
        Ok(self)
    }
    /// Declares the required mathematical signature without allocating or inventing values.
    pub(crate) fn input(axes: Arc<[Axis]>) -> Result<Self> {
        Self::new(axes, ObjectExpression::Input(super::Declaration::default()))
    }
    /// Describes a mathematical primitive without running its numerical lowering.
    pub(crate) fn primitive(
        axes: Arc<[Axis]>,
        inputs: Vec<crate::preparation::CapturedObject>,
        operation: impl super::Primitive + 'static,
    ) -> Result<Self> {
        Self::new(
            axes,
            ObjectExpression::Primitive(super::PrimitiveNode {
                operation: Arc::new(operation),
                inputs,
            }),
        )
    }
    /// Describes checked same-domain binary arithmetic, retaining operand identities.
    pub(crate) fn binary(
        &self,
        right: &Self,
        operation: super::BinaryArithmetic,
        scalar_right: bool,
    ) -> Result<Self> {
        if scalar_right {
            if !right.axes().is_empty() {
                return Err(Error::new(
                    ErrorKind::Indices,
                    "scalar action requires an order-zero right operand",
                ));
            }
        } else {
            compatible_axes(self.axes(), right.axes())?;
        }
        Self::primitive(
            Arc::clone(&self.node.axes),
            vec![
                crate::preparation::CapturedObject::new(self.clone()),
                crate::preparation::CapturedObject::new(right.clone()),
            ],
            crate::preparation::BinaryPrimitive {
                operation,
                scalar_right,
            },
        )?
        .with_domains(operation.domains())
    }
    /// Describes checked unary arithmetic without materializing values.
    pub(crate) fn unary(&self, operation: super::UnaryArithmetic) -> Result<Self> {
        Self::primitive(
            Arc::clone(&self.node.axes),
            vec![crate::preparation::CapturedObject::new(self.clone())],
            crate::preparation::UnaryPrimitive(operation),
        )?
        .with_domains(operation.domains())
    }
    /// A supplied destination can explicitly select the Real codomain of a magnitude.
    pub(crate) fn unary_for_destination(&self, operation: super::UnaryArithmetic) -> Result<Self> {
        Self::primitive(
            Arc::clone(&self.node.axes),
            vec![crate::preparation::CapturedObject::new(self.clone())],
            crate::preparation::DestinationUnary(operation),
        )
    }
    /// Copies numerical values rather than sharing a mutable owner.
    pub(crate) fn independent_copy(&self) -> Result<Self> {
        Self::primitive(
            Arc::clone(&self.node.axes),
            vec![crate::preparation::CapturedObject::new(self.clone())],
            crate::preparation::CopyPrimitive,
        )
    }
    /// Explicit conversion creates a distinct result and never rebinds an operand.
    pub(crate) fn converted<T: Representation>(
        &self,
        exact: bool,
    ) -> Result<ObjectDefinition<T::Domain>> {
        ObjectDefinition::primitive(
            Arc::clone(&self.node.axes),
            vec![crate::preparation::CapturedObject::new(self.clone())],
            crate::preparation::CastPrimitive::new::<T>(exact),
        )?
        .with_representation::<T>()
    }
    /// Constructs a well-shaped definition, without allocating numerical payload.
    pub(crate) fn new(axes: Arc<[Axis]>, expression: ObjectExpression) -> Result<Self> {
        validate_axes(&axes)?;
        Ok(Self {
            node: Arc::new(ObjectNode {
                materialized: Default::default(),
                axes,
                expression,
                domain: DomainKind::of::<D>()?,
            }),
            domains: DomainSet::ALL,
            marker: PhantomData,
            representation: None,
            storage: None,
            integer_bounds: None,
        })
    }
    /// Exact scalar token construction is validated by the literal macro/preparer.
    pub(crate) fn literal(text: Arc<str>) -> Self {
        Self::new(Arc::from([]), ObjectExpression::Literal(text))
            .expect("empty scalar signature is valid")
    }
    /// Borrows mathematical argument domains, never byte strides.
    pub(crate) fn axes(&self) -> &[Axis] {
        &self.node.axes
    }
    /// Describes the same mathematical operation for scalar and tensor frontends.
    pub(crate) fn addition(&self, right: &Self) -> Result<Self> {
        compatible_axes(self.axes(), right.axes())?;
        Self::new(
            Arc::clone(&self.node.axes),
            ObjectExpression::Addition(self.inferred(), right.inferred()),
        )?
        .with_domains(DomainSet::NUMERIC)
    }
    /// Resolves a view while retaining the source's actual index labels.
    #[cfg(feature = "tensor")]
    pub(crate) fn view(&self, selection: Selection) -> Result<Self> {
        let selection = selection.resolve(self.axes())?;
        // Inherited bounds are derived by the binder. Keep the new view's own
        // declaration separate so it can state a stricter regional requirement.
        Self::new(
            Arc::clone(&selection.axes),
            ObjectExpression::View(self.inferred(), selection),
        )
    }
    /// Declares a same-representation sum into a mathematical scalar.
    #[cfg(feature = "tensor")]
    pub(crate) fn sum(&self) -> Self {
        let mut result = Self::new(Arc::from([]), ObjectExpression::Sum(self.inferred()))
            .expect("empty scalar signature is valid");
        result.domains = DomainSet::NUMERIC;
        result
    }
    /// Adds a hard constraint without changing already represented source values.
    pub(crate) fn with_representation<R: Representation>(mut self) -> Result<Self> {
        let name = std::any::type_name::<R>();
        if self.representation.is_some_and(|existing| existing != name) {
            return Err(Error::new(
                ErrorKind::Representation,
                "conflicting first-binding constraints on the same definition",
            ));
        }
        self.representation = Some(name);
        Ok(self)
    }
    /// A physical binding may be constrained once; aliases share its owner requirement.
    #[cfg(feature = "tensor")]
    pub(crate) fn with_storage(mut self, storage: super::Storage) -> Result<Self> {
        if self.storage.is_some_and(|existing| existing != storage) {
            return Err(Error::new(
                ErrorKind::Representation,
                "conflicting storage requirements on the same definition",
            ));
        }
        self.storage = Some(storage);
        Ok(self)
    }
    /// Adds a lifetime requirement; aliases cannot independently rebind one object.
    pub(crate) fn with_integer_bounds(mut self, bounds: IntegerBounds) -> Result<Self> {
        if self
            .integer_bounds
            .is_some_and(|existing| existing != bounds)
        {
            return Err(Error::new(
                ErrorKind::Domain,
                "conflicting lifetime bounds on the same object",
            ));
        }
        self.integer_bounds = Some(bounds);
        self.domains = self
            .domains
            .intersection(DomainKind::Integer.admissible())?;
        Ok(self)
    }
}
