use super::{ObjectDefinition, definition::ObjectNode};
use crate::{
    Result,
    domain::{EmbedsInto, NumericDomain},
};
use std::{
    any::{Any, TypeId},
    sync::Arc,
};
mod integer_metrics;
pub(crate) use integer_metrics::integer_metrics;

impl<D: NumericDomain> ObjectDefinition<D> {
    /// An explicit embedding creates an independent object; first binding remains unresolved.
    pub(crate) fn embedding<E: NumericDomain>(&self) -> Result<ObjectDefinition<E>>
    where
        D: EmbedsInto<E>,
    {
        ObjectDefinition::primitive(
            Arc::clone(&self.node.axes),
            vec![crate::preparation::CapturedObject::new(self.clone())],
            crate::preparation::DomainEmbedding::<D, E>::new(),
        )
    }

    /// Same-domain operands retain their identities and hard binding requirements.
    /// Different domains receive a new explicit embedding, never a projection.
    pub(crate) fn operand_in_domain<E: NumericDomain>(&self) -> Result<ObjectDefinition<E>>
    where
        D: EmbedsInto<E>,
    {
        if TypeId::of::<D>() == TypeId::of::<E>() {
            let erased: Arc<dyn Any + Send + Sync> = self.node.clone();
            let node = Arc::downcast::<ObjectNode<E>>(erased)
                .expect("equal domain types have equal node types");
            Ok(ObjectDefinition {
                node,
                representation: self.representation,
                storage: self.storage,
                integer_bounds: self.integer_bounds,
            })
        } else {
            self.embedding::<E>()
        }
    }
}

/// Shared domain-changing grammar; public wrappers keep their own layer and shape.
macro_rules! embedding_grammar {
    ($object:ident; $($method:ident => $operation:ident : $bound:ident),* $(,)?) => {
        impl<D: crate::domain::NumericDomain, E: crate::domain::NumericDomain>
            crate::ResultWriter<&$object<D>, crate::CodomainDestination<crate::NewObject,E>>
        where D: crate::domain::EmbedsInto<E> {
            /// Defines an independent canonical domain embedding without choosing a machine width.
            pub fn domain_embedding(self)->crate::Result<$object<E>> {
                Ok($object::from_definition(self.source.definition.embedding::<E>()?))
            }
            $(
                #[doc=concat!("Defines ",stringify!($method)," in the explicitly requested mathematical domain; representation is bound during preparation.")]
                pub fn $method<R>(self,right:&$object<R>)->crate::Result<$object<E>>
                where R:crate::domain::EmbedsInto<E>, E:crate::domain::$bound {
                    let left=self.source.definition.operand_in_domain::<E>()?;
                    let right=right.definition.operand_in_domain::<E>()?;
                    Ok($object::from_definition(left.binary(&right,crate::object::BinaryArithmetic::$operation,false)?))
                }
            )*
            /// Defines a principal square root after explicit inclusion into the requested field.
            pub fn square_root(self)->crate::Result<$object<E>> where E:crate::domain::FieldDomain {
                Ok($object::from_definition(self.source.definition.operand_in_domain::<E>()?.unary(crate::object::UnaryArithmetic::SquareRoot)?))
            }
        }
        impl<D: crate::domain::NumericDomain, E: crate::domain::NumericDomain>
            crate::ResultWriter<$object<D>, crate::CodomainDestination<crate::NewObject,E>>
        where D: crate::domain::EmbedsInto<E> {
            /// Consumes the source definition on success; construction failure returns it unchanged.
            pub fn domain_embedding(self)->std::result::Result<$object<E>,Box<crate::OperationFailure<$object<D>>>> {
                crate::ResultWriter{source:&self.source,destination:self.destination}.domain_embedding()
                    .map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
            }
            $(
                #[doc=concat!("Consumes the source definition for ",stringify!($method),"; failure returns the original definition.")]
                pub fn $method<R>(self,right:&$object<R>)->std::result::Result<$object<E>,Box<crate::OperationFailure<$object<D>>>>
                where R:crate::domain::EmbedsInto<E>, E:crate::domain::$bound {
                    crate::ResultWriter{source:&self.source,destination:self.destination}.$method(right)
                        .map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
                }
            )*
            /// Consumes the source definition for a square root in the explicit field.
            pub fn square_root(self)->std::result::Result<$object<E>,Box<crate::OperationFailure<$object<D>>>> where E:crate::domain::FieldDomain {
                crate::ResultWriter{source:&self.source,destination:self.destination}.square_root()
                    .map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
            }
        }
    };
}
pub(crate) use embedding_grammar;

/// Ready objects use the same codomain grammar while preserving all existing bindings.
macro_rules! ready_embedding_grammar {
    ($object:ident; $($method:ident : $bound:ident),* $(,)?) => {
        impl<D:crate::domain::NumericDomain,E:crate::domain::NumericDomain>
            crate::ResultWriter<&$object<D>,crate::CodomainDestination<crate::NewObject,E>>
        where D:crate::domain::EmbedsInto<E> {
            /// Creates an independent object in the explicit domain, preserving existing field precision.
            pub fn domain_embedding(self)->crate::Result<$object<E>> {
                let representation=crate::preparation::embedding_requirement::<D,E>(self.source.representation_name())
                    .unwrap_or_else(crate::preparation::default_embedding_representation::<E>);
                self.source.embedded_as::<E>(representation)
            }
            $(
                #[doc=concat!("Computes ",stringify!($method)," in the explicit codomain; conflicting bound field widths are errors.")]
                pub fn $method<R>(self,right:&$object<R>)->crate::Result<$object<E>>
                where R:crate::domain::EmbedsInto<E>,E:crate::domain::$bound {
                    let representation=crate::preparation::embedding_representation::<D,R,E>(self.source.representation_name(),right.representation_name())?;
                    let left=self.source.embedded_as::<E>(representation)?;
                    let right=right.embedded_as::<E>(representation)?;
                    crate::ResultWriter{source:&left,destination:crate::NewObject}.$method(&right)
                }
            )*
            /// Computes a principal square root in the explicit field and fixed component precision.
            pub fn square_root(self)->crate::Result<$object<E>> where E:crate::domain::FieldDomain {
                let embedded=self.domain_embedding()?;
                crate::ResultWriter{source:&embedded,destination:crate::NewObject}.square_root()
            }
        }
        impl<D:crate::domain::NumericDomain,E:crate::domain::NumericDomain>
            crate::ResultWriter<$object<D>,crate::CodomainDestination<crate::NewObject,E>>
        where D:crate::domain::EmbedsInto<E> {
            /// Consumes on success; an embedding failure returns the original numerical owner.
            pub fn domain_embedding(self)->std::result::Result<$object<E>,Box<crate::OperationFailure<$object<D>>>> {
                crate::ResultWriter{source:&self.source,destination:self.destination}.domain_embedding()
                    .map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
            }
            $(
                #[doc=concat!("Consumes the source for ",stringify!($method),"; errors retain the unchanged original owner.")]
                pub fn $method<R>(self,right:&$object<R>)->std::result::Result<$object<E>,Box<crate::OperationFailure<$object<D>>>>
                where R:crate::domain::EmbedsInto<E>,E:crate::domain::$bound {
                    crate::ResultWriter{source:&self.source,destination:self.destination}.$method(right)
                        .map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
                }
            )*
            /// Consumes on success; a failed square root returns the original owner.
            pub fn square_root(self)->std::result::Result<$object<E>,Box<crate::OperationFailure<$object<D>>>> where E:crate::domain::FieldDomain {
                crate::ResultWriter{source:&self.source,destination:self.destination}.square_root()
                    .map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
            }
        }
    };
}
pub(crate) use ready_embedding_grammar;
