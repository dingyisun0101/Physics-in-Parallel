use super::ObjectDefinition;
use crate::{Result, domain::NumericDomain};
use std::sync::Arc;

impl ObjectDefinition<crate::domain::Inferred> {
    /// An explicit mathematical codomain supplies admissibility without inventing a source type.
    pub(crate) fn inclusion<E: NumericDomain>(&self) -> Result<ObjectDefinition<E>> {
        use crate::domain::{DomainKind, DomainSet};
        let sources = match DomainKind::of::<E>()? {
            DomainKind::Integer => DomainKind::Integer.admissible(),
            DomainKind::Real => DomainSet::ORDERED,
            DomainKind::Complex => DomainSet::NUMERIC,
            _ => {
                return Err(crate::Error::new(
                    crate::ErrorKind::Domain,
                    "canonical inclusion requires a numerical target domain",
                ));
            }
        };
        ObjectDefinition::primitive(
            Arc::clone(&self.node.axes),
            vec![crate::preparation::CapturedObject::new(
                self.clone().with_domains(sources)?,
            )],
            crate::preparation::DomainInclusion::new::<E>()?,
        )
    }
    /// Known equal domains keep operand identity; an authorized inclusion creates a new value.
    pub(crate) fn operand_inclusion<E: NumericDomain>(&self) -> Result<ObjectDefinition<E>> {
        let target = crate::domain::DomainKind::of::<E>()?;
        let known = if self.node.domain != crate::domain::DomainKind::Unresolved {
            Some(self.node.domain)
        } else if let crate::object::ObjectExpression::Native(values) = &self.node.expression {
            Some(crate::preparation::representation_domain(
                values.representation,
            )?)
        } else {
            self.domains.singleton()
        };
        if known == Some(target) {
            self.in_domain::<E>()
        } else {
            self.inclusion::<E>()
        }
    }
}

/// Shared domain-changing grammar; public wrappers keep their own layer and shape.
macro_rules! embedding_grammar {
    ($object:ident; $($method:ident => $operation:ident : $bound:ident),* $(,)?) => {
        crate::object::embedding_grammar!(@select $object; $($method => $operation : $bound),*);
    };
    (@select Scalar; $($method:ident => $operation:ident : $bound:ident),*) => {
        crate::object::embedding_grammar!(@emit Scalar, right, impl crate::scalar::ScalarOperand,
            [scalar]; $($method => $operation : $bound),*);
    };
    (@select $object:ident; $($method:ident => $operation:ident : $bound:ident),*) => {
        crate::object::embedding_grammar!(@emit $object, right, &$object, [object]; $($method => $operation : $bound),*);
    };
    (@normalize $right:ident [scalar]) => {let $right = crate::scalar::scalar_operand($right)?;};
    (@normalize $right:ident [object]) => {};
    (@emit $object:ident,$right:ident,$argument:ty,$normalize:tt; $($method:ident => $operation:ident : $bound:ident),*) => {
        impl<E: crate::domain::NumericDomain>
            crate::ResultWriter<&$object, crate::CodomainDestination<crate::NewObject,E>>
        {
            /// Defines an independent canonical domain embedding without choosing a machine width.
            pub fn domain_embedding(self)->crate::Result<$object> {
                Ok($object::from_definition(self.source.definition.inclusion::<E>()?))
            }
            $(
                #[doc=concat!("Defines ",stringify!($method)," in the explicitly requested mathematical domain; representation is bound during preparation.")]
                pub fn $method(self,$right:$argument)->crate::Result<$object>
                where E:crate::domain::$bound {
                    crate::object::embedding_grammar!(@normalize $right $normalize);
                    let left=self.source.definition.operand_inclusion::<E>()?;
                    let $right=$right.definition.operand_inclusion::<E>()?;
                    Ok($object::from_definition(left.binary(&$right,crate::object::BinaryArithmetic::$operation,false)?))
                }
            )*
            /// Defines a principal square root after explicit inclusion into the requested field.
            pub fn square_root(self)->crate::Result<$object> where E:crate::domain::FieldDomain {
                Ok($object::from_definition(self.source.definition.operand_inclusion::<E>()?.unary(crate::object::UnaryArithmetic::SquareRoot)?))
            }
        }
        impl<E: crate::domain::NumericDomain>
            crate::ResultWriter<$object, crate::CodomainDestination<crate::NewObject,E>>
        {
            /// Consumes the source definition on success; construction failure returns it unchanged.
            pub fn domain_embedding(self)->std::result::Result<$object,Box<crate::OperationFailure<$object>>> {
                crate::ResultWriter{source:&self.source,destination:self.destination}.domain_embedding()
                    .map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
            }
            $(
                #[doc=concat!("Consumes the source definition for ",stringify!($method),"; failure returns the original definition.")]
                pub fn $method(self,$right:$argument)->std::result::Result<$object,Box<crate::OperationFailure<$object>>>
                where E:crate::domain::$bound {
                    crate::ResultWriter{source:&self.source,destination:self.destination}.$method($right)
                        .map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
                }
            )*
            /// Consumes the source definition for a square root in the explicit field.
            pub fn square_root(self)->std::result::Result<$object,Box<crate::OperationFailure<$object>>> where E:crate::domain::FieldDomain {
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
        impl<E:crate::domain::NumericDomain>
            crate::ResultWriter<&$object,crate::CodomainDestination<crate::NewObject,E>>
        {
            /// Creates an independent object in the explicit domain, preserving existing field precision.
            pub fn domain_embedding(self)->crate::Result<$object> {
                let representation=crate::preparation::embedding_requirement::<E>(self.source.representation_name())?
                    .unwrap_or_else(crate::preparation::default_embedding_representation::<E>);
                self.source.embedded_as::<E>(representation)
            }
            $(
                #[doc=concat!("Computes ",stringify!($method)," in the explicit codomain; conflicting bound field widths are errors.")]
                pub fn $method(self,right:&$object)->crate::Result<$object>
                where E:crate::domain::$bound {
                    let representation=crate::preparation::embedding_representation::<E>(self.source.representation_name(),right.representation_name())?;
                    let left=self.source.embedded_as::<E>(representation)?;
                    let right=right.embedded_as::<E>(representation)?;
                    crate::ResultWriter{source:&left,destination:crate::NewObject}.$method(&right)
                }
            )*
            /// Computes a principal square root in the explicit field and fixed component precision.
            pub fn square_root(self)->crate::Result<$object> where E:crate::domain::FieldDomain {
                let embedded=self.domain_embedding()?;
                crate::ResultWriter{source:&embedded,destination:crate::NewObject}.square_root()
            }
        }
        impl<E:crate::domain::NumericDomain>
            crate::ResultWriter<$object,crate::CodomainDestination<crate::NewObject,E>>
        {
            /// Consumes on success; an embedding failure returns the original numerical owner.
            pub fn domain_embedding(self)->std::result::Result<$object,Box<crate::OperationFailure<$object>>> {
                crate::ResultWriter{source:&self.source,destination:self.destination}.domain_embedding()
                    .map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
            }
            $(
                #[doc=concat!("Consumes the source for ",stringify!($method),"; errors retain the unchanged original owner.")]
                pub fn $method(self,right:&$object)->std::result::Result<$object,Box<crate::OperationFailure<$object>>>
                where E:crate::domain::$bound {
                    crate::ResultWriter{source:&self.source,destination:self.destination}.$method(right)
                        .map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
                }
            )*
            /// Consumes on success; a failed square root returns the original owner.
            pub fn square_root(self)->std::result::Result<$object,Box<crate::OperationFailure<$object>>> where E:crate::domain::FieldDomain {
                crate::ResultWriter{source:&self.source,destination:self.destination}.square_root()
                    .map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
            }
        }
    };
}
pub(crate) use ready_embedding_grammar;
