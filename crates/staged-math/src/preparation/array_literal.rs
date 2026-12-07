//! Literal arrays bind once and parse into final admitted storage only at initialization.
use super::{element::Element, general::failure, value::ObjectMetadata};
use crate::{
    Error, ErrorKind, Result,
    domain::DomainKind,
    object::{BindingRelation, PreparedPrimitive, Primitive},
    scalar::IntegerBounds,
};
use std::sync::Arc;

/// Exact ordered tokens, without an implicit native source format.
#[derive(Debug)]
pub(crate) struct ArrayLiteral {
    pub(crate) tokens: Arc<[String]>,
    pub(crate) domain: DomainKind,
}
impl Primitive for ArrayLiteral {
    fn name(&self) -> &'static str {
        "array literal initialization"
    }
    fn binding(&self) -> BindingRelation {
        BindingRelation::Independent
    }
    fn result_domains(&self) -> crate::domain::DomainSet {
        self.domain.admissible()
    }
    fn integer_bounds(&self, _: &[Option<IntegerBounds>]) -> Option<IntegerBounds> {
        if self.domain != DomainKind::Integer {
            return None;
        }
        let mut bounds = None;
        for token in self.tokens.iter() {
            let normalized = token.replace('_', "");
            let term = if normalized.starts_with('-') {
                let value = normalized.parse::<i128>().ok()?;
                IntegerBounds::inclusive(value..=value).ok()?
            } else {
                let value = normalized.parse::<u128>().ok()?;
                IntegerBounds::inclusive(value..=value).ok()?
            };
            bounds = Some(match bounds {
                None => term,
                Some(previous) => IntegerBounds::enclosing(previous, term)?,
            });
        }
        bounds.or_else(|| IntegerBounds::inclusive(0_u8..=0).ok())
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<PreparedPrimitive> {
        if !inputs.is_empty() || crate::domain::validate_axes(&output.axes)? != self.tokens.len() {
            return Err(Error::new(
                ErrorKind::Indices,
                "array literal cardinality does not match its declared axes",
            ));
        }
        macro_rules! select { ($($native:ty),*) => {$(
            if output.representation == std::any::type_name::<$native>() { return lower::<$native>(output, Arc::clone(&self.tokens)); }
        )*}; }
        select!(
            i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
        );
        Err(Error::new(
            ErrorKind::Domain,
            "array literals require the declared Integer or Real domain; use an explicit domain embedding",
        ))
    }
}

/// Concrete entry loops share the ordinary dense, sparse and packed output contract.
fn lower<R: Element>(output: &ObjectMetadata, tokens: Arc<[String]>) -> Result<PreparedPrimitive> {
    let axes = output.axes.clone();
    let storage = output.storage;
    Ok(Box::new(move |context, _| {
        produce_native!(R, context, storage, &axes, |values| {
            for (ordinal, token) in tokens.iter().enumerate() {
                let value = R::parse_literal(token).map_err(|error| {
                    failure(super::diagnostic::at_local_entry::<R>(
                        error,
                        "array literal initialization",
                        ordinal,
                        &axes,
                    ))
                })?;
                values.push_checked(value)?;
            }
            Ok(())
        })
    }))
}
