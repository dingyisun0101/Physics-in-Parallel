//! Shared factorization and extraction controllers, independent of public owners.
use super::*;
/// A shared immutable dependency; aliases retain factors without copying numerical arrays.
#[derive(Debug)]
pub(in crate::algorithm::linear_algebra) struct FactorizePrimitive {
    pub(in crate::algorithm::linear_algebra) method: Method,
    pub(in crate::algorithm::linear_algebra) maximum_iterations: usize,
}
impl crate::object::Primitive for FactorizePrimitive {
    fn name(&self) -> &'static str {
        "factorization snapshot"
    }
    fn binding(&self) -> crate::object::BindingRelation {
        crate::object::BindingRelation::SameRepresentation
    }
    fn result_domains(&self) -> crate::domain::DomainSet {
        if self.method == Method::Eigen {
            crate::domain::DomainKind::Complex.admissible()
        } else {
            crate::domain::DomainSet::FIELD
        }
    }
    fn is_run_snapshot(&self) -> bool {
        true
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<crate::object::PreparedPrimitive> {
        if output.storage != crate::object::Storage::Dense
            || inputs[0].storage != crate::object::Storage::Dense
        {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "dense factorization requires an explicit independent copy into dense storage",
            ));
        }
        let metadata = FactorMetadata {
            source: inputs[0].clone(),
            method: self.method,
            maximum_iterations: self.maximum_iterations,
        };
        let length = crate::domain::validate_axes(&output.axes)?;
        Ok(Box::new(move |context, inputs| {
            Ok(ResidentStorage::from_run_snapshot(
                factorize(context, inputs[0], &metadata)?,
                length,
            ))
        }))
    }
}
/// Deferred solve reads one already materialized factor dependency.
#[derive(Debug)]
pub(in crate::algorithm::linear_algebra) struct FactorSolvePrimitive {
    pub(in crate::algorithm::linear_algebra) least_squares: bool,
}
impl crate::object::Primitive for FactorSolvePrimitive {
    fn result_domains(&self) -> crate::domain::DomainSet {
        crate::domain::DomainSet::FIELD
    }

    fn name(&self) -> &'static str {
        "linear solve"
    }
    fn binding(&self) -> crate::object::BindingRelation {
        crate::object::BindingRelation::SameRepresentation
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        inputs: &[ObjectMetadata],
    ) -> Result<crate::object::PreparedPrimitive> {
        if output.storage != crate::object::Storage::Dense
            || inputs
                .iter()
                .any(|input| input.storage != crate::object::Storage::Dense)
        {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "dense linear solve requires explicitly dense operands and result storage",
            ));
        }
        let output = output.clone();
        let least_squares = self.least_squares;
        Ok(Box::new(move |context, inputs| {
            let factors = inputs[0].storage.run_snapshot::<FactorValue>()?;
            Ok(solve(context, factors, inputs[1], &output, least_squares)?.storage)
        }))
    }
}

#[derive(Debug)]
pub(in crate::algorithm::linear_algebra) struct ComponentPrimitive {
    pub(in crate::algorithm::linear_algebra) piece: Piece,
    pub(in crate::algorithm::linear_algebra) real_component: bool,
}
impl crate::object::Primitive for ComponentPrimitive {
    fn name(&self) -> &'static str {
        "factor component"
    }
    fn binding(&self) -> crate::object::BindingRelation {
        if self.real_component {
            crate::object::BindingRelation::ComponentWidths
        } else {
            crate::object::BindingRelation::SameRepresentation
        }
    }
    fn result_domains(&self) -> crate::domain::DomainSet {
        if self.real_component {
            crate::domain::DomainKind::Real.admissible()
        } else {
            crate::domain::DomainSet::FIELD
        }
    }
    fn lower(
        &self,
        output: &ObjectMetadata,
        _: &[ObjectMetadata],
    ) -> Result<crate::object::PreparedPrimitive> {
        let output = output.clone();
        let piece = self.piece;
        Ok(Box::new(move |context, inputs| {
            let factors = inputs[0].storage.run_snapshot::<FactorValue>()?;
            Ok(component(context, factors, piece, &output)?.storage)
        }))
    }
}
