//! Explicit mathematical codomains preserve the field's base lattice.
use super::{Field, FieldState};
use crate::{
    CodomainDestination, NewObject, OperationFailure, Result, ResultWriter, WriteResultTo,
    domain::{FieldDomain, NumericDomain, Real},
};

macro_rules! field_embeddings {
    ($object:ident) => {
        impl<E: NumericDomain> ResultWriter<&$object, CodomainDestination<NewObject, E>> {
            /// Embeds field values into the explicit codomain and retains their lattice.
            pub fn domain_embedding(self) -> Result<$object> {
                Ok($object {
                    topology: self.source.topology.clone(),
                    values: (&self.source.values)
                        .write_result_to(self.destination)
                        .domain_embedding()?,
                })
            }
            /// Computes a pointwise principal square root in the explicit codomain.
            pub fn square_root(self) -> Result<$object>
            where
                E: FieldDomain,
            {
                Ok($object {
                    topology: self.source.topology.clone(),
                    values: (&self.source.values)
                        .write_result_to(self.destination)
                        .square_root()?,
                })
            }
        }
        impl<E: NumericDomain> ResultWriter<$object, CodomainDestination<NewObject, E>> {
            /// Consumes the field for embedding; failure returns the unchanged source.
            pub fn domain_embedding(
                self,
            ) -> std::result::Result<$object, Box<OperationFailure<$object>>> {
                (&self.source)
                    .write_result_to(self.destination)
                    .domain_embedding()
                    .map_err(|error| Box::new(OperationFailure::new(error, self.source)))
            }
            /// Consumes the field for a square root; failure returns the unchanged source.
            pub fn square_root(self) -> std::result::Result<$object, Box<OperationFailure<$object>>>
            where
                E: FieldDomain,
            {
                (&self.source)
                    .write_result_to(self.destination)
                    .square_root()
                    .map_err(|error| Box::new(OperationFailure::new(error, self.source)))
            }
        }
    };
}
field_embeddings!(Field);
field_embeddings!(FieldState);

macro_rules! field_metric {
    ($object:ident; $($method:ident),*) => {$ (
        impl ResultWriter<&$object, CodomainDestination<NewObject, Real>> {
            #[doc = concat!("Computes pointwise ", stringify!($method), " in Real with unchanged component precision and lattice.")]
            pub fn $method(self) -> Result<$object> {
                Ok($object {
                    topology: self.source.topology.clone(),
                    values: (&self.source.values).write_result_to(self.destination).$method()?,
                })
            }
        }
        impl ResultWriter<$object, CodomainDestination<NewObject, Real>> {
            #[doc = concat!("Consumes the field for ", stringify!($method), "; failure returns the unchanged source.")]
            pub fn $method(self) -> std::result::Result<$object, Box<OperationFailure<$object>>> {
                (&self.source).write_result_to(self.destination).$method()
                    .map_err(|error| Box::new(OperationFailure::new(error, self.source)))
            }
        }
    )*};
}
field_metric!(Field; absolute_value, squared_magnitude);
field_metric!(FieldState; absolute_value, squared_magnitude);
