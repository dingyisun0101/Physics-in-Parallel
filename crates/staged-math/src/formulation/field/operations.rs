//! Pointwise field operations check topology once and use the ordinary tensor kernels.
use super::{Field, FieldState};
use crate::{
    NewObject, OperationFailure, Result, ResultWriter, ThisObject, WriteResultTo,
    scalar::ScalarState, structure::CartesianLattice, tensor::TensorUpdate,
};

fn compatible_lattices(left: &CartesianLattice, right: &CartesianLattice) -> Result<()> {
    super::compatible_value_axes(left.axes(), right.axes())?;
    if left.periodic_axes() != right.periodic_axes() {
        return Err(crate::Error::new(
            crate::ErrorKind::Indices,
            "pointwise field operations require equal lattice periodicity",
        ));
    }
    Ok(())
}

macro_rules! field_ownership {
    ($object:ident) => {
        impl<Destination> WriteResultTo<Destination> for $object {
            type Writer = ResultWriter<Self, Destination>;
            fn write_result_to(self, destination: Destination) -> Self::Writer {
                ResultWriter {
                    source: self,
                    destination,
                }
            }
        }
    };
}
field_ownership!(Field);
field_ownership!(FieldState);

macro_rules! unary_operations {
    ($object:ident, $mutation:ty; $($method:ident: $bound:ident),* $(,)?) => {$ (
        impl ResultWriter<&$object, NewObject> {
            #[doc = concat!("Applies ", stringify!($method), " pointwise and preserves the lattice.")]
            pub fn $method(self) -> Result<$object> {
                Ok($object {
                    topology: self.source.topology.clone(),
                    values: (&self.source.values).write_result_to(NewObject).$method()?,
                })
            }
        }
        impl ResultWriter<$object, NewObject> {
            #[doc = concat!("Consumes the field for ", stringify!($method), "; failure returns the unchanged source.")]
            pub fn $method(self) -> std::result::Result<$object, Box<OperationFailure<$object>>> {
                (&self.source).write_result_to(NewObject).$method()
                    .map_err(|error| Box::new(OperationFailure::new(error, self.source)))
            }
        }
        impl ResultWriter<&mut $object, ThisObject> {
            #[doc = concat!("Applies ", stringify!($method), " to the existing field without rebinding it.")]
            pub fn $method(self) -> Result<$mutation> {
                (&mut self.source.values).write_result_to(ThisObject).$method()
            }
        }
        impl ResultWriter<&$object, &mut $object> {
            #[doc = concat!("Writes pointwise ", stringify!($method), " into a field with the same lattice.")]
            pub fn $method(self) -> Result<$mutation> {
                compatible_lattices(&self.source.topology, &self.destination.topology)?;
                (&self.source.values).write_result_to(&mut self.destination.values).$method()
            }
        }
    )*};
}
unary_operations!(Field, TensorUpdate;
    negation: NumericDomain, conjugation: NumericDomain,
    absolute_value: OrderedNumericDomain, squared_magnitude: OrderedNumericDomain,
    square_root: FieldDomain,
);
unary_operations!(FieldState, ();
    negation: NumericDomain, conjugation: NumericDomain,
    absolute_value: OrderedNumericDomain, squared_magnitude: OrderedNumericDomain,
    square_root: FieldDomain,
);

macro_rules! binary_operations {
    ($object:ident, $mutation:ty; $($method:ident => $tensor_method:ident: $bound:ident),* $(,)?) => {$ (
        impl ResultWriter<&$object, NewObject> {
            #[doc = concat!("Computes pointwise ", stringify!($method), " on fields with the same lattice.")]
            pub fn $method(self, right: &$object) -> Result<$object> {
                compatible_lattices(&self.source.topology, &right.topology)?;
                Ok($object {
                    topology: self.source.topology.clone(),
                    values: (&self.source.values).write_result_to(NewObject).$tensor_method(&right.values)?,
                })
            }
        }
        impl ResultWriter<$object, NewObject> {
            #[doc = concat!("Consumes the field for ", stringify!($method), "; failure returns the unchanged source.")]
            pub fn $method(self, right: &$object) -> std::result::Result<$object, Box<OperationFailure<$object>>> {
                (&self.source).write_result_to(NewObject).$method(right)
                    .map_err(|error| Box::new(OperationFailure::new(error, self.source)))
            }
        }
        impl ResultWriter<&mut $object, ThisObject> {
            #[doc = concat!("Applies pointwise ", stringify!($method), " to this field with unchanged lattice and binding.")]
            pub fn $method(self, right: &$object) -> Result<$mutation> {
                compatible_lattices(&self.source.topology, &right.topology)?;
                (&mut self.source.values).write_result_to(ThisObject).$tensor_method(&right.values)
            }
        }
        impl ResultWriter<&$object, &mut $object> {
            #[doc = concat!("Writes pointwise ", stringify!($method), " into a compatible existing field.")]
            pub fn $method(self, right: &$object) -> Result<$mutation> {
                compatible_lattices(&self.source.topology, &right.topology)?;
                compatible_lattices(&self.source.topology, &self.destination.topology)?;
                (&self.source.values).write_result_to(&mut self.destination.values).$tensor_method(&right.values)
            }
        }
    )*};
}
binary_operations!(Field, TensorUpdate;
    field_addition => tensor_addition: NumericDomain,
    field_subtraction => tensor_subtraction: NumericDomain,
    hadamard_product => hadamard_product: NumericDomain,
    entrywise_division => entrywise_division: FieldDomain,
);
binary_operations!(FieldState, ();
    field_addition => tensor_addition: NumericDomain,
    field_subtraction => tensor_subtraction: NumericDomain,
    hadamard_product => hadamard_product: NumericDomain,
    entrywise_division => entrywise_division: FieldDomain,
);

macro_rules! scalar_operations {
    ($object:ident, $scalar:ty, $mutation:ty; $($method:ident: $bound:ident),* $(,)?) => {$ (
        impl ResultWriter<&$object, NewObject> {
            #[doc = concat!("Applies ", stringify!($method), " to every value while preserving the lattice.")]
            pub fn $method(self, scalar: $scalar) -> Result<$object> {
                Ok($object {
                    topology: self.source.topology.clone(),
                    values: (&self.source.values).write_result_to(NewObject).$method(scalar)?,
                })
            }
        }
        impl ResultWriter<$object, NewObject> {
            #[doc = concat!("Consumes the field for ", stringify!($method), "; failure returns the unchanged source.")]
            pub fn $method(self, scalar: $scalar) -> std::result::Result<$object, Box<OperationFailure<$object>>> {
                (&self.source).write_result_to(NewObject).$method(scalar)
                    .map_err(|error| Box::new(OperationFailure::new(error, self.source)))
            }
        }
        impl ResultWriter<&mut $object, ThisObject> {
            #[doc = concat!("Applies ", stringify!($method), " to this field without changing its binding.")]
            pub fn $method(self, scalar: $scalar) -> Result<$mutation> {
                (&mut self.source.values).write_result_to(ThisObject).$method(scalar)
            }
        }
        impl ResultWriter<&$object, &mut $object> {
            #[doc = concat!("Writes ", stringify!($method), " into a field with the same lattice.")]
            pub fn $method(self, scalar: $scalar) -> Result<$mutation> {
                compatible_lattices(&self.source.topology, &self.destination.topology)?;
                (&self.source.values).write_result_to(&mut self.destination.values).$method(scalar)
            }
        }
    )*};
}
scalar_operations!(Field, impl crate::scalar::ScalarOperand, TensorUpdate;
    scalar_addition: NumericDomain, scalar_multiplication: NumericDomain, scalar_division: FieldDomain,
);
scalar_operations!(FieldState, &ScalarState, ();
    scalar_addition: NumericDomain, scalar_multiplication: NumericDomain, scalar_division: FieldDomain,
);
