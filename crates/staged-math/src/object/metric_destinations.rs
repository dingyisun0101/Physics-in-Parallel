//! Intrinsic real-valued results take their codomain from an existing typed
//! destination, or explicitly from `NewObject.codomain::<Real>()`.

/// Shares ownership rules without importing a higher mathematical object layer.
#[cfg(feature = "tensor")]
macro_rules! metric_supplied {
    ([$($generic:tt)*] $domain:ty;$source:ident,$state:ident=>$output:ident,$output_state:ident,$update:ident;$mode:ident;$method:ident($($argument:ident:$kind:ty),*))=>{
        impl<$($generic)*> crate::ResultWriter<&$source,&mut $output> {
            /// Defines a real-valued result in the supplied object's fixed domain, indices and precision.
            pub fn $method(self,$($argument:$kind),*)->crate::Result<$update> {
                let values=crate::ResultWriter{source:self.source,destination:crate::NewObject.codomain::<crate::domain::Real>()}.$method($($argument),*)?;
                $update::from_assignment(self.destination,values)
            }
        }
        impl<$($generic)*> crate::ResultWriter<&$state,&mut $output_state> {
            /// Computes before writing; an existing field precision is preserved and never silently cast.
            pub fn $method(self,$($argument:$kind),*)->crate::Result<()> {
                let values=crate::object::metric_supplied!(@ready $mode,self,$method($($argument),*));
                self.destination.assign_result(&values)
            }
        }
    };
    (@ready field,$writer:ident,$method:ident($($argument:ident),*))=>{
        if crate::preparation::representation_domain($writer.source.representation_name())? == crate::domain::DomainKind::Integer {
            let real = $writer.source.metric_in_real_domain_as($writer.destination.representation_name())?;
            crate::ResultWriter{source:&real,destination:crate::NewObject.codomain::<crate::domain::Real>()}.$method($($argument),*)?
        } else {
            crate::ResultWriter{source:$writer.source,destination:crate::NewObject.codomain::<crate::domain::Real>()}.$method($($argument),*)?
        }
    };
    (@ready integer,$writer:ident,$method:ident($($argument:ident),*))=>{{
        // Integer introduces a new field representation. Bind it directly to the
        // explicit destination, avoiding a provisional f32 intermediate.
        let real=$writer.source.metric_in_real_domain_as($writer.destination.representation_name())?;
        crate::ResultWriter{source:&real,destination:crate::NewObject.codomain::<crate::domain::Real>()}.$method($($argument),*)?
    }};
}
/// Completes consuming forms for intrinsic real-valued mathematical results.
macro_rules! metric_owned {
    ([$($generic:tt)*] $domain:ty;$source:ident,$state:ident=>$output:ident,$output_state:ident;$method:ident($($argument:ident:$kind:ty),*))=>{
        crate::object::metric_owned!(@definition [$($generic)*] $domain;$source,$state=>$output,$output_state;$method($($argument:$kind),*));
        crate::object::metric_owned!(@state [$($generic)*] $domain;$source,$state=>$output,$output_state;$method($($argument:$kind),*));
    };
    (@definition [$($generic:tt)*] $domain:ty;$source:ident,$state:ident=>$output:ident,$output_state:ident;$method:ident($($argument:ident:$kind:ty),*))=>{
        impl<$($generic)*> crate::ResultWriter<$source,crate::CodomainDestination<crate::NewObject,crate::domain::Real>> {
            /// Consumes on success; a failed metric recovers the unchanged source definition.
            pub fn $method(self,$($argument:$kind),*)->std::result::Result<$output,Box<crate::OperationFailure<$source>>> {
                crate::ResultWriter{source:&self.source,destination:self.destination}.$method($($argument),*).map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
            }
        }
    };
    (@state [$($generic:tt)*] $domain:ty;$source:ident,$state:ident=>$output:ident,$output_state:ident;$method:ident($($argument:ident:$kind:ty),*))=>{
        impl<$($generic)*> crate::ResultWriter<$state,crate::CodomainDestination<crate::NewObject,crate::domain::Real>> {
            /// Consumes on success; numerical or binding failure recovers the original owner.
            pub fn $method(self,$($argument:$kind),*)->std::result::Result<$output_state,Box<crate::OperationFailure<$state>>> {
                crate::ResultWriter{source:&self.source,destination:self.destination}.$method($($argument),*).map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
            }
        }
    };
}
pub(crate) use metric_owned;
#[cfg(feature = "tensor")]
pub(crate) use metric_supplied;
