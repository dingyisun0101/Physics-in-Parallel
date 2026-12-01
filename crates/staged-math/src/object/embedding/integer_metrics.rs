/// Explicit Real codomains admit integer metrics without selecting precision in definitions.
macro_rules! integer_metrics {($object:ident; $($method:ident($($argument:ident:$kind:ty),*)=>$result:ty),* $(,)?)=>{$(
    impl crate::ResultWriter<&$object<crate::domain::Integer>,crate::CodomainDestination<crate::NewObject,crate::domain::Real>> {
        #[doc=concat!("Computes ",stringify!($method)," after explicit Integer-to-Real inclusion; unbound results retain the usual field first-binding rules.")]
        pub fn $method(self,$($argument:$kind),*)->crate::Result<$result> {
            let real=self.source.metric_in_real_domain()?;
            crate::ResultWriter{source:&real,destination:crate::NewObject.codomain::<crate::domain::Real>()}.$method($($argument),*)
        }
    }
    impl crate::ResultWriter<$object<crate::domain::Integer>,crate::CodomainDestination<crate::NewObject,crate::domain::Real>> {
        #[doc=concat!("Consumes for ",stringify!($method),"; failure returns the original Integer owner or definition.")]
        pub fn $method(self,$($argument:$kind),*)->std::result::Result<$result,Box<crate::OperationFailure<$object<crate::domain::Integer>>>> {
            crate::ResultWriter{source:&self.source,destination:self.destination}.$method($($argument),*)
                .map_err(|error|Box::new(crate::OperationFailure::new(error,self.source)))
        }
    }
)*};}
pub(crate) use integer_metrics;
