//! Ranked API forwarding preserves shape invariants and the shared tensor implementation.
macro_rules! ranked_operations{($object:ident,$state:ident,$update:ident)=>{
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&$object<D>,crate::NewObject>{
    #[doc="Describes tensor subtraction with checked logical indices."]
    pub fn tensor_subtraction(self,right:&$object<D>)->crate::Result<$object<D>>{Ok($object{tensor:crate::ResultWriter{source:&self.source.tensor,destination:crate::NewObject}.tensor_subtraction(&right.tensor)?})}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&mut $object<D>,crate::ThisObject>{
    #[doc="Describes a retained update for tensor subtraction with checked logical indices."]
    pub fn tensor_subtraction(self,right:&$object<D>)->crate::Result<$update<D>>{Ok($update{tensor:crate::ResultWriter{source:&mut self.source.tensor,destination:crate::ThisObject}.tensor_subtraction(&right.tensor)?})}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&$object<D>,&mut $object<D>>{
    #[doc="Describes a supplied destination for tensor subtraction with checked logical indices."]
    pub fn tensor_subtraction(self,right:&$object<D>)->crate::Result<$update<D>>{Ok($update{tensor:crate::ResultWriter{source:&self.source.tensor,destination:&mut self.destination.tensor}.tensor_subtraction(&right.tensor)?})}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&$object<D>,crate::NewObject>{
    #[doc="Describes tensor multiplication with checked logical indices."]
    pub fn tensor_multiplication(self,right:&$object<D>)->crate::Result<$object<D>>{Ok($object{tensor:crate::ResultWriter{source:&self.source.tensor,destination:crate::NewObject}.tensor_multiplication(&right.tensor)?})}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&mut $object<D>,crate::ThisObject>{
    #[doc="Describes a retained update for tensor multiplication with checked logical indices."]
    pub fn tensor_multiplication(self,right:&$object<D>)->crate::Result<$update<D>>{Ok($update{tensor:crate::ResultWriter{source:&mut self.source.tensor,destination:crate::ThisObject}.tensor_multiplication(&right.tensor)?})}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&$object<D>,&mut $object<D>>{
    #[doc="Describes a supplied destination for tensor multiplication with checked logical indices."]
    pub fn tensor_multiplication(self,right:&$object<D>)->crate::Result<$update<D>>{Ok($update{tensor:crate::ResultWriter{source:&self.source.tensor,destination:&mut self.destination.tensor}.tensor_multiplication(&right.tensor)?})}
}
impl<D:crate::domain::FieldDomain> crate::ResultWriter<&$object<D>,crate::NewObject>{
    #[doc="Describes tensor division with checked logical indices."]
    pub fn tensor_division(self,right:&$object<D>)->crate::Result<$object<D>>{Ok($object{tensor:crate::ResultWriter{source:&self.source.tensor,destination:crate::NewObject}.tensor_division(&right.tensor)?})}
}
impl<D:crate::domain::FieldDomain> crate::ResultWriter<&mut $object<D>,crate::ThisObject>{
    #[doc="Describes a retained update for tensor division with checked logical indices."]
    pub fn tensor_division(self,right:&$object<D>)->crate::Result<$update<D>>{Ok($update{tensor:crate::ResultWriter{source:&mut self.source.tensor,destination:crate::ThisObject}.tensor_division(&right.tensor)?})}
}
impl<D:crate::domain::FieldDomain> crate::ResultWriter<&$object<D>,&mut $object<D>>{
    #[doc="Describes a supplied destination for tensor division with checked logical indices."]
    pub fn tensor_division(self,right:&$object<D>)->crate::Result<$update<D>>{Ok($update{tensor:crate::ResultWriter{source:&self.source.tensor,destination:&mut self.destination.tensor}.tensor_division(&right.tensor)?})}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&$object<D>,crate::NewObject>{
    #[doc="Describes negation with checked logical indices."]
    pub fn negation(self)->crate::Result<$object<D>>{Ok($object{tensor:crate::ResultWriter{source:&self.source.tensor,destination:crate::NewObject}.negation()?})}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&mut $object<D>,crate::ThisObject>{
    #[doc="Describes a retained update for negation with checked logical indices."]
    pub fn negation(self)->crate::Result<$update<D>>{Ok($update{tensor:crate::ResultWriter{source:&mut self.source.tensor,destination:crate::ThisObject}.negation()?})}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&$object<D>,&mut $object<D>>{
    #[doc="Describes a supplied destination for negation with checked logical indices."]
    pub fn negation(self)->crate::Result<$update<D>>{Ok($update{tensor:crate::ResultWriter{source:&self.source.tensor,destination:&mut self.destination.tensor}.negation()?})}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&$object<D>,crate::NewObject>{
    #[doc="Describes conjugation with checked logical indices."]
    pub fn conjugation(self)->crate::Result<$object<D>>{Ok($object{tensor:crate::ResultWriter{source:&self.source.tensor,destination:crate::NewObject}.conjugation()?})}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&mut $object<D>,crate::ThisObject>{
    #[doc="Describes a retained update for conjugation with checked logical indices."]
    pub fn conjugation(self)->crate::Result<$update<D>>{Ok($update{tensor:crate::ResultWriter{source:&mut self.source.tensor,destination:crate::ThisObject}.conjugation()?})}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&$object<D>,&mut $object<D>>{
    #[doc="Describes a supplied destination for conjugation with checked logical indices."]
    pub fn conjugation(self)->crate::Result<$update<D>>{Ok($update{tensor:crate::ResultWriter{source:&self.source.tensor,destination:&mut self.destination.tensor}.conjugation()?})}
}
impl<D:crate::domain::OrderedNumericDomain> crate::ResultWriter<&$object<D>,crate::NewObject>{
    #[doc="Describes absolute value with checked logical indices."]
    pub fn absolute_value(self)->crate::Result<$object<D>>{Ok($object{tensor:crate::ResultWriter{source:&self.source.tensor,destination:crate::NewObject}.absolute_value()?})}
}
impl<D:crate::domain::OrderedNumericDomain> crate::ResultWriter<&mut $object<D>,crate::ThisObject>{
    #[doc="Describes a retained update for absolute value with checked logical indices."]
    pub fn absolute_value(self)->crate::Result<$update<D>>{Ok($update{tensor:crate::ResultWriter{source:&mut self.source.tensor,destination:crate::ThisObject}.absolute_value()?})}
}
impl<D:crate::domain::OrderedNumericDomain> crate::ResultWriter<&$object<D>,&mut $object<D>>{
    #[doc="Describes a supplied destination for absolute value with checked logical indices."]
    pub fn absolute_value(self)->crate::Result<$update<D>>{Ok($update{tensor:crate::ResultWriter{source:&self.source.tensor,destination:&mut self.destination.tensor}.absolute_value()?})}
}
impl<D:crate::domain::FieldDomain> crate::ResultWriter<&$object<D>,crate::NewObject>{
    #[doc="Describes square root with checked logical indices."]
    pub fn square_root(self)->crate::Result<$object<D>>{Ok($object{tensor:crate::ResultWriter{source:&self.source.tensor,destination:crate::NewObject}.square_root()?})}
}
impl<D:crate::domain::FieldDomain> crate::ResultWriter<&mut $object<D>,crate::ThisObject>{
    #[doc="Describes a retained update for square root with checked logical indices."]
    pub fn square_root(self)->crate::Result<$update<D>>{Ok($update{tensor:crate::ResultWriter{source:&mut self.source.tensor,destination:crate::ThisObject}.square_root()?})}
}
impl<D:crate::domain::FieldDomain> crate::ResultWriter<&$object<D>,&mut $object<D>>{
    #[doc="Describes a supplied destination for square root with checked logical indices."]
    pub fn square_root(self)->crate::Result<$update<D>>{Ok($update{tensor:crate::ResultWriter{source:&self.source.tensor,destination:&mut self.destination.tensor}.square_root()?})}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&$state<D>,crate::NewObject>{
    #[doc="Executes tensor addition while preserving shape and representation."]
    pub fn tensor_addition(self,right:&$state<D>)->crate::Result<$state<D>>{Ok($state{tensor:crate::ResultWriter{source:&self.source.tensor,destination:crate::NewObject}.tensor_addition(&right.tensor)?})}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&mut $state<D>,crate::ThisObject>{
    #[doc="Executes in place tensor addition while preserving shape and representation."]
    pub fn tensor_addition(self,right:&$state<D>)->crate::Result<()>{crate::ResultWriter{source:&mut self.source.tensor,destination:crate::ThisObject}.tensor_addition(&right.tensor)}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&$state<D>,&mut $state<D>>{
    #[doc="Executes into an existing destination tensor addition while preserving shape and representation."]
    pub fn tensor_addition(self,right:&$state<D>)->crate::Result<()>{crate::ResultWriter{source:&self.source.tensor,destination:&mut self.destination.tensor}.tensor_addition(&right.tensor)}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&$state<D>,crate::NewObject>{
    #[doc="Executes tensor subtraction while preserving shape and representation."]
    pub fn tensor_subtraction(self,right:&$state<D>)->crate::Result<$state<D>>{Ok($state{tensor:crate::ResultWriter{source:&self.source.tensor,destination:crate::NewObject}.tensor_subtraction(&right.tensor)?})}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&mut $state<D>,crate::ThisObject>{
    #[doc="Executes in place tensor subtraction while preserving shape and representation."]
    pub fn tensor_subtraction(self,right:&$state<D>)->crate::Result<()>{crate::ResultWriter{source:&mut self.source.tensor,destination:crate::ThisObject}.tensor_subtraction(&right.tensor)}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&$state<D>,&mut $state<D>>{
    #[doc="Executes into an existing destination tensor subtraction while preserving shape and representation."]
    pub fn tensor_subtraction(self,right:&$state<D>)->crate::Result<()>{crate::ResultWriter{source:&self.source.tensor,destination:&mut self.destination.tensor}.tensor_subtraction(&right.tensor)}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&$state<D>,crate::NewObject>{
    #[doc="Executes tensor multiplication while preserving shape and representation."]
    pub fn tensor_multiplication(self,right:&$state<D>)->crate::Result<$state<D>>{Ok($state{tensor:crate::ResultWriter{source:&self.source.tensor,destination:crate::NewObject}.tensor_multiplication(&right.tensor)?})}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&mut $state<D>,crate::ThisObject>{
    #[doc="Executes in place tensor multiplication while preserving shape and representation."]
    pub fn tensor_multiplication(self,right:&$state<D>)->crate::Result<()>{crate::ResultWriter{source:&mut self.source.tensor,destination:crate::ThisObject}.tensor_multiplication(&right.tensor)}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&$state<D>,&mut $state<D>>{
    #[doc="Executes into an existing destination tensor multiplication while preserving shape and representation."]
    pub fn tensor_multiplication(self,right:&$state<D>)->crate::Result<()>{crate::ResultWriter{source:&self.source.tensor,destination:&mut self.destination.tensor}.tensor_multiplication(&right.tensor)}
}
impl<D:crate::domain::FieldDomain> crate::ResultWriter<&$state<D>,crate::NewObject>{
    #[doc="Executes tensor division while preserving shape and representation."]
    pub fn tensor_division(self,right:&$state<D>)->crate::Result<$state<D>>{Ok($state{tensor:crate::ResultWriter{source:&self.source.tensor,destination:crate::NewObject}.tensor_division(&right.tensor)?})}
}
impl<D:crate::domain::FieldDomain> crate::ResultWriter<&mut $state<D>,crate::ThisObject>{
    #[doc="Executes in place tensor division while preserving shape and representation."]
    pub fn tensor_division(self,right:&$state<D>)->crate::Result<()>{crate::ResultWriter{source:&mut self.source.tensor,destination:crate::ThisObject}.tensor_division(&right.tensor)}
}
impl<D:crate::domain::FieldDomain> crate::ResultWriter<&$state<D>,&mut $state<D>>{
    #[doc="Executes into an existing destination tensor division while preserving shape and representation."]
    pub fn tensor_division(self,right:&$state<D>)->crate::Result<()>{crate::ResultWriter{source:&self.source.tensor,destination:&mut self.destination.tensor}.tensor_division(&right.tensor)}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&$state<D>,crate::NewObject>{
    #[doc="Executes negation while preserving shape and representation."]
    pub fn negation(self)->crate::Result<$state<D>>{Ok($state{tensor:crate::ResultWriter{source:&self.source.tensor,destination:crate::NewObject}.negation()?})}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&mut $state<D>,crate::ThisObject>{
    #[doc="Executes in place negation while preserving shape and representation."]
    pub fn negation(self)->crate::Result<()>{crate::ResultWriter{source:&mut self.source.tensor,destination:crate::ThisObject}.negation()}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&$state<D>,&mut $state<D>>{
    #[doc="Executes into an existing destination negation while preserving shape and representation."]
    pub fn negation(self)->crate::Result<()>{crate::ResultWriter{source:&self.source.tensor,destination:&mut self.destination.tensor}.negation()}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&$state<D>,crate::NewObject>{
    #[doc="Executes conjugation while preserving shape and representation."]
    pub fn conjugation(self)->crate::Result<$state<D>>{Ok($state{tensor:crate::ResultWriter{source:&self.source.tensor,destination:crate::NewObject}.conjugation()?})}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&mut $state<D>,crate::ThisObject>{
    #[doc="Executes in place conjugation while preserving shape and representation."]
    pub fn conjugation(self)->crate::Result<()>{crate::ResultWriter{source:&mut self.source.tensor,destination:crate::ThisObject}.conjugation()}
}
impl<D:crate::domain::NumericDomain> crate::ResultWriter<&$state<D>,&mut $state<D>>{
    #[doc="Executes into an existing destination conjugation while preserving shape and representation."]
    pub fn conjugation(self)->crate::Result<()>{crate::ResultWriter{source:&self.source.tensor,destination:&mut self.destination.tensor}.conjugation()}
}
impl<D:crate::domain::OrderedNumericDomain> crate::ResultWriter<&$state<D>,crate::NewObject>{
    #[doc="Executes absolute value while preserving shape and representation."]
    pub fn absolute_value(self)->crate::Result<$state<D>>{Ok($state{tensor:crate::ResultWriter{source:&self.source.tensor,destination:crate::NewObject}.absolute_value()?})}
}
impl<D:crate::domain::OrderedNumericDomain> crate::ResultWriter<&mut $state<D>,crate::ThisObject>{
    #[doc="Executes in place absolute value while preserving shape and representation."]
    pub fn absolute_value(self)->crate::Result<()>{crate::ResultWriter{source:&mut self.source.tensor,destination:crate::ThisObject}.absolute_value()}
}
impl<D:crate::domain::OrderedNumericDomain> crate::ResultWriter<&$state<D>,&mut $state<D>>{
    #[doc="Executes into an existing destination absolute value while preserving shape and representation."]
    pub fn absolute_value(self)->crate::Result<()>{crate::ResultWriter{source:&self.source.tensor,destination:&mut self.destination.tensor}.absolute_value()}
}
impl<D:crate::domain::FieldDomain> crate::ResultWriter<&$state<D>,crate::NewObject>{
    #[doc="Executes square root while preserving shape and representation."]
    pub fn square_root(self)->crate::Result<$state<D>>{Ok($state{tensor:crate::ResultWriter{source:&self.source.tensor,destination:crate::NewObject}.square_root()?})}
}
impl<D:crate::domain::FieldDomain> crate::ResultWriter<&mut $state<D>,crate::ThisObject>{
    #[doc="Executes in place square root while preserving shape and representation."]
    pub fn square_root(self)->crate::Result<()>{crate::ResultWriter{source:&mut self.source.tensor,destination:crate::ThisObject}.square_root()}
}
impl<D:crate::domain::FieldDomain> crate::ResultWriter<&$state<D>,&mut $state<D>>{
    #[doc="Executes into an existing destination square root while preserving shape and representation."]
    pub fn square_root(self)->crate::Result<()>{crate::ResultWriter{source:&self.source.tensor,destination:&mut self.destination.tensor}.square_root()}
}
};}
pub(super) use ranked_operations;
