use std::marker::PhantomData;
trait MathematicalModel {
 type Inputs;
 fn initializers_from(&self,inputs:Self::Inputs)->usize;
 fn initialize_from<Source:ModelInputSource<Self::Inputs>>(&self,source:Source)->usize where Self:Sized {source.initializers_for(self)}
}
trait ModelInputSource<Inputs>:Sized {
 fn initializers_for<Model:MathematicalModel<Inputs=Inputs>+?Sized>(self,model:&Model)->usize;
}
impl<Inputs> ModelInputSource<Inputs> for Inputs {
 fn initializers_for<Model:MathematicalModel<Inputs=Inputs>+?Sized>(self,model:&Model)->usize {model.initializers_from(self)}
}
struct FileInputs<Inputs>(PhantomData<fn()->Inputs>);
impl<Inputs> ModelInputSource<Inputs> for FileInputs<Inputs> {
 fn initializers_for<Model:MathematicalModel<Inputs=Inputs>+?Sized>(self,_:&Model)->usize {7}
}
fn file_inputs<Inputs>()->FileInputs<Inputs>{FileInputs(PhantomData)}
struct Inputs(usize);struct Model;
impl MathematicalModel for Model {type Inputs=Inputs;fn initializers_from(&self,inputs:Inputs)->usize{inputs.0}}
fn main(){let model=Model;assert_eq!(model.initialize_from(Inputs(3)),3);assert_eq!(model.initialize_from(file_inputs()),7);let erased:&dyn MathematicalModel<Inputs=Inputs>=&model;assert_eq!(erased.initializers_from(Inputs(4)),4);}
