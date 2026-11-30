//! Retained CPU state and simultaneous commit. No formulation AST is visible.
use super::{Bank, Node, State};
use crate::formulation::{Domain, Field, ModelError, Profile};
use crate::math::Tensor;
use crate::plan;

pub(crate) trait Program<R: Profile> {
    fn execute(&mut self, current: &State<R>, next: &mut State<R>);
    fn commit(&self, current: &mut State<R>, next: &mut State<R>);
}
impl<R: Profile> Program<R> for plan::Empty {
    fn execute(&mut self, _: &State<R>, _: &mut State<R>) {}
    fn commit(&self, _: &mut State<R>, _: &mut State<R>) {}
}
impl<R, P, D, E> Program<R> for plan::Assign<P, D, E>
where
    R: Profile,
    P: Program<R>,
    D: Bank,
    E: Node<R, D>,
{
    fn execute(&mut self, current: &State<R>, next: &mut State<R>) {
        use super::kernel::Evaluate;
        self.previous.execute(current, next);
        self.expression
            .bind(current)
            .write(next.output::<D>(self.target));
    }
    fn commit(&self, current: &mut State<R>, next: &mut State<R>) {
        self.previous.commit(current, next);
        current.swap::<D>(next, self.target);
    }
}

pub(crate) struct Run<R: Profile, P> {
    owner: u64,
    current: State<R>,
    next: State<R>,
    program: P,
    steps: u64,
}
impl<R: Profile, P> Run<R, P> {
    pub(crate) fn new(owner: u64, current: State<R>, next: State<R>, program: P) -> Self {
        Self {
            owner,
            current,
            next,
            program,
            steps: 0,
        }
    }
}
impl<R: Profile, P: Program<R>> Run<R, P> {
    pub(crate) fn advance(&mut self, steps: usize) {
        for _ in 0..steps {
            self.program.execute(&self.current, &mut self.next);
            self.program.commit(&mut self.current, &mut self.next);
            self.steps = self.steps.wrapping_add(1);
        }
    }
    pub(crate) fn restore_steps(&mut self, steps: u64) {
        self.steps = steps;
    }
    pub(crate) fn steps(&self) -> u64 {
        self.steps
    }
    pub(crate) fn field<D: Domain>(
        &self,
        field: Field<D>,
    ) -> Result<&Tensor<D::Element<R>>, ModelError> {
        if field.key.owner != self.owner {
            return Err(ModelError::ForeignField);
        }
        self.current.observe(field)
    }
}
