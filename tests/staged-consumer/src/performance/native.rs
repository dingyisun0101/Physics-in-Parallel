//! Existing public PiP numerical paths, retained as independent CPU references.
use super::state::{Kind, Spec};
use crate::Precision;
use physics_in_parallel::prelude::basic::*;
use std::hint::black_box;

/// Existing implementation with retained outputs and observation outside timing.
pub(super) struct Native {
    /// False executes without allocation; true copies an independent observation.
    work: Box<dyn FnMut(bool) -> Option<Vec<f64>>>,
}
impl Native {
    /// Builds reusable native state from the same exact source values.
    pub(super) fn new(spec: Spec) -> Self {
        macro_rules! typed {
            ($ty:ty, $profile:expr) => {{
                let values: Vec<$ty> = (0..spec.len).map(|i| (i % 16) as $ty * 0.125).collect();
                match spec.kind {
                    Kind::Add | Kind::Chain | Kind::SeparateChain => {
                        let a = Tensor::from_values(&[spec.len], Backend::Dense, values).unwrap();
                        let b = Tensor::from_values(
                            &[spec.len],
                            Backend::Dense,
                            vec![0.5 as $ty; spec.len],
                        )
                        .unwrap();
                        let mut out = Tensor::<$ty>::zeros(&[spec.len], Backend::Dense).unwrap();
                        let mut scratch =
                            Tensor::<$ty>::zeros(&[spec.len], Backend::Dense).unwrap();
                        Self {
                            work: Box::new(move |observe| {
                                if observe {
                                    Some(out.values().map(|v| v as f64).collect())
                                } else {
                                    a.add_into(black_box(&b), black_box(&mut out)).unwrap();
                                    if spec.kind != Kind::Add {
                                        out.add_into(&b, &mut scratch).unwrap();
                                        scratch.add_into(&b, &mut out).unwrap();
                                    }
                                    None
                                }
                            }),
                        }
                    }
                    Kind::Sum => {
                        let a = Tensor::from_values(&[spec.len], Backend::Dense, values).unwrap();
                        let mut sum = 0.0 as $ty;
                        Self {
                            work: Box::new(move |observe| {
                                if observe {
                                    Some(vec![sum as f64])
                                } else {
                                    sum = black_box(&a).sum();
                                    black_box(sum);
                                    None
                                }
                            }),
                        }
                    }
                    Kind::Stencil => {
                        let geometry = SquareLatticeGeometry::periodic(&[spec.len]).unwrap();
                        let mut model = Model::new();
                        let x = model.field("input", &[spec.len], values).unwrap();
                        let out = model
                            .field("output", &[spec.len], vec![0.0 as $ty; spec.len])
                            .unwrap();
                        let mut prepared = model
                            .evolve(out, laplacian(x, &geometry))
                            .prepare_with($profile)
                            .unwrap();
                        Self {
                            work: Box::new(move |observe| {
                                if observe {
                                    Some(
                                        prepared
                                            .field(out)
                                            .unwrap()
                                            .values()
                                            .map(|v| v as f64)
                                            .collect(),
                                    )
                                } else {
                                    black_box(&mut prepared).advance(1);
                                    None
                                }
                            }),
                        }
                    }
                }
            }};
        }
        match spec.precision {
            Precision::F32 => typed!(f32, Representation::F32),
            Precision::F64 => typed!(f64, Representation::F64),
        }
    }
    /// Executes an existing native implementation with no host snapshot.
    pub(super) fn execute(&mut self) {
        black_box((self.work)(false));
    }
    /// Copies the current native output for exact validation.
    pub(super) fn observe(&mut self) -> Vec<f64> {
        (self.work)(true).unwrap()
    }
}
