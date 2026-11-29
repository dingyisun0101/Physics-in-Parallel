//! One mathematical model, with real representation selected at preparation.
use physics_in_parallel::formulation::{Model, Prepared, Representation, laplacian};
use physics_in_parallel::space::{BoundaryCondition, SquareLatticeGeometry};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let geometry = SquareLatticeGeometry::new(&[64, 64], BoundaryCondition::Periodic, None)?;
    let initial: Vec<_> = (0..geometry.num_sites())
        .map(|site| if site == 32 * 64 + 32 { 1.0 } else { 0.0 })
        .collect();
    let mut model = Model::new();
    let density = model.field("density", geometry.shape(), initial)?;
    let model = model.evolve(density, density + 0.1 * laplacian(density, &geometry));

    let mut double = model.clone().prepare()?;
    let mut single = model.prepare_with(Representation::F32)?;
    double.advance(100);
    single.advance(100);
    println!(
        "f64 total={}, f32 total={}",
        double.field(density)?.sum(),
        single.field(density)?.sum()
    );
    Ok(())
}
