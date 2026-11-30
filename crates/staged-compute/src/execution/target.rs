/// Physical execution family selected outside numerical loops.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ExecutionTarget {
    /// Native CPU or CubeCL CPU work.
    #[default]
    Cpu,
    /// The context's admitted GPU.
    Gpu,
}
