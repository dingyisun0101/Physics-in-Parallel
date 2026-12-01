/// Closed elementary meanings; public frontends enforce their domain capabilities.
#[derive(Clone, Copy, Debug)]
pub(crate) enum BinaryArithmetic {
    Addition,
    Subtraction,
    Multiplication,
    Division,
    FloorDivision,
    EuclideanDivision,
    EuclideanRemainder,
    Conjunction,
    Disjunction,
}
/// Unary arithmetic is distinct from mapping metadata or changing representation.
#[derive(Clone, Copy, Debug)]
pub(crate) enum UnaryArithmetic {
    Negation,
    Conjugation,
    AbsoluteValue,
    SquareRoot,
    Floor,
    Ceiling,
    Truncation,
    NearestInteger,
    LogicalNegation,
    SquaredMagnitude,
}
