//! Explicit diagnostic controls; none change compute or primitive defaults.
use super::super::state::{Kind, Spec};
use crate::Precision;
use serde::Serialize;

/// Implementations resident together in one diagnostic process.
#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "kebab-case")]
pub(super) enum Mode {
    /// One raw CubeCL instance.
    Raw,
    /// One checked staged instance.
    Staged,
    /// One existing native PiP instance, without CubeCL initialization.
    Native,
    /// Independent raw and staged buffers with alternating measured batches.
    RawStaged,
    /// Two independent native instances with alternating measured batches.
    NativePair,
}

/// Fully recorded controls shared by isolated and paired measurements.
#[derive(Serialize)]
pub(super) struct Options {
    /// Which independently owned implementations coexist.
    pub(super) mode: Mode,
    /// Arithmetic operation; limited to the addition and stencil controls.
    pub(super) operation: String,
    /// Human-readable bound precision.
    pub(super) precision: String,
    /// Elements in each input/output array.
    pub(super) length: usize,
    /// Ordinary completed calls per measured batch.
    pub(super) batch: usize,
    /// Number of unfiltered retained batch means.
    pub(super) samples: usize,
    /// Completed warmups per instance after exact initial verification.
    pub(super) warmup: usize,
    /// Fixed primitive launch units within the unchanged CPU grant.
    pub(super) units: usize,
    /// Fixed explicit SIMD lanes, avoiding selector noise as a confounder.
    pub(super) lanes: usize,
}
impl Options {
    /// Parses only explicit option/value pairs and rejects misspelled controls.
    pub(super) fn read() -> Self {
        let args: Vec<_> = std::env::args()
            .skip(1)
            .filter(|arg| arg != "--run" && arg != "--diagnostic")
            .collect();
        assert!(args.len().is_multiple_of(2), "expected option/value pairs");
        let mut values = std::collections::BTreeMap::new();
        for pair in args.chunks_exact(2) {
            assert!(
                [
                    "--mode",
                    "--operation",
                    "--precision",
                    "--length",
                    "--batch",
                    "--samples",
                    "--warmup",
                    "--units",
                    "--lanes"
                ]
                .contains(&pair[0].as_str()),
                "unknown diagnostic option {}",
                pair[0]
            );
            assert!(
                values.insert(pair[0].as_str(), pair[1].as_str()).is_none(),
                "duplicate option"
            );
        }
        let value = |key| {
            *values
                .get(key)
                .expect("all diagnostic controls must be explicit")
        };
        let number = |key| {
            let n = value(key)
                .parse::<usize>()
                .expect("expected positive integer");
            assert!(n > 0, "diagnostic controls must be positive");
            n
        };
        let mode = match value("--mode") {
            "raw" => Mode::Raw,
            "staged" => Mode::Staged,
            "native" => Mode::Native,
            "raw-staged" => Mode::RawStaged,
            "native-pair" => Mode::NativePair,
            _ => panic!("unknown diagnostic mode"),
        };
        let result = Self {
            mode,
            operation: value("--operation").to_owned(),
            precision: value("--precision").to_owned(),
            length: number("--length"),
            batch: number("--batch"),
            samples: number("--samples"),
            warmup: number("--warmup"),
            units: number("--units"),
            lanes: number("--lanes"),
        };
        assert!(matches!(result.lanes, 1 | 2 | 4 | 8));
        assert!(result.units <= std::thread::available_parallelism().unwrap().get());
        result.spec();
        result
    }
    /// Constructs the same immutable numerical/storage contract as the baseline.
    pub(super) fn spec(&self) -> Spec {
        Spec {
            len: self.length,
            precision: match self.precision.as_str() {
                "f32" => Precision::F32,
                "f64" => Precision::F64,
                _ => panic!("expected f32 or f64"),
            },
            kind: match self.operation.as_str() {
                "add" => Kind::Add,
                "stencil" => Kind::Stencil,
                _ => panic!("expected add or stencil"),
            },
            workers: self.units,
        }
    }
}
