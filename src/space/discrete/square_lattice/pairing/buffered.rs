//! Reusable coordinate buffers over the shared indexed pair sampler.

use super::super::representation::SquareLatticeGeometry;
use super::{PairGenerationError as E, PairSampler, PairingMethod};
use crate::math::{Backend, VectorList};
use crate::rng::ResolvedRng;
use crate::threading::parallel_chunk_len;
use rayon::prelude::*;

/// A reusable batch of raw pairs with canonical flat sources.
///
/// `with_geometry` additionally caches boundary-resolved flat targets.
/// Construction initializes buffers to zero; `generated_sweep` identifies when
/// they contain a sampled batch. Refreshing does not allocate per-pair storage.
#[derive(Clone)]
pub struct PairGenerator {
    sampler: PairSampler,
    source_coords_cache: VectorList<isize>,
    displacement_coords_cache: VectorList<isize>,
    target_coords_cache: VectorList<isize>,
    source_sites: Vec<usize>,
    target_sites: Option<Vec<usize>>,
    generated_sweep: Option<u64>,
}

impl std::fmt::Debug for PairGenerator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PairGenerator")
            .field("shape", &self.shape())
            .field("method", self.sampler.method())
            .field("rng", &self.resolved_rng())
            .field("generated_sweep", &self.generated_sweep())
            .field("num_pairs", &self.num_pairs())
            .finish_non_exhaustive()
    }
}

impl PairGenerator {
    /// Constructs raw-coordinate buffers without an implicit boundary policy.
    pub fn new(
        shape: &[usize],
        method: PairingMethod,
        num_pairs: usize,
        rng: ResolvedRng,
    ) -> Result<Self, E> {
        Self::from_sampler(PairSampler::new(shape, method, rng)?, num_pairs)
    }

    /// Constructs raw and boundary-resolved buffers using explicit geometry.
    /// Kernel radii remain in lattice-site units.
    pub fn with_geometry(
        geometry: SquareLatticeGeometry,
        method: PairingMethod,
        num_pairs: usize,
        rng: ResolvedRng,
    ) -> Result<Self, E> {
        Self::from_sampler(
            PairSampler::with_geometry(geometry, method, rng)?,
            num_pairs,
        )
    }

    fn from_sampler(sampler: PairSampler, num_pairs: usize) -> Result<Self, E> {
        if num_pairs == 0 {
            return Err(E::ZeroPairs);
        }
        let rank = sampler.rank();
        if num_pairs
            .checked_mul(rank)
            .is_none_or(|n| n > isize::MAX as usize)
        {
            return Err(E::PairBufferOverflow { num_pairs, rank });
        }
        let target_sites = sampler.geometry.as_ref().map(|_| vec![0; num_pairs]);
        Ok(Self {
            source_coords_cache: VectorList::filled(rank, num_pairs, Backend::Dense, 0)
                .expect("validated dimensions"),
            displacement_coords_cache: VectorList::filled(rank, num_pairs, Backend::Dense, 0)
                .expect("validated dimensions"),
            target_coords_cache: VectorList::filled(rank, num_pairs, Backend::Dense, 0)
                .expect("validated dimensions"),
            source_sites: vec![0; num_pairs],
            target_sites,
            generated_sweep: None,
            sampler,
        })
    }

    /// Replaces the batch for an explicit sweep. Identical configuration, sweep,
    /// and pair indices reproduce the same output regardless of worker count.
    pub fn refresh_at(&mut self, sweep: u64) {
        let rank = self.rank();
        let min_len = parallel_chunk_len(self.num_pairs()).unwrap_or(1);
        let sampler = &self.sampler;
        let sources = self
            .source_coords_cache
            .tensor_mut()
            .dense_values_mut()
            .expect("dense cache");
        let displacements = self
            .displacement_coords_cache
            .tensor_mut()
            .dense_values_mut()
            .expect("dense cache");
        let targets = self
            .target_coords_cache
            .tensor_mut()
            .dense_values_mut()
            .expect("dense cache");
        sources
            .par_chunks_exact_mut(rank)
            .zip(displacements.par_chunks_exact_mut(rank))
            .zip(targets.par_chunks_exact_mut(rank))
            .zip(self.source_sites.par_iter_mut())
            .enumerate()
            .with_min_len(min_len)
            .for_each(|(i, (((source, displacement), target), flat_source))| {
                *flat_source =
                    sampler.fill_unchecked(sweep, i as u64, source, displacement, target);
            });
        if let Some(sites) = self.target_sites.as_mut() {
            let geometry = sampler.geometry.as_ref().expect("flat target geometry");
            sites
                .par_iter_mut()
                .zip(targets.par_chunks_exact(rank))
                .with_min_len(min_len)
                .for_each(|(site, target)| *site = geometry.flat_index(target));
        }
        self.generated_sweep = Some(sweep);
    }

    pub fn shape(&self) -> &[usize] {
        self.sampler.shape()
    }
    pub fn rank(&self) -> usize {
        self.sampler.rank()
    }
    pub fn num_pairs(&self) -> usize {
        self.source_sites.len()
    }
    /// Returns an owned configuration; mixtures are cloned.
    pub fn method(&self) -> PairingMethod {
        self.sampler.method().clone()
    }
    pub fn resolved_rng(&self) -> ResolvedRng {
        self.sampler.resolved_rng()
    }
    pub fn generated_sweep(&self) -> Option<u64> {
        self.generated_sweep
    }
    pub fn sources(&self) -> &VectorList<isize> {
        &self.source_coords_cache
    }
    /// Raw displacements before boundary normalization.
    pub fn displacements(&self) -> &VectorList<isize> {
        &self.displacement_coords_cache
    }
    /// Raw targets, which can lie outside the lattice.
    pub fn targets(&self) -> &VectorList<isize> {
        &self.target_coords_cache
    }

    /// Direct row-major dense coordinate storage, without backend inspection.
    pub fn source_values(&self) -> &[isize] {
        self.source_coords_cache
            .tensor()
            .dense_values()
            .expect("dense cache")
    }
    pub fn displacement_values(&self) -> &[isize] {
        self.displacement_coords_cache
            .tensor()
            .dense_values()
            .expect("dense cache")
    }
    pub fn target_values(&self) -> &[isize] {
        self.target_coords_cache
            .tensor()
            .dense_values()
            .expect("dense cache")
    }
    /// Borrows one source row. Panics if `index >= num_pairs()`.
    pub fn source(&self, index: usize) -> &[isize] {
        let start = index.checked_mul(self.rank()).expect("pair index overflow");
        &self.source_values()[start..start + self.rank()]
    }
    /// Borrows one raw target row. Panics if `index >= num_pairs()`.
    pub fn target(&self, index: usize) -> &[isize] {
        let start = index.checked_mul(self.rank()).expect("pair index overflow");
        &self.target_values()[start..start + self.rank()]
    }
    pub fn sources_flat(&self) -> &[usize] {
        &self.source_sites
    }
    /// Present only when constructed with explicit geometry.
    pub fn targets_flat(&self) -> Option<&[usize]> {
        self.target_sites.as_deref()
    }
    /// Immutable random access independent of the current cached sweep.
    pub fn sampler(&self) -> &PairSampler {
        &self.sampler
    }
    pub fn pair_at(&self, sweep: u64, index: u64) -> Result<(usize, usize), E> {
        self.sampler.pair_at(sweep, index)
    }
}
