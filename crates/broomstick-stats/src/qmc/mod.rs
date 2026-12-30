//! Deterministic Quasi-Monte Carlo (QMC) low-discrepancy sequences and
//! stratified sampling designs (`Sobol`, `SobolFixed`, `Halton`, Latin Hypercube Sampling).

mod halton;
mod lattice;
mod lhs;
mod owen;
mod sobol;
mod sobol_table;
mod stream;

pub use halton::{Halton, MAX_HALTON_DIM};
pub use lattice::MAX_LATTICE_DIM;
#[cfg(feature = "alloc")]
pub use lattice::{InterlacedLattice, Rank1Lattice, cbc_lattice_generator};
pub use lhs::lhs_into;
#[cfg(feature = "alloc")]
pub use lhs::lhs_samples;
pub use owen::OwenSobolFixed;
#[cfg(feature = "alloc")]
pub use owen::{OwenSobol, RandomizedQmcEstimate, owen_sobol_integrate};
#[cfg(feature = "alloc")]
pub use sobol::{Sobol, Sobol64};
pub use sobol::{
    Sobol64Fixed, SobolFixed, owen_scramble_u32, owen_scramble_u64, sobol_direction_numbers,
    sobol_direction_numbers_u64,
};
pub use sobol_table::MAX_SOBOL_DIM;
pub use stream::{ChunkedSampleStream, StreamKind, counter_uniform};

/// Deterministic SplitMix64 mixing step used for reproducible QMC scrambling and LHS seeds.
#[inline]
pub(crate) fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);

    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);

    z ^ (z >> 31)
}
