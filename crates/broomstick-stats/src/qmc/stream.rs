//! Topology-independent, counter-based deterministic QMC & MC chunked sample
//! streams (`ChunkedSampleStream`).
//!
//! Guarantees bit-identical sample points regardless of how a workload is
//! partitioned across threads, nodes, or heterogeneous CPU architectures
//! (e.g., evaluating `[0..1024]` serially vs. `[0..128], [128..256], ...` across
//! Apple Silicon and Zen 5 workers in any order).
//!
//! Pure `#![no_std]` (`Sobol` variant requires `alloc`) with `#![forbid(unsafe_code)]`.

#[cfg(feature = "alloc")]
use super::sobol::Sobol;
use super::sobol_table::MAX_SOBOL_DIM;
use crate::StatsError;

/// Sampling engine backing a [`ChunkedSampleStream`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum StreamKind {
    /// Counter-based stateless SplitMix64/bijection uniform PRNG (`(seed, sample_index, dim)`).
    /// Supports arbitrary dimensionality with zero heap allocation.
    CounterPrng,
    /// Owen-scrambled Sobol low-discrepancy sequence with exact $O(d \log n)$
    /// seeking via [`Sobol::seek`]. Supports `1..=1024` dimensions.
    #[cfg(feature = "alloc")]
    Sobol,
}

/// Stateless 64-bit bijection mixing `(seed, sample_idx, dim_idx)` into a
/// reproducible open-interval uniform in `(0, 1)`.
#[inline]
#[must_use]
pub fn counter_uniform(seed: u64, sample_idx: u64, dim_idx: u64) -> f64 {
    // Domain-separated 64-bit counter tuple finalized via SplitMix64::mix (Stafford Mix13).
    let mixed = crate::rng::SplitMix64::mix(
        seed.wrapping_add(sample_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(dim_idx.wrapping_mul(0xBF58_476D_1CE4_E5B9))
            ^ 0x94D0_49BB_1331_11EB,
    );

    // Map top 53 bits to strictly open-interval uniform in (0, 1): ((u + 0.5) * 2^-53).
    let mant = mixed >> 11;
    ((mant as f64) + 0.5) * (1.0 / ((1_u64 << 53) as f64))
}

/// Topology-independent chunked uniform `[0, 1)^dim` sample generator.
///
/// Any contiguous or disjoint chunk `[start_index .. start_index + count)`
/// generated on any worker produces bit-identical coordinates to a single
/// sequential sweep over `0..total`.
#[derive(Clone, Debug)]
pub struct ChunkedSampleStream {
    dim: usize,
    seed: u64,
    kind: StreamKind,
    #[cfg(feature = "alloc")]
    sobol: Option<Sobol>,
}

impl ChunkedSampleStream {
    /// Construct a topology-independent chunked sample stream in `dim` dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidDimension`] if `dim == 0` (or `dim > 1024` for
    /// [`StreamKind::Sobol`]).
    pub fn new(dim: usize, seed: u64, kind: StreamKind) -> Result<Self, StatsError> {
        if dim == 0 {
            return Err(StatsError::InvalidDimension {
                requested: 0,
                max: MAX_SOBOL_DIM,
            });
        }

        #[cfg(feature = "alloc")]
        let sobol = match kind {
            StreamKind::CounterPrng => None,
            StreamKind::Sobol => Some(Sobol::with_scramble(dim, seed)?),
        };

        Ok(Self {
            dim,
            seed,
            kind,
            #[cfg(feature = "alloc")]
            sobol,
        })
    }

    /// Dimensionality of generated points.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Stream seed.
    #[inline]
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Stream engine kind.
    #[inline]
    #[must_use]
    pub const fn kind(&self) -> StreamKind {
        self.kind
    }

    /// Fill `out` (row-major `count × dim`) with the exact sample chunk starting
    /// at global index `start_index`, performing zero warm heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::LengthMismatch`] if `out.len() != count * dim`, or
    /// [`StatsError::InvalidSampleCount`] if `start_index + count` exceeds `u32::MAX`
    /// under [`StreamKind::Sobol`].
    pub fn fill_chunk_into(
        &mut self,
        start_index: u64,
        count: usize,
        out: &mut [f64],
    ) -> Result<(), StatsError> {
        let expected = count
            .checked_mul(self.dim)
            .ok_or(StatsError::InvalidSampleCount)?;

        if out.len() != expected {
            return Err(StatsError::LengthMismatch {
                expected,
                actual: out.len(),
            });
        }

        match self.kind {
            StreamKind::CounterPrng => {
                for row in 0..count {
                    let s_idx = start_index.wrapping_add(row as u64);
                    let off = row * self.dim;

                    for d in 0..self.dim {
                        out[off + d] = counter_uniform(self.seed, s_idx, d as u64);
                    }
                }

                Ok(())
            }
            #[cfg(feature = "alloc")]
            StreamKind::Sobol => {
                let end = start_index
                    .checked_add(count as u64)
                    .ok_or(StatsError::InvalidSampleCount)?;

                if end > u64::from(u32::MAX) {
                    return Err(StatsError::InvalidSampleCount);
                }

                let sobol = self.sobol.as_mut().expect("sobol initialized");
                sobol.seek(start_index as u32);

                for row in 0..count {
                    let off = row * self.dim;
                    sobol.next_into(&mut out[off..off + self.dim])?;
                }

                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::vec;

    use super::*;

    #[test]
    fn chunked_streams_are_bit_identical_regardless_of_worker_partitioning() {
        let dim = 5_usize;
        let total = 64_usize;

        // 1. CounterPrng: serial [0..64] == reversed disjoint chunks [48..64], [16..48], [0..16].
        let mut serial_mc = vec![0.0_f64; total * dim];
        let mut s1 = ChunkedSampleStream::new(dim, 0xCAFE_BABE, StreamKind::CounterPrng).unwrap();
        s1.fill_chunk_into(0, total, &mut serial_mc).unwrap();

        let mut chunked_mc = vec![0.0_f64; total * dim];
        let mut s2 = ChunkedSampleStream::new(dim, 0xCAFE_BABE, StreamKind::CounterPrng).unwrap();
        s2.fill_chunk_into(48, 16, &mut chunked_mc[48 * dim..64 * dim])
            .unwrap();
        s2.fill_chunk_into(16, 32, &mut chunked_mc[16 * dim..48 * dim])
            .unwrap();
        s2.fill_chunk_into(0, 16, &mut chunked_mc[0..16 * dim])
            .unwrap();

        assert_eq!(serial_mc, chunked_mc);

        // 2. Owen-scrambled Sobol: serial [0..64] == out-of-order worker chunks!
        #[cfg(feature = "alloc")]
        {
            let mut serial_qmc = vec![0.0_f64; total * dim];
            let mut q1 = ChunkedSampleStream::new(dim, 12345, StreamKind::Sobol).unwrap();
            q1.fill_chunk_into(0, total, &mut serial_qmc).unwrap();

            let mut chunked_qmc = vec![0.0_f64; total * dim];
            let mut q2 = ChunkedSampleStream::new(dim, 12345, StreamKind::Sobol).unwrap();
            q2.fill_chunk_into(37, 27, &mut chunked_qmc[37 * dim..64 * dim])
                .unwrap();
            q2.fill_chunk_into(0, 19, &mut chunked_qmc[0..19 * dim])
                .unwrap();
            q2.fill_chunk_into(19, 18, &mut chunked_qmc[19 * dim..37 * dim])
                .unwrap();

            assert_eq!(serial_qmc, chunked_qmc);
        }
    }

    #[test]
    fn counter_uniform_matches_splitmix64_mix_bit_for_bit() {
        for &(seed, sample_idx, dim_idx) in &[
            (0_u64, 0_u64, 0_u64),
            (0xCAFE_BABE, 42, 7),
            (u64::MAX, 123_456_789, 1023),
        ] {
            let mut z = seed
                .wrapping_add(sample_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                .wrapping_add(dim_idx.wrapping_mul(0xBF58_476D_1CE4_E5B9))
                ^ 0x94D0_49BB_1331_11EB;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;

            let expected = (((z >> 11) as f64) + 0.5) * (1.0 / ((1_u64 << 53) as f64));
            let actual = counter_uniform(seed, sample_idx, dim_idx);

            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
}
