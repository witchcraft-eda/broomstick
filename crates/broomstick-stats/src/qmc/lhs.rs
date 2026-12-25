//! Deterministic Latin Hypercube Sampling (LHS) in `#![no_std]` (+ optional `alloc`).

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use super::splitmix64;
use crate::StatsError;

/// Generate a row-major `n_samples × dim` Latin Hypercube design in `[0, 1)^dim`
/// directly into caller-provided `out` (length `n_samples * dim`) using caller
/// scratch `perm` (length `n_samples`), with **zero heap allocation**.
///
/// Each 1D marginal contains exactly one point in every stratum `[k/n, (k+1)/n)`.
/// When `centered` is `true`, each point is placed at the stratum midpoint
/// `(k + 0.5) / n`; otherwise a deterministic uniform jitter in `[0, 1)` is added.
///
/// # Errors
///
/// Rejects `n_samples == 0`, `dim == 0`, or mismatched `perm` / `out` lengths.
pub fn lhs_into(
    n_samples: usize,
    dim: usize,
    seed: u64,
    centered: bool,
    perm: &mut [usize],
    out: &mut [f64],
) -> Result<(), StatsError> {
    if n_samples == 0 {
        return Err(StatsError::InvalidSampleCount);
    }

    if dim == 0 {
        return Err(StatsError::InvalidDimension {
            requested: 0,
            max: usize::MAX,
        });
    }

    let expected_out = n_samples
        .checked_mul(dim)
        .ok_or(StatsError::LengthMismatch {
            expected: usize::MAX,
            actual: out.len(),
        })?;

    if perm.len() != n_samples {
        return Err(StatsError::LengthMismatch {
            expected: n_samples,
            actual: perm.len(),
        });
    }

    if out.len() != expected_out {
        return Err(StatsError::LengthMismatch {
            expected: expected_out,
            actual: out.len(),
        });
    }

    let mut rng = seed ^ 0xA076_1D64_78BD_642F;
    let inv_n = 1.0 / (n_samples as f64);
    let inv_2_53 = 1.0 / ((1_u64 << 53) as f64);

    for d in 0..dim {
        for (i, slot) in perm.iter_mut().enumerate() {
            *slot = i;
        }

        // Fisher–Yates shuffle of strata indices for dimension `d`.
        for i in (1..n_samples).rev() {
            let j = (splitmix64(&mut rng) as usize) % (i + 1);
            perm.swap(i, j);
        }

        for (i, &stratum) in perm.iter().enumerate() {
            let offset = if centered {
                0.5
            } else {
                ((splitmix64(&mut rng) >> 11) as f64) * inv_2_53
            };

            out[i * dim + d] = (stratum as f64 + offset) * inv_n;
        }
    }

    Ok(())
}

/// Allocate and return a row-major `n_samples × dim` Latin Hypercube sample buffer in `[0, 1)^dim`.
///
/// # Errors
///
/// Rejects `n_samples == 0` or `dim == 0`.
#[cfg(feature = "alloc")]
pub fn lhs_samples(
    n_samples: usize,
    dim: usize,
    seed: u64,
    centered: bool,
) -> Result<Vec<f64>, StatsError> {
    if n_samples == 0 {
        return Err(StatsError::InvalidSampleCount);
    }

    if dim == 0 {
        return Err(StatsError::InvalidDimension {
            requested: 0,
            max: usize::MAX,
        });
    }

    let mut perm = vec![0_usize; n_samples];
    let mut out = vec![0.0_f64; n_samples * dim];

    lhs_into(n_samples, dim, seed, centered, &mut perm, &mut out)?;

    Ok(out)
}
