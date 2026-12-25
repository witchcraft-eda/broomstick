//! Halton low-discrepancy sequence using prime-base radical inversion with
//! optional Cranley–Patterson random shift (`#![no_std]`, zero heap allocation).

use super::splitmix64;
use crate::StatsError;

/// Maximum supported Halton dimensionality (first 256 prime bases).
pub const MAX_HALTON_DIM: usize = 256;

/// Compute the `k`-th prime (0-based, `k < MAX_HALTON_DIM`) via small deterministic trial search.
fn nth_prime(k: usize) -> u32 {
    const FIRST_32: [u16; 32] = [
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89,
        97, 101, 103, 107, 109, 113, 127, 131,
    ];

    if k < FIRST_32.len() {
        return u32::from(FIRST_32[k]);
    }

    let mut count = FIRST_32.len();
    let mut candidate = 137_u32;

    loop {
        let mut is_prime = true;
        let mut d = 3_u32;

        while d * d <= candidate {
            if candidate.is_multiple_of(d) {
                is_prime = false;
                break;
            }

            d += 2;
        }

        if is_prime {
            if count == k {
                return candidate;
            }

            count += 1;
        }

        candidate += 2;
    }
}

/// Radical inverse of `n` in integer base `base >= 2`.
#[inline]
fn radical_inverse(mut n: u64, base: u32) -> f64 {
    let base_u64 = u64::from(base);
    let inv_base = 1.0 / f64::from(base);
    let mut reversed = 0.0_f64;
    let mut factor = inv_base;

    while n > 0 {
        let digit = (n % base_u64) as u32;
        reversed += f64::from(digit) * factor;
        n /= base_u64;
        factor *= inv_base;
    }

    reversed
}

/// Zero-allocation Halton low-discrepancy sequence generator over `[0, 1)^dim`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Halton {
    dim: usize,
    index: u64,
    shift_seed: Option<u64>,
}

impl Halton {
    /// Create a deterministic Halton sequence in `dim` dimensions (`1 <= dim <= MAX_HALTON_DIM`),
    /// starting at index `1` (the first interior point `(1/2, 1/3, ...)`).
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidDimension`] if `dim == 0` or `dim > MAX_HALTON_DIM`.
    pub fn new(dim: usize) -> Result<Self, StatsError> {
        if dim == 0 || dim > MAX_HALTON_DIM {
            return Err(StatsError::InvalidDimension {
                requested: dim,
                max: MAX_HALTON_DIM,
            });
        }

        Ok(Self {
            dim,
            index: 1,
            shift_seed: None,
        })
    }

    /// Create a Cranley–Patterson randomly shifted Halton sequence seeded by `seed`.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidDimension`] if `dim == 0` or `dim > MAX_HALTON_DIM`.
    pub fn with_shift(dim: usize, seed: u64) -> Result<Self, StatsError> {
        let mut h = Self::new(dim)?;
        h.shift_seed = Some(seed);

        Ok(h)
    }

    /// Dimensionality of generated points.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Current 1-based sequence index.
    #[inline]
    #[must_use]
    pub const fn index(&self) -> u64 {
        self.index
    }

    /// Advance the sequence by `count` points in $O(1)$.
    #[inline]
    pub fn skip(&mut self, count: u64) {
        self.index = self.index.saturating_add(count);
    }

    /// Write the next point in `[0, 1)^dim` into `out` without heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::LengthMismatch`] if `out.len() != self.dim()`.
    pub fn next_into(&mut self, out: &mut [f64]) -> Result<(), StatsError> {
        if out.len() != self.dim {
            return Err(StatsError::LengthMismatch {
                expected: self.dim,
                actual: out.len(),
            });
        }

        let mut rng_state = self.shift_seed.unwrap_or(0);

        for (d, slot) in out.iter_mut().enumerate() {
            let base = nth_prime(d);
            let mut val = radical_inverse(self.index, base);

            if self.shift_seed.is_some() {
                // Convert 53 random bits to a uniform shift in [0, 1) and wrap modulo 1.
                let shift =
                    ((splitmix64(&mut rng_state) >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
                val += shift;

                if val >= 1.0 {
                    val -= 1.0;
                }
            }

            *slot = val;
        }

        self.index = self.index.saturating_add(1);

        Ok(())
    }
}
