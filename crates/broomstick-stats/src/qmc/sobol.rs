//! Sobol low-discrepancy sequence up to 1,024 dimensions with Gray-code
//! fast advance and Owen-style nested uniform scrambling.

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use super::sobol_table::{MAX_SOBOL_DIM, SOBOL_INIT_M, SOBOL_META};
use super::splitmix64;
use crate::StatsError;

const INV_2_POW_32: f64 = 2.328_306_436_538_696_3e-10; // 2^-32

/// Compute the 32 Sobol direction numbers `V[0..32]` (scaled by `2^32`) for
/// 0-based dimension `dim` (`0 <= dim < MAX_SOBOL_DIM`).
///
/// Dimension `0` is the base-2 Van der Corput sequence (`V[j] = 1 << (31 - j)`).
///
/// # Errors
///
/// Returns [`StatsError::InvalidDimension`] if `dim >= MAX_SOBOL_DIM`.
pub fn sobol_direction_numbers(dim: usize) -> Result<[u32; 32], StatsError> {
    if dim >= MAX_SOBOL_DIM {
        return Err(StatsError::InvalidDimension {
            requested: dim + 1,
            max: MAX_SOBOL_DIM,
        });
    }

    let mut v = [0_u32; 32];

    if dim == 0 {
        for (j, slot) in v.iter_mut().enumerate() {
            *slot = 1_u32 << (31 - j);
        }

        return Ok(v);
    }

    let (s, a, offset) = SOBOL_META[dim - 1];
    let deg = usize::from(s);
    let m_slice = &SOBOL_INIT_M[usize::from(offset)..usize::from(offset) + deg];

    for (j, &m_val) in m_slice.iter().enumerate() {
        v[j] = u32::from(m_val) << (31 - j);
    }

    for j in deg..32 {
        let mut val = v[j - deg] ^ (v[j - deg] >> deg);

        for k in 1..deg {
            if ((a >> (deg - 1 - k)) & 1) != 0 {
                val ^= v[j - k];
            }
        }

        v[j] = val;
    }

    Ok(v)
}

/// Owen-style nested uniform scrambling of a 32-bit radical-inverse coordinate
/// using the Laine–Karras / Burley (2020) hash permutation.
///
/// Preserves the $(t, m, s)$-net stratification of Sobol sequences while
/// randomizing every dyadic subtree independently in $O(1)$ time and zero memory.
#[inline]
#[must_use]
pub fn owen_scramble_u32(x: u32, seed: u32) -> u32 {
    let mut v = x.reverse_bits();

    v = v.wrapping_add(seed);
    v ^= v.wrapping_mul(0x6c50_b47c);
    v ^= v.wrapping_mul(0xb82f_1e52);
    v ^= v.wrapping_mul(0xc7af_e638);
    v ^= v.wrapping_mul(0x8d22_f6e6);

    v.reverse_bits()
}

/// Zero-allocation stack-resident Sobol sequence generator for compile-time
/// fixed dimension `D` (`1 <= D <= MAX_SOBOL_DIM`).
///
/// Advances in $O(D)$ via Gray-code XOR updates and optionally applies
/// Owen-style nested uniform scrambling per coordinate.
#[derive(Clone, Debug)]
pub struct SobolFixed<const D: usize> {
    dir: [[u32; 32]; D],
    state: [u32; D],
    scramble: Option<[u32; D]>,
    index: u32,
}

impl<const D: usize> SobolFixed<D> {
    /// Create an unscrambled Sobol sequence generator in `D` dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidDimension`] if `D == 0` or `D > MAX_SOBOL_DIM`.
    pub fn new() -> Result<Self, StatsError> {
        Self::build(None)
    }

    /// Create an Owen-scrambled Sobol sequence generator in `D` dimensions seeded by `seed`.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidDimension`] if `D == 0` or `D > MAX_SOBOL_DIM`.
    pub fn with_scramble(seed: u64) -> Result<Self, StatsError> {
        Self::build(Some(seed))
    }

    fn build(seed: Option<u64>) -> Result<Self, StatsError> {
        if D == 0 || D > MAX_SOBOL_DIM {
            return Err(StatsError::InvalidDimension {
                requested: D,
                max: MAX_SOBOL_DIM,
            });
        }

        let mut dir = [[0_u32; 32]; D];

        for (d, row) in dir.iter_mut().enumerate() {
            *row = sobol_direction_numbers(d)?;
        }

        let scramble = seed.map(|mut s| {
            let mut seeds = [0_u32; D];

            for slot in &mut seeds {
                *slot = (splitmix64(&mut s) >> 32) as u32;
            }

            seeds
        });

        Ok(Self {
            dir,
            state: [0_u32; D],
            scramble,
            index: 0,
        })
    }

    /// Current 0-based point index (number of points emitted so far).
    #[inline]
    #[must_use]
    pub const fn index(&self) -> u32 {
        self.index
    }

    /// Fast-forward the generator directly to point `target_index` using Gray-code encoding.
    pub fn seek(&mut self, target_index: u32) {
        let gray = target_index ^ (target_index >> 1);

        for d in 0..D {
            let mut acc = 0_u32;
            let mut g = gray;

            while g != 0 {
                let bit = g.trailing_zeros() as usize;
                acc ^= self.dir[d][bit];
                g &= g - 1;
            }

            self.state[d] = acc;
        }

        self.index = target_index;
    }

    /// Emit the next point in `[0, 1)^D` via $O(D)$ Gray-code advance.
    pub fn next_point(&mut self) -> [f64; D] {
        let mut out = [0.0_f64; D];

        if let Some(seeds) = &self.scramble {
            for d in 0..D {
                out[d] = f64::from(owen_scramble_u32(self.state[d], seeds[d])) * INV_2_POW_32;
            }
        } else {
            for d in 0..D {
                out[d] = f64::from(self.state[d]) * INV_2_POW_32;
            }
        }

        let c = self.index.trailing_ones() as usize;

        if c < 32 {
            for d in 0..D {
                self.state[d] ^= self.dir[d][c];
            }
        }

        self.index = self.index.wrapping_add(1);

        out
    }
}

/// Runtime-dimensional Sobol sequence generator (up to 1,024 dimensions) with
/// Gray-code fast advance and optional Owen-style nested uniform scrambling.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug)]
pub struct Sobol {
    dir: Vec<[u32; 32]>,
    state: Vec<u32>,
    scramble: Option<Vec<u32>>,
    index: u32,
}

#[cfg(feature = "alloc")]
impl Sobol {
    /// Create an unscrambled Sobol generator in `dim` dimensions (`1 <= dim <= 1024`).
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidDimension`] if `dim == 0` or `dim > MAX_SOBOL_DIM`.
    pub fn new(dim: usize) -> Result<Self, StatsError> {
        Self::build(dim, None)
    }

    /// Create an Owen-scrambled Sobol generator in `dim` dimensions (`1 <= dim <= 1024`).
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidDimension`] if `dim == 0` or `dim > MAX_SOBOL_DIM`.
    pub fn with_scramble(dim: usize, seed: u64) -> Result<Self, StatsError> {
        Self::build(dim, Some(seed))
    }

    fn build(dim: usize, seed: Option<u64>) -> Result<Self, StatsError> {
        if dim == 0 || dim > MAX_SOBOL_DIM {
            return Err(StatsError::InvalidDimension {
                requested: dim,
                max: MAX_SOBOL_DIM,
            });
        }

        let mut dir = Vec::with_capacity(dim);

        for d in 0..dim {
            dir.push(sobol_direction_numbers(d)?);
        }

        let scramble = seed.map(|mut s| {
            let mut seeds = Vec::with_capacity(dim);

            for _ in 0..dim {
                seeds.push((splitmix64(&mut s) >> 32) as u32);
            }

            seeds
        });

        Ok(Self {
            dir,
            state: vec![0_u32; dim],
            scramble,
            index: 0,
        })
    }

    /// Dimensionality of generated points.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.state.len()
    }

    /// Current 0-based point index.
    #[inline]
    #[must_use]
    pub const fn index(&self) -> u32 {
        self.index
    }

    /// Fast-forward directly to `target_index` using Gray-code bit decomposition.
    pub fn seek(&mut self, target_index: u32) {
        let gray = target_index ^ (target_index >> 1);

        for (d, slot) in self.state.iter_mut().enumerate() {
            let mut acc = 0_u32;
            let mut g = gray;

            while g != 0 {
                let bit = g.trailing_zeros() as usize;
                acc ^= self.dir[d][bit];
                g &= g - 1;
            }

            *slot = acc;
        }

        self.index = target_index;
    }

    /// Advance by `count` points in $O(d \log n)$.
    pub fn skip(&mut self, count: u32) {
        self.seek(self.index.wrapping_add(count));
    }

    /// Write the next point in `[0, 1)^dim` into `out` without allocating.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::LengthMismatch`] if `out.len() != self.dim()`.
    pub fn next_into(&mut self, out: &mut [f64]) -> Result<(), StatsError> {
        let dim = self.state.len();

        if out.len() != dim {
            return Err(StatsError::LengthMismatch {
                expected: dim,
                actual: out.len(),
            });
        }

        if let Some(seeds) = &self.scramble {
            for d in 0..dim {
                out[d] = f64::from(owen_scramble_u32(self.state[d], seeds[d])) * INV_2_POW_32;
            }
        } else {
            for d in 0..dim {
                out[d] = f64::from(self.state[d]) * INV_2_POW_32;
            }
        }

        let c = self.index.trailing_ones() as usize;

        if c < 32 {
            for d in 0..dim {
                self.state[d] ^= self.dir[d][c];
            }
        }

        self.index = self.index.wrapping_add(1);

        Ok(())
    }
}
