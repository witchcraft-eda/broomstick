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
const INV_2_POW_53: f64 = 1.110_223_024_625_156_5e-16; // 2^-53

/// Compute the 64 Sobol direction numbers `V[0..64]` (MSB-aligned, scaled by `2^64`)
/// for 0-based dimension `dim` (`0 <= dim < MAX_SOBOL_DIM`).
///
/// Supports `u64` point indexing up to $2^{63}$ with full 53-bit IEEE-754 `f64`
/// mantissa precision via `((x >> 11) as f64) * 2^-53`.
///
/// # Errors
///
/// Returns [`StatsError::InvalidDimension`] if `dim >= MAX_SOBOL_DIM`.
pub fn sobol_direction_numbers_u64(dim: usize) -> Result<[u64; 64], StatsError> {
    if dim >= MAX_SOBOL_DIM {
        return Err(StatsError::InvalidDimension {
            requested: dim + 1,
            max: MAX_SOBOL_DIM,
        });
    }

    let mut v = [0_u64; 64];

    if dim == 0 {
        for (j, slot) in v.iter_mut().enumerate() {
            *slot = 1_u64 << (63 - j);
        }

        return Ok(v);
    }

    let (s, a, offset) = SOBOL_META[dim - 1];
    let deg = usize::from(s);
    let m_slice = &SOBOL_INIT_M[usize::from(offset)..usize::from(offset) + deg];

    for (j, &m_val) in m_slice.iter().enumerate() {
        v[j] = u64::from(m_val) << (63 - j);
    }

    for j in deg..64 {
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

/// Owen-style nested uniform scrambling of a 64-bit radical-inverse coordinate
/// using a dyadic-tree-preserving bit-reversed T-function permutation.
///
/// Every multiplicative constant is even, so after bit-reversal each bit `k`
/// depends strictly on bits `0..k`, guaranteeing an exact bijection on every
/// dyadic subtree of all orders `1..=64` in $O(1)$ time and zero memory.
#[inline]
#[must_use]
pub fn owen_scramble_u64(x: u64, seed: u64) -> u64 {
    let mut v = x.reverse_bits();

    v = v.wrapping_add(seed);
    v ^= v.wrapping_mul(0x9e37_79b9_7f4a_7c14);
    v ^= v.wrapping_mul(0xbf58_476d_1ce4_e5b8);
    v ^= v.wrapping_mul(0x94d0_49bb_1331_11ea);
    v ^= v.wrapping_mul(0xd6e8_feb8_6659_fd92);

    v.reverse_bits()
}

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
/// Advances in $O(D)$ via Gray-code XOR updates over bit-major contiguous
/// direction columns and optionally applies Owen-style nested uniform
/// scrambling per coordinate.
#[derive(Clone, Debug)]
pub struct SobolFixed<const D: usize> {
    /// Transposed bit-major direction columns `[bit][dim]` for contiguous SIMD XOR.
    dir_cols: [[u32; D]; 32],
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

        let mut dir_cols = [[0_u32; D]; 32];

        for d in 0..D {
            let row = sobol_direction_numbers(d)?;

            for (col, &val) in dir_cols.iter_mut().zip(&row) {
                col[d] = val;
            }
        }

        let scramble = seed.map(|mut s| {
            let mut seeds = [0_u32; D];

            for slot in &mut seeds {
                *slot = (splitmix64(&mut s) >> 32) as u32;
            }

            seeds
        });

        Ok(Self {
            dir_cols,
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
        let mut g = target_index ^ (target_index >> 1);
        self.state.fill(0);

        while g != 0 {
            let bit = g.trailing_zeros() as usize;
            let col = &self.dir_cols[bit];

            for (st, &dv) in self.state.iter_mut().zip(col) {
                *st ^= dv;
            }

            g &= g - 1;
        }

        self.index = target_index;
    }

    /// Emit the next point in `[0, 1)^D` via $O(D)$ Gray-code advance.
    #[inline]
    pub fn next_point(&mut self) -> [f64; D] {
        let mut out = [0.0_f64; D];
        let c = self.index.trailing_ones() as usize;

        if c < 32 {
            let col = &self.dir_cols[c];

            if let Some(seeds) = &self.scramble {
                for (((o, st), &seed), &dv) in
                    out.iter_mut().zip(&mut self.state).zip(seeds).zip(col)
                {
                    let cur = *st;
                    *st = cur ^ dv;
                    *o = f64::from(owen_scramble_u32(cur, seed)) * INV_2_POW_32;
                }
            } else {
                for ((o, st), &dv) in out.iter_mut().zip(&mut self.state).zip(col) {
                    let cur = *st;
                    *st = cur ^ dv;
                    *o = f64::from(cur) * INV_2_POW_32;
                }
            }
        } else if let Some(seeds) = &self.scramble {
            for ((o, &st), &seed) in out.iter_mut().zip(&self.state).zip(seeds) {
                *o = f64::from(owen_scramble_u32(st, seed)) * INV_2_POW_32;
            }
        } else {
            for (o, &st) in out.iter_mut().zip(&self.state) {
                *o = f64::from(st) * INV_2_POW_32;
            }
        }

        self.index = self.index.wrapping_add(1);

        out
    }

    /// Fill `out` with `out.len()` consecutive points in `[0, 1)^D` with zero
    /// heap allocations.
    pub fn next_batch_into(&mut self, out: &mut [[f64; D]]) {
        if let Some(seeds) = self.scramble {
            for pt in out {
                let c = self.index.trailing_ones() as usize;

                if c < 32 {
                    let col = &self.dir_cols[c];

                    for d in 0..D {
                        let cur = self.state[d];
                        self.state[d] = cur ^ col[d];
                        pt[d] = f64::from(owen_scramble_u32(cur, seeds[d])) * INV_2_POW_32;
                    }
                } else {
                    for d in 0..D {
                        pt[d] =
                            f64::from(owen_scramble_u32(self.state[d], seeds[d])) * INV_2_POW_32;
                    }
                }

                self.index = self.index.wrapping_add(1);
            }
        } else {
            for pt in out {
                let c = self.index.trailing_ones() as usize;

                if c < 32 {
                    let col = &self.dir_cols[c];

                    for d in 0..D {
                        let cur = self.state[d];
                        self.state[d] = cur ^ col[d];
                        pt[d] = f64::from(cur) * INV_2_POW_32;
                    }
                } else {
                    for d in 0..D {
                        pt[d] = f64::from(self.state[d]) * INV_2_POW_32;
                    }
                }

                self.index = self.index.wrapping_add(1);
            }
        }
    }
}

/// Runtime-dimensional Sobol sequence generator (up to 1,024 dimensions) with
/// Gray-code fast advance and optional Owen-style nested uniform scrambling.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug)]
pub struct Sobol {
    /// Flat bit-major direction columns `dir_cols[bit * dim + d]` (`len == 32 * dim`).
    dir_cols: Vec<u32>,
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

        let mut dir_cols = vec![0_u32; 32 * dim];

        for d in 0..dim {
            let row = sobol_direction_numbers(d)?;

            for bit in 0..32 {
                dir_cols[bit * dim + d] = row[bit];
            }
        }

        let scramble = seed.map(|mut s| {
            let mut seeds = Vec::with_capacity(dim);

            for _ in 0..dim {
                seeds.push((splitmix64(&mut s) >> 32) as u32);
            }

            seeds
        });

        Ok(Self {
            dir_cols,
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
        let dim = self.state.len();
        let mut g = target_index ^ (target_index >> 1);
        self.state.fill(0);

        while g != 0 {
            let bit = g.trailing_zeros() as usize;
            let col = &self.dir_cols[bit * dim..(bit + 1) * dim];

            for (st, &dv) in self.state.iter_mut().zip(col) {
                *st ^= dv;
            }

            g &= g - 1;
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
    #[inline]
    pub fn next_into(&mut self, out: &mut [f64]) -> Result<(), StatsError> {
        let dim = self.state.len();

        if out.len() != dim {
            return Err(StatsError::LengthMismatch {
                expected: dim,
                actual: out.len(),
            });
        }

        let c = self.index.trailing_ones() as usize;

        if c < 32 {
            let col = &self.dir_cols[c * dim..(c + 1) * dim];

            if let Some(seeds) = &self.scramble {
                for (((o, st), &seed), &dv) in
                    out.iter_mut().zip(&mut self.state).zip(seeds).zip(col)
                {
                    let cur = *st;
                    *st = cur ^ dv;
                    *o = f64::from(owen_scramble_u32(cur, seed)) * INV_2_POW_32;
                }
            } else {
                for ((o, st), &dv) in out.iter_mut().zip(&mut self.state).zip(col) {
                    let cur = *st;
                    *st = cur ^ dv;
                    *o = f64::from(cur) * INV_2_POW_32;
                }
            }
        } else if let Some(seeds) = &self.scramble {
            for ((o, &st), &seed) in out.iter_mut().zip(&self.state).zip(seeds) {
                *o = f64::from(owen_scramble_u32(st, seed)) * INV_2_POW_32;
            }
        } else {
            for (o, &st) in out.iter_mut().zip(&self.state) {
                *o = f64::from(st) * INV_2_POW_32;
            }
        }

        self.index = self.index.wrapping_add(1);

        Ok(())
    }

    /// Fill `out` (`len = count * dim`) with `count` consecutive Sobol points in
    /// row-major order with **zero heap allocations** and SIMD-friendly inner
    /// XOR/conversion loops.
    ///
    /// Returns `count` (the number of points written).
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::LengthMismatch`] if `out.len()` is not a multiple
    /// of `self.dim()`.
    pub fn next_batch_into(&mut self, out: &mut [f64]) -> Result<usize, StatsError> {
        let dim = self.state.len();

        if !out.len().is_multiple_of(dim) {
            return Err(StatsError::LengthMismatch {
                expected: (out.len() / dim + 1) * dim,
                actual: out.len(),
            });
        }

        let count = out.len() / dim;

        if let Some(ref seeds) = self.scramble {
            for pt in out.chunks_exact_mut(dim) {
                let c = self.index.trailing_ones() as usize;

                if c < 32 {
                    let col = &self.dir_cols[c * dim..(c + 1) * dim];

                    for (((o, st), &seed), &dv) in
                        pt.iter_mut().zip(&mut self.state).zip(seeds).zip(col)
                    {
                        let cur = *st;
                        *st = cur ^ dv;
                        *o = f64::from(owen_scramble_u32(cur, seed)) * INV_2_POW_32;
                    }
                } else {
                    for ((o, &st), &seed) in pt.iter_mut().zip(&self.state).zip(seeds) {
                        *o = f64::from(owen_scramble_u32(st, seed)) * INV_2_POW_32;
                    }
                }

                self.index = self.index.wrapping_add(1);
            }
        } else {
            for pt in out.chunks_exact_mut(dim) {
                let c = self.index.trailing_ones() as usize;

                if c < 32 {
                    let col = &self.dir_cols[c * dim..(c + 1) * dim];
                    let (o4, o_rem) = pt.as_chunks_mut::<4>();
                    let (s4, s_rem) = self.state.as_chunks_mut::<4>();
                    let (d4, d_rem) = col.as_chunks::<4>();

                    for ((oc, sc), dc) in o4.iter_mut().zip(s4).zip(d4) {
                        let cur0 = sc[0];
                        let cur1 = sc[1];
                        let cur2 = sc[2];
                        let cur3 = sc[3];

                        sc[0] = cur0 ^ dc[0];
                        sc[1] = cur1 ^ dc[1];
                        sc[2] = cur2 ^ dc[2];
                        sc[3] = cur3 ^ dc[3];

                        oc[0] = f64::from(cur0) * INV_2_POW_32;
                        oc[1] = f64::from(cur1) * INV_2_POW_32;
                        oc[2] = f64::from(cur2) * INV_2_POW_32;
                        oc[3] = f64::from(cur3) * INV_2_POW_32;
                    }

                    for ((o, st), &dv) in o_rem.iter_mut().zip(s_rem).zip(d_rem) {
                        let cur = *st;
                        *st = cur ^ dv;
                        *o = f64::from(cur) * INV_2_POW_32;
                    }
                } else {
                    for (o, &st) in pt.iter_mut().zip(&self.state) {
                        *o = f64::from(st) * INV_2_POW_32;
                    }
                }

                self.index = self.index.wrapping_add(1);
            }
        }

        Ok(count)
    }
}

/// Zero-allocation stack-resident 64-bit Sobol sequence generator for
/// compile-time dimension `D` (`1 <= D <= MAX_SOBOL_DIM`) with `u64` indexing
/// (up to $2^{63}$ samples) and full 53-bit `f64` mantissa precision.
#[derive(Clone, Debug)]
pub struct Sobol64Fixed<const D: usize> {
    dir_cols: [[u64; D]; 64],
    state: [u64; D],
    scramble: Option<[u64; D]>,
    index: u64,
}

impl<const D: usize> Sobol64Fixed<D> {
    /// Create an unscrambled 64-bit Sobol generator in `D` dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidDimension`] if `D == 0` or `D > MAX_SOBOL_DIM`.
    pub fn new() -> Result<Self, StatsError> {
        Self::build(None)
    }

    /// Create an Owen-scrambled 64-bit Sobol generator in `D` dimensions seeded by `seed`.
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

        let mut dir_cols = [[0_u64; D]; 64];

        for d in 0..D {
            let row = sobol_direction_numbers_u64(d)?;

            for (col, &val) in dir_cols.iter_mut().zip(&row) {
                col[d] = val;
            }
        }

        let scramble = seed.map(|mut s| {
            let mut seeds = [0_u64; D];

            for slot in &mut seeds {
                *slot = splitmix64(&mut s);
            }

            seeds
        });

        Ok(Self {
            dir_cols,
            state: [0_u64; D],
            scramble,
            index: 0,
        })
    }

    /// Current 0-based `u64` point index.
    #[inline]
    #[must_use]
    pub const fn index(&self) -> u64 {
        self.index
    }

    /// Fast-forward directly to `target_index` using Gray-code bit decomposition.
    pub fn seek(&mut self, target_index: u64) {
        let mut g = target_index ^ (target_index >> 1);
        self.state.fill(0);

        while g != 0 {
            let bit = g.trailing_zeros() as usize;
            let col = &self.dir_cols[bit];

            for (st, &dv) in self.state.iter_mut().zip(col) {
                *st ^= dv;
            }

            g &= g - 1;
        }

        self.index = target_index;
    }

    /// Emit the next 53-bit precision point in `[0, 1)^D`.
    #[inline]
    pub fn next_point(&mut self) -> [f64; D] {
        let mut out = [0.0_f64; D];
        let c = self.index.trailing_ones() as usize;

        if c < 64 {
            let col = &self.dir_cols[c];

            if let Some(seeds) = &self.scramble {
                for (((o, st), &seed), &dv) in
                    out.iter_mut().zip(&mut self.state).zip(seeds).zip(col)
                {
                    let cur = *st;
                    *st = cur ^ dv;
                    *o = ((owen_scramble_u64(cur, seed) >> 11) as f64) * INV_2_POW_53;
                }
            } else {
                for ((o, st), &dv) in out.iter_mut().zip(&mut self.state).zip(col) {
                    let cur = *st;
                    *st = cur ^ dv;
                    *o = ((cur >> 11) as f64) * INV_2_POW_53;
                }
            }
        } else if let Some(seeds) = &self.scramble {
            for ((o, &st), &seed) in out.iter_mut().zip(&self.state).zip(seeds) {
                *o = ((owen_scramble_u64(st, seed) >> 11) as f64) * INV_2_POW_53;
            }
        } else {
            for (o, &st) in out.iter_mut().zip(&self.state) {
                *o = ((st >> 11) as f64) * INV_2_POW_53;
            }
        }

        self.index = self.index.wrapping_add(1);

        out
    }

    /// Fill `out` with `out.len()` consecutive 53-bit precision points with zero
    /// heap allocations.
    pub fn next_batch_into(&mut self, out: &mut [[f64; D]]) {
        for pt in out {
            *pt = self.next_point();
        }
    }
}

/// Runtime-dimensional 64-bit Sobol sequence generator (up to 1,024 dimensions)
/// supporting `u64` indexing (up to $2^{63}$ samples), full 53-bit IEEE-754
/// `f64` precision, 64-bit Owen nested uniform scrambling, and zero-allocation
/// SIMD-friendly batch generation via [`Self::next_batch_into`].
#[cfg(feature = "alloc")]
#[derive(Clone, Debug)]
pub struct Sobol64 {
    /// Flat bit-major 64-bit direction columns `dir_cols[bit * dim + d]` (`len == 64 * dim`).
    dir_cols: Vec<u64>,
    state: Vec<u64>,
    scramble: Option<Vec<u64>>,
    index: u64,
}

#[cfg(feature = "alloc")]
impl Sobol64 {
    /// Create an unscrambled 64-bit Sobol generator in `dim` dimensions (`1 <= dim <= 1024`).
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidDimension`] if `dim == 0` or `dim > MAX_SOBOL_DIM`.
    pub fn new(dim: usize) -> Result<Self, StatsError> {
        Self::build(dim, None)
    }

    /// Create an Owen-scrambled 64-bit Sobol generator in `dim` dimensions (`1 <= dim <= 1024`).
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

        let mut dir_cols = vec![0_u64; 64 * dim];

        for d in 0..dim {
            let row = sobol_direction_numbers_u64(d)?;

            for bit in 0..64 {
                dir_cols[bit * dim + d] = row[bit];
            }
        }

        let scramble = seed.map(|mut s| {
            let mut seeds = Vec::with_capacity(dim);

            for _ in 0..dim {
                seeds.push(splitmix64(&mut s));
            }

            seeds
        });

        Ok(Self {
            dir_cols,
            state: vec![0_u64; dim],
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

    /// Current 0-based `u64` point index.
    #[inline]
    #[must_use]
    pub const fn index(&self) -> u64 {
        self.index
    }

    /// Fast-forward directly to `target_index` using Gray-code bit decomposition.
    pub fn seek(&mut self, target_index: u64) {
        let dim = self.state.len();
        let mut g = target_index ^ (target_index >> 1);
        self.state.fill(0);

        while g != 0 {
            let bit = g.trailing_zeros() as usize;
            let col = &self.dir_cols[bit * dim..(bit + 1) * dim];

            for (st, &dv) in self.state.iter_mut().zip(col) {
                *st ^= dv;
            }

            g &= g - 1;
        }

        self.index = target_index;
    }

    /// Advance by `count` points in $O(d \log n)$.
    pub fn skip(&mut self, count: u64) {
        self.seek(self.index.wrapping_add(count));
    }

    /// Write the next 53-bit precision point in `[0, 1)^dim` into `out` without allocating.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::LengthMismatch`] if `out.len() != self.dim()`.
    #[inline]
    pub fn next_into(&mut self, out: &mut [f64]) -> Result<(), StatsError> {
        let dim = self.state.len();

        if out.len() != dim {
            return Err(StatsError::LengthMismatch {
                expected: dim,
                actual: out.len(),
            });
        }

        let _ = self.next_batch_into(out)?;

        Ok(())
    }

    /// Fill `out` (`len = count * dim`) with `count` consecutive 53-bit precision
    /// Sobol points in row-major order with **zero heap allocations** and
    /// SIMD-friendly 4-wide unrolled XOR/conversion loops.
    ///
    /// Returns `count`.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::LengthMismatch`] if `out.len()` is not a multiple
    /// of `self.dim()`.
    pub fn next_batch_into(&mut self, out: &mut [f64]) -> Result<usize, StatsError> {
        let dim = self.state.len();

        if !out.len().is_multiple_of(dim) {
            return Err(StatsError::LengthMismatch {
                expected: (out.len() / dim + 1) * dim,
                actual: out.len(),
            });
        }

        let count = out.len() / dim;

        if let Some(ref seeds) = self.scramble {
            for pt in out.chunks_exact_mut(dim) {
                let c = self.index.trailing_ones() as usize;

                if c < 64 {
                    let col = &self.dir_cols[c * dim..(c + 1) * dim];

                    for (((o, st), &seed), &dv) in
                        pt.iter_mut().zip(&mut self.state).zip(seeds).zip(col)
                    {
                        let cur = *st;
                        *st = cur ^ dv;
                        *o = ((owen_scramble_u64(cur, seed) >> 11) as f64) * INV_2_POW_53;
                    }
                } else {
                    for ((o, &st), &seed) in pt.iter_mut().zip(&self.state).zip(seeds) {
                        *o = ((owen_scramble_u64(st, seed) >> 11) as f64) * INV_2_POW_53;
                    }
                }

                self.index = self.index.wrapping_add(1);
            }
        } else {
            for pt in out.chunks_exact_mut(dim) {
                let c = self.index.trailing_ones() as usize;

                if c < 64 {
                    let col = &self.dir_cols[c * dim..(c + 1) * dim];
                    let (o4, o_rem) = pt.as_chunks_mut::<4>();
                    let (s4, s_rem) = self.state.as_chunks_mut::<4>();
                    let (d4, d_rem) = col.as_chunks::<4>();

                    for ((oc, sc), dc) in o4.iter_mut().zip(s4).zip(d4) {
                        let cur0 = sc[0];
                        let cur1 = sc[1];
                        let cur2 = sc[2];
                        let cur3 = sc[3];

                        sc[0] = cur0 ^ dc[0];
                        sc[1] = cur1 ^ dc[1];
                        sc[2] = cur2 ^ dc[2];
                        sc[3] = cur3 ^ dc[3];

                        oc[0] = ((cur0 >> 11) as f64) * INV_2_POW_53;
                        oc[1] = ((cur1 >> 11) as f64) * INV_2_POW_53;
                        oc[2] = ((cur2 >> 11) as f64) * INV_2_POW_53;
                        oc[3] = ((cur3 >> 11) as f64) * INV_2_POW_53;
                    }

                    for ((o, st), &dv) in o_rem.iter_mut().zip(s_rem).zip(d_rem) {
                        let cur = *st;
                        *st = cur ^ dv;
                        *o = ((cur >> 11) as f64) * INV_2_POW_53;
                    }
                } else {
                    for (o, &st) in pt.iter_mut().zip(&self.state) {
                        *o = ((st >> 11) as f64) * INV_2_POW_53;
                    }
                }

                self.index = self.index.wrapping_add(1);
            }
        }

        Ok(count)
    }
}
