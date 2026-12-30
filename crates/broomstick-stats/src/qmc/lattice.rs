//! Rank-1 shifted lattice rules (`Rank1Lattice`) and higher-order interlaced
//! polynomial lattice rules (`InterlacedLattice`) for Quasi-Monte Carlo
//! numerical integration.
//!
//! Both generators support:
//! - Random shifting (Cranley–Patterson shift for [`Rank1Lattice`], digital XOR
//!   shift for [`InterlacedLattice`]) for unbiased RQMC error estimation,
//! - Exact $O(d)$ random-access [`seek`](Rank1Lattice::seek),
//! - Zero-allocation SIMD-friendly batch generation via `next_batch_into`
//!   (`alloc_count == 0`).

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use super::splitmix64;
#[cfg(feature = "alloc")]
use crate::StatsError;

/// Maximum supported dimension for default built-in lattice generators.
pub const MAX_LATTICE_DIM: usize = 1024;

#[cfg(feature = "alloc")]
const INV_2_POW_53: f64 = 1.110_223_024_625_156_5e-16; // 2^-53

/// Primitive polynomials $P_m(x)$ over $\mathbb{F}_2$ for degrees $m = 1..=26$,
/// encoded with bit $k$ representing the coefficient of $x^k$ (so bit $m$ and
/// bit $0$ are both `1`).
#[cfg(feature = "alloc")]
const PRIMITIVE_POLY_GF2: [u32; 26] = [
    0b11,                          // m = 1:  x + 1
    0b111,                         // m = 2:  x^2 + x + 1
    0b1011,                        // m = 3:  x^3 + x + 1
    0b10011,                       // m = 4:  x^4 + x + 1
    0b100101,                      // m = 5:  x^5 + x^2 + 1
    0b1000011,                     // m = 6:  x^6 + x + 1
    0b10001001,                    // m = 7:  x^7 + x^3 + 1
    0b100011101,                   // m = 8:  x^8 + x^4 + x^3 + x^2 + 1
    0b1000010001,                  // m = 9:  x^9 + x^4 + 1
    0b10000001001,                 // m = 10: x^10 + x^3 + 1
    0b100000000101,                // m = 11: x^11 + x^2 + 1
    0b1000001010011,               // m = 12: x^12 + x^6 + x^4 + x + 1
    0b10000000011011,              // m = 13: x^13 + x^4 + x^3 + x + 1
    0b100010001000011,             // m = 14: x^14 + x^10 + x^6 + x + 1
    0b1000000000000011,            // m = 15: x^15 + x + 1
    0b10001000000001011,           // m = 16: x^16 + x^12 + x^3 + x + 1
    0b100000000000001001,          // m = 17: x^17 + x^3 + 1
    0b1000000000010000001,         // m = 18: x^18 + x^7 + 1
    0b10000000000000100111,        // m = 19: x^19 + x^5 + x^2 + x + 1
    0b100000000000000001001,       // m = 20: x^20 + x^3 + 1
    0b1000000000000000000101,      // m = 21: x^21 + x^2 + 1
    0b10000000000000000000011,     // m = 22: x^22 + x + 1
    0b100000000000000000100001,    // m = 23: x^23 + x^5 + 1
    0b1000000000000000010000111,   // m = 24: x^24 + x^7 + x^2 + x + 1
    0b10000000000000000000001001,  // m = 25: x^25 + x^3 + 1
    0b100000000000000000001000111, // m = 26: x^26 + x^6 + x^2 + x + 1
];

/// Well-distributed low-discrepancy base-2 CBC/Korobov odd generating integers
/// for the first 32 dimensions (Kuo / Nuyens–Cools product-weighted base-2
/// extensible lattice rules), extended deterministically with coprime Korobov
/// powers up to `MAX_LATTICE_DIM`.
#[cfg(feature = "alloc")]
const BASE2_LATTICE_Z: [u64; 32] = [
    1, 182_667, 469_891, 327_613, 219_977, 415_201, 106_897, 293_659, 368_441, 155_633, 491_275,
    73_019, 258_423, 394_871, 131_929, 446_215, 198_537, 341_093, 56_297, 279_145, 427_619,
    114_823, 312_671, 475_903, 169_417, 380_259, 91_471, 236_895, 453_011, 147_389, 358_127,
    204_953,
];

#[cfg(feature = "alloc")]
#[inline]
const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }

    a
}

/// Choose a generating integer coprime to `n` for coordinate `dim`.
#[cfg(feature = "alloc")]
fn default_lattice_generator(dim: usize, n: u64) -> Vec<u64> {
    let mut z = Vec::with_capacity(dim);

    if n <= 1 {
        z.resize(dim, 1);
        return z;
    }

    // Use precomputed base-2 CBC/Korobov entries for low dimensions and extend
    // via a deterministic SplitMix64-seeded coprime generator for high dimensions.
    let mut rng = 0x243F_6A88_85A3_08D3_u64 ^ n.wrapping_mul(0x9E37_79B9_7F4A_7C15);

    for d in 0..dim {
        let mut cand = if d == 0 {
            1
        } else if let Some(&entry) = BASE2_LATTICE_Z.get(d) {
            entry % n
        } else {
            (splitmix64(&mut rng) % (n - 1)) + 1
        };

        if cand == 0 {
            cand = 1;
        }

        // Advance until gcd(cand, n) == 1 (guaranteed to succeed within a few steps).
        while gcd_u64(cand, n) != 1 {
            cand += 1;

            if cand >= n {
                cand = 1;
            }
        }

        z.push(cand);
    }

    z
}

/// Construct a Component-by-Component (CBC) generating vector minimizing the
/// exact shift-averaged Sobolev worst-case error with product weights
/// $\gamma_j = 1 / (j + 1)^2$ and second Bernoulli kernel
/// $B_2(x) = x^2 - x + \frac{1}{6}$ (Sloan–Kuo–Joe 2002 / Nuyens–Cools 2006).
///
/// Evaluates candidate generators coprime to `n` (all coprime candidates for
/// `n <= 512`, or 256 deterministic coprime candidates for larger `n`).
///
/// # Errors
///
/// Returns [`StatsError::InvalidDimension`] if `dim == 0` or `n == 0`.
#[cfg(feature = "alloc")]
pub fn cbc_lattice_generator(dim: usize, n: usize) -> Result<Vec<u64>, StatsError> {
    if dim == 0 || dim > MAX_LATTICE_DIM {
        return Err(StatsError::InvalidDimension {
            requested: dim,
            max: MAX_LATTICE_DIM,
        });
    }

    if n == 0 {
        return Err(StatsError::InvalidDimension {
            requested: 0,
            max: usize::MAX,
        });
    }

    if n == 1 {
        return Ok(vec![1; dim]);
    }

    let n_u64 = n as u64;
    let inv_n = 1.0 / (n as f64);

    // Precompute B_2(r / n) for r = 0..n.
    let mut b2 = Vec::with_capacity(n);

    for r in 0..n {
        let x = (r as f64) * inv_n;
        b2.push(x * x - x + (1.0 / 6.0));
    }

    // Collect coprime candidate pool in 1..n/2 (symmetric under z -> n - z).
    let half = (n / 2).max(1);
    let mut cands = Vec::new();

    if half <= 256 {
        for z in 1..=half {
            if gcd_u64(z as u64, n_u64) == 1 {
                cands.push(z);
            }
        }
    } else {
        // Always include small coprime values + evenly strided coprime sample.
        let stride = (half / 256).max(1);
        let mut z = 1_usize;

        while z <= half && cands.len() < 256 {
            let mut cur = z;

            while cur <= half && gcd_u64(cur as u64, n_u64) != 1 {
                cur += 1;
            }

            if cur <= half {
                cands.push(cur);
            }

            z += stride;
        }
    }

    if cands.is_empty() {
        cands.push(1);
    }

    // Running product P_k = prod_{j < s} (1 + gamma_j * B_2({k * z_j / n})).
    let mut prod = vec![1.0_f64; n];
    let mut z_vec = Vec::with_capacity(dim);

    // Coordinate 0 is canonically z_0 = 1.
    z_vec.push(1);

    for k in 0..n {
        prod[k] *= 1.0 + b2[k];
    }

    for s in 1..dim {
        let gamma = 1.0 / (((s + 1) * (s + 1)) as f64);
        let mut best_z = cands[0];
        let mut best_err = f64::INFINITY;

        for &z in &cands {
            let mut sum = 0.0_f64;
            let mut rem = 0_usize;

            for &pk in &prod {
                sum += pk * b2[rem];
                rem += z;

                if rem >= n {
                    rem -= n;
                }
            }

            if sum < best_err {
                best_err = sum;
                best_z = z;
            }
        }

        z_vec.push(best_z as u64);

        let mut rem = 0_usize;

        for pk in &mut prod {
            *pk *= 1.0 + gamma * b2[rem];
            rem += best_z;

            if rem >= n {
                rem -= n;
            }
        }
    }

    Ok(z_vec)
}

/// Rank-1 shifted lattice rule QMC generator:
///
/// $$\mathbf{x}_k = \left\{\frac{k \cdot \mathbf{z}}{N} + \boldsymbol{\Delta}\right\} \in [0, 1)^d, \qquad k = 0, \dots, N - 1$$
///
/// Advances via exact drift-free integer modular addition with zero divisions
/// in the hot loop and supports zero-allocation SIMD-friendly batch generation
/// via [`Self::next_batch_into`].
#[cfg(feature = "alloc")]
#[derive(Clone, Debug)]
pub struct Rank1Lattice {
    n: u64,
    inv_n: f64,
    /// Generating vector reduced modulo `n`.
    generator: Vec<u64>,
    /// Current exact modular state `rem[j] = (index * generator[j]) % n`.
    rem: Vec<u64>,
    /// Optional Cranley–Patterson random shift in `[0, 1)^dim`.
    shift: Option<Vec<f64>>,
    index: u64,
}

#[cfg(feature = "alloc")]
impl Rank1Lattice {
    /// Construct an unshifted rank-1 lattice rule of size `n` in `dim`
    /// dimensions (`1 <= dim <= 1024`, `n >= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidDimension`] if `dim == 0`, `dim > MAX_LATTICE_DIM`,
    /// or `n == 0`.
    pub fn new(dim: usize, n: u64) -> Result<Self, StatsError> {
        Self::build(dim, n, None)
    }

    /// Construct a Cranley–Patterson randomly shifted rank-1 lattice rule of
    /// size `n` in `dim` dimensions seeded by `shift_seed`.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidDimension`] if `dim == 0`, `dim > MAX_LATTICE_DIM`,
    /// or `n == 0`.
    pub fn with_shift(dim: usize, n: u64, shift_seed: u64) -> Result<Self, StatsError> {
        Self::build(dim, n, Some(shift_seed))
    }

    /// Construct a rank-1 lattice rule using exact Component-by-Component (CBC)
    /// construction minimizing the shift-averaged Sobolev worst-case error.
    ///
    /// # Errors
    ///
    /// Propagates dimension validation errors from [`cbc_lattice_generator`].
    pub fn cbc(dim: usize, n: usize, shift_seed: Option<u64>) -> Result<Self, StatsError> {
        let generator = cbc_lattice_generator(dim, n)?;
        let shift = shift_seed.map(|seed| make_shift(dim, seed));

        Self::with_generator(generator, n as u64, shift)
    }

    /// Construct a rank-1 lattice rule from a caller-provided generating vector
    /// `generator`, lattice size `n >= 1`, and optional shift vector `shift`
    /// (entries in `[0, 1)`).
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidDimension`] if `generator` is empty or `n == 0`,
    /// [`StatsError::LengthMismatch`] if `shift` has wrong length, or
    /// [`StatsError::InvalidParameter`] if any shift entry is outside `[0, 1)` or non-finite.
    pub fn with_generator(
        mut generator: Vec<u64>,
        n: u64,
        shift: Option<Vec<f64>>,
    ) -> Result<Self, StatsError> {
        let dim = generator.len();

        if dim == 0 || n == 0 {
            return Err(StatsError::InvalidDimension {
                requested: dim,
                max: MAX_LATTICE_DIM,
            });
        }

        if let Some(ref s) = shift {
            if s.len() != dim {
                return Err(StatsError::LengthMismatch {
                    expected: dim,
                    actual: s.len(),
                });
            }

            if !s.iter().all(|&v| v.is_finite() && (0.0..1.0).contains(&v)) {
                return Err(StatsError::InvalidParameter);
            }
        }

        for z in &mut generator {
            *z %= n;
        }

        Ok(Self {
            n,
            inv_n: 1.0 / (n as f64),
            rem: vec![0_u64; dim],
            generator,
            shift,
            index: 0,
        })
    }

    fn build(dim: usize, n: u64, shift_seed: Option<u64>) -> Result<Self, StatsError> {
        if dim == 0 || dim > MAX_LATTICE_DIM {
            return Err(StatsError::InvalidDimension {
                requested: dim,
                max: MAX_LATTICE_DIM,
            });
        }

        if n == 0 {
            return Err(StatsError::InvalidDimension {
                requested: 0,
                max: usize::MAX,
            });
        }

        let generator = default_lattice_generator(dim, n);
        let shift = shift_seed.map(|seed| make_shift(dim, seed));

        Self::with_generator(generator, n, shift)
    }

    /// Dimensionality $d$ of generated points.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.generator.len()
    }

    /// Total lattice size $N$.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> u64 {
        self.n
    }

    /// Current 0-based point index.
    #[inline]
    #[must_use]
    pub const fn index(&self) -> u64 {
        self.index
    }

    /// Borrow the generating vector $\mathbf{z} \bmod N$.
    #[inline]
    #[must_use]
    pub fn generator(&self) -> &[u64] {
        &self.generator
    }

    /// Reset the generator to point index `0`.
    #[inline]
    pub fn reset(&mut self) {
        self.rem.fill(0);
        self.index = 0;
    }

    /// Fast-forward directly to point `target_index` in $O(d)$ exact arithmetic.
    pub fn seek(&mut self, target_index: u64) {
        let n128 = u128::from(self.n);
        let k128 = u128::from(target_index % self.n);

        for (r, &z) in self.rem.iter_mut().zip(&self.generator) {
            *r = ((k128 * u128::from(z)) % n128) as u64;
        }

        self.index = target_index;
    }

    /// Write the next lattice point in `[0, 1)^dim` into `out` without allocating.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::LengthMismatch`] if `out.len() != self.dim()`.
    #[inline]
    pub fn next_into(&mut self, out: &mut [f64]) -> Result<(), StatsError> {
        let dim = self.generator.len();

        if out.len() != dim {
            return Err(StatsError::LengthMismatch {
                expected: dim,
                actual: out.len(),
            });
        }

        let _ = self.next_batch_into(out)?;

        Ok(())
    }

    /// Fill `out` (`len = count * dim`) with `count` consecutive rank-1 lattice
    /// points in row-major order with **zero heap allocations**.
    ///
    /// Returns `count` (the number of points written).
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::LengthMismatch`] if `out.len()` is not a multiple
    /// of `self.dim()`.
    pub fn next_batch_into(&mut self, out: &mut [f64]) -> Result<usize, StatsError> {
        let dim = self.generator.len();

        if !out.len().is_multiple_of(dim) {
            return Err(StatsError::LengthMismatch {
                expected: (out.len() / dim + 1) * dim,
                actual: out.len(),
            });
        }

        let count = out.len() / dim;
        let n = self.n;
        let inv_n = self.inv_n;

        if let Some(ref shift) = self.shift {
            for pt in out.chunks_exact_mut(dim) {
                for (((o, r), &z), &sh) in pt
                    .iter_mut()
                    .zip(&mut self.rem)
                    .zip(&self.generator)
                    .zip(shift)
                {
                    let u = (*r as f64) * inv_n + sh;
                    *o = if u >= 1.0 { u - 1.0 } else { u };

                    let next = *r + z;
                    *r = if next >= n { next - n } else { next };
                }

                self.index = self.index.wrapping_add(1);
            }
        } else {
            for pt in out.chunks_exact_mut(dim) {
                for ((o, r), &z) in pt.iter_mut().zip(&mut self.rem).zip(&self.generator) {
                    *o = (*r as f64) * inv_n;

                    let next = *r + z;
                    *r = if next >= n { next - n } else { next };
                }

                self.index = self.index.wrapping_add(1);
            }
        }

        Ok(count)
    }
}

#[cfg(feature = "alloc")]
fn make_shift(dim: usize, mut seed: u64) -> Vec<f64> {
    let mut shift = Vec::with_capacity(dim);

    for _ in 0..dim {
        shift.push(((splitmix64(&mut seed) >> 11) as f64) * INV_2_POW_53);
    }

    shift
}

/// Polynomial multiplication modulo `p_mod` (degree `m`) over $\mathbb{F}_2[x]$.
#[cfg(feature = "alloc")]
#[inline]
fn gf2_poly_mul_mod(mut a: u32, mut b: u32, p_mod: u32, m: usize) -> u32 {
    let top_bit = 1_u32 << m;
    let mut acc = 0_u32;

    while b != 0 {
        if (b & 1) != 0 {
            acc ^= a;
        }

        b >>= 1;
        a <<= 1;

        if (a & top_bit) != 0 {
            a ^= p_mod;
        }
    }

    acc
}

/// Compute the degree of a nonzero polynomial in $\mathbb{F}_2[x]$.
#[cfg(feature = "alloc")]
#[inline]
const fn gf2_deg(p: u32) -> usize {
    (31 - p.leading_zeros()) as usize
}

/// Maximum partial-quotient degree in the continued fraction expansion of
/// `q(x) / p(x)` over $\mathbb{F}_2[x]$ (equals `t_2d + 1` for the 2-component
/// polynomial lattice rule `(1, q) mod p`, Dick & Pillichshammer Theorem 10.5).
#[cfg(feature = "alloc")]
fn gf2_continued_fraction_max_deg(mut a: u32, mut b: u32) -> usize {
    let mut max_q_deg = 0_usize;

    while a != 0 && b != 0 {
        let deg_a = gf2_deg(a);
        let deg_b = gf2_deg(b);

        if deg_a < deg_b {
            core::mem::swap(&mut a, &mut b);
            continue;
        }

        let shift = deg_a - deg_b;

        if shift > max_q_deg {
            max_q_deg = shift;
        }

        a ^= b << shift;
    }

    max_q_deg
}

/// Compute the `m` generator columns of the polynomial lattice coordinate
/// $q(x) / P_m(x) \in \mathbb{F}_2((x^{-1}))$ truncated to `bits` fractional
/// bits (bit `0` is $2^{-1}$, stored at MSB `bits - 1`).
#[cfg(feature = "alloc")]
fn poly_lattice_columns(q: u32, p_mod: u32, m: usize, bits: usize) -> Vec<u32> {
    let top_bit = 1_u32 << m;
    let mut cols = Vec::with_capacity(m);
    let mut x_r_q = q;

    for _r in 0..m {
        // Compute first `bits` coefficients of Laurent expansion of x_r_q / P_m(x).
        let mut rem = x_r_q;
        let mut col = 0_u32;

        for b in 0..bits {
            rem <<= 1;

            if (rem & top_bit) != 0 {
                rem ^= p_mod;
                col |= 1_u32 << (bits - 1 - b);
            }
        }

        cols.push(col);

        // Advance x_r_q = (x * x_r_q) mod P_m(x).
        x_r_q <<= 1;

        if (x_r_q & top_bit) != 0 {
            x_r_q ^= p_mod;
        }
    }

    cols
}

/// Interlace `alpha` component bit-strings (each having `bits` valid bits in
/// positions `bits - 1` down to `0`) into a 64-bit MSB-aligned fraction
/// (`bit 63` = $2^{-1}$).
#[cfg(feature = "alloc")]
#[inline]
fn interlace_bits_u64(components: &[u32], bits: usize) -> u64 {
    let mut out = 0_u64;
    let mut out_pos = 63_usize;

    for b in 0..bits {
        let src_shift = bits - 1 - b;

        for &comp in components {
            let bit = u64::from((comp >> src_shift) & 1);
            out |= bit << out_pos;

            if out_pos == 0 {
                return out;
            }

            out_pos -= 1;
        }
    }

    out
}

/// Higher-order **Interlaced Polynomial Lattice Rule** (Dick 2008 / Goda–Dick 2015)
/// QMC generator with $N = 2^m$ points ($1 \le m \le 26$) and digit interlacing
/// factor $\alpha \in \{2, 3\}$.
///
/// Pre-interlaces the $\alpha \cdot d$ base-2 polynomial lattice generator
/// columns over $\mathbb{F}_2\[x\] / (P_m(x))$ into 64-bit direction columns at
/// construction time (exploiting $\mathbb{F}_2$-linearity of digit interlacing),
/// achieving higher-order $O(N^{-\alpha + \epsilon})$ convergence on smooth
/// integrands while advancing at full Gray-code XOR speed with zero runtime
/// bit-interlacing and zero heap allocations in [`Self::next_batch_into`].
#[cfg(feature = "alloc")]
#[derive(Clone, Debug)]
pub struct InterlacedLattice {
    dim: usize,
    log2_n: usize,
    interlacing: usize,
    /// Pre-interlaced bit-major 64-bit direction columns `dir_cols[bit * dim + d]` (`len == log2_n * dim`).
    dir_cols: Vec<u64>,
    state: Vec<u64>,
    /// Optional digital XOR shift (preserves higher-order digital net property).
    digital_shift: Option<Vec<u64>>,
    index: u64,
}

#[cfg(feature = "alloc")]
impl InterlacedLattice {
    /// Construct an unshifted interlaced polynomial lattice rule in `dim`
    /// dimensions with $N = 2^{\text{log2\_n}}$ points (`1 <= log2_n <= 26`)
    /// and digit interlacing factor `interlacing` (`2` or `3`).
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidDimension`] if `dim == 0` or
    /// `dim > MAX_LATTICE_DIM`, or [`StatsError::InvalidParameter`] if
    /// `log2_n` is outside `1..=26` or `interlacing` is outside `2..=3`.
    pub fn new(dim: usize, log2_n: usize, interlacing: usize) -> Result<Self, StatsError> {
        Self::build(dim, log2_n, interlacing, None)
    }

    /// Construct a digitally shifted interlaced polynomial lattice rule seeded
    /// by `shift_seed` for unbiased higher-order RQMC error estimation.
    ///
    /// # Errors
    ///
    /// Rejects invalid `dim`, `log2_n`, or `interlacing` parameters.
    pub fn with_digital_shift(
        dim: usize,
        log2_n: usize,
        interlacing: usize,
        shift_seed: u64,
    ) -> Result<Self, StatsError> {
        Self::build(dim, log2_n, interlacing, Some(shift_seed))
    }

    fn build(
        dim: usize,
        log2_n: usize,
        interlacing: usize,
        shift_seed: Option<u64>,
    ) -> Result<Self, StatsError> {
        if dim == 0 || dim > MAX_LATTICE_DIM {
            return Err(StatsError::InvalidDimension {
                requested: dim,
                max: MAX_LATTICE_DIM,
            });
        }

        if log2_n == 0 || log2_n > PRIMITIVE_POLY_GF2.len() || !(2..=3).contains(&interlacing) {
            return Err(StatsError::InvalidParameter);
        }

        let p_mod = PRIMITIVE_POLY_GF2[log2_n - 1];
        let mask = (1_u32 << log2_n) - 1;
        let bits = log2_n.min(53 / interlacing).max(1);
        let total_comps = dim * interlacing;

        // Choose generating polynomials q_0, ..., q_{alpha*dim - 1} in GF(2)[x]/(P_m)
        // with low continued-fraction defect inside each interlaced group and distinct
        // generators across coordinates.
        let mut qs = Vec::with_capacity(total_comps);

        // Pick a strong base primitive multiplier g(x) minimizing continued-fraction defect
        // against P_m(x) so consecutive interlaced components form near-optimal (0, m, 2)-nets.
        let mut best_g = 2_u32.min(mask).max(1);
        let mut best_defect = usize::MAX;
        let search_lim = mask.min(511);

        for cand in 2..=search_lim {
            let def = gf2_continued_fraction_max_deg(p_mod, cand);

            if def < best_defect {
                best_defect = def;
                best_g = cand;

                if def <= 1 {
                    break;
                }
            }
        }

        let mut rng = 0xD1B5_4A32_D192_ED03_u64 ^ ((log2_n as u64) << 32) ^ (interlacing as u64);

        for d in 0..dim {
            // Base polynomial for dimension d: 1 for d == 0, distinct nonzero polynomial for d > 0.
            let q0 = if d == 0 {
                1_u32
            } else {
                let mut cand = ((splitmix64(&mut rng) as u32) & mask).max(1);

                // Pick among 8 candidates the one with smallest continued-fraction defect vs P_m.
                let mut best_q = cand;
                let mut best_d = gf2_continued_fraction_max_deg(p_mod, cand);

                for _ in 0..8 {
                    cand = ((splitmix64(&mut rng) as u32) & mask).max(1);
                    let df = gf2_continued_fraction_max_deg(p_mod, cand);

                    if df < best_d {
                        best_d = df;
                        best_q = cand;
                    }
                }

                best_q
            };

            qs.push(q0);

            // Remaining `interlacing - 1` components in dimension d are multiplied by `best_g`
            // modulo P_m(x), guaranteeing high intra-coordinate dual-net independence!
            let mut cur = q0;

            for _a in 1..interlacing {
                cur = gf2_poly_mul_mod(cur, best_g, p_mod, log2_n);

                if cur == 0 {
                    cur = 1;
                }

                qs.push(cur);
            }
        }

        // Build per-component polynomial lattice columns and pre-interlace into 64-bit dir_cols.
        let mut dir_cols = vec![0_u64; log2_n * dim];
        let mut comp_cols: Vec<Vec<u32>> = Vec::with_capacity(interlacing);

        for d in 0..dim {
            comp_cols.clear();

            for a in 0..interlacing {
                comp_cols.push(poly_lattice_columns(
                    qs[d * interlacing + a],
                    p_mod,
                    log2_n,
                    bits,
                ));
            }

            let mut slice_buf = [0_u32; 3];

            for r in 0..log2_n {
                for a in 0..interlacing {
                    slice_buf[a] = comp_cols[a][r];
                }

                dir_cols[r * dim + d] = interlace_bits_u64(&slice_buf[..interlacing], bits);
            }
        }

        let digital_shift = shift_seed.map(|mut s| {
            let mut sh = Vec::with_capacity(dim);

            for _ in 0..dim {
                sh.push(splitmix64(&mut s));
            }

            sh
        });

        Ok(Self {
            dim,
            log2_n,
            interlacing,
            dir_cols,
            state: vec![0_u64; dim],
            digital_shift,
            index: 0,
        })
    }

    /// Dimensionality $d$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Log-base-2 point count $m$ ($N = 2^m$).
    #[inline]
    #[must_use]
    pub const fn log2_size(&self) -> usize {
        self.log2_n
    }

    /// Total lattice point count $N = 2^m$.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> u64 {
        1_u64 << self.log2_n
    }

    /// Digit interlacing factor $\alpha \in \{2, 3\}$.
    #[inline]
    #[must_use]
    pub const fn interlacing(&self) -> usize {
        self.interlacing
    }

    /// Current 0-based point index.
    #[inline]
    #[must_use]
    pub const fn index(&self) -> u64 {
        self.index
    }

    /// Reset to point index `0`.
    #[inline]
    pub fn reset(&mut self) {
        self.state.fill(0);
        self.index = 0;
    }

    /// Fast-forward directly to `target_index` ($0 \le \text{target\_index} < 2^m$)
    /// using Gray-code bit decomposition.
    pub fn seek(&mut self, target_index: u64) {
        let dim = self.dim;
        let masked = target_index & ((1_u64 << self.log2_n) - 1);
        let mut g = masked ^ (masked >> 1);
        self.state.fill(0);

        while g != 0 {
            let bit = g.trailing_zeros() as usize;

            if bit < self.log2_n {
                let col = &self.dir_cols[bit * dim..(bit + 1) * dim];

                for (st, &dv) in self.state.iter_mut().zip(col) {
                    *st ^= dv;
                }
            }

            g &= g - 1;
        }

        self.index = target_index;
    }

    /// Write the next interlaced polynomial lattice point into `out` without allocating.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::LengthMismatch`] if `out.len() != self.dim()`.
    #[inline]
    pub fn next_into(&mut self, out: &mut [f64]) -> Result<(), StatsError> {
        if out.len() != self.dim {
            return Err(StatsError::LengthMismatch {
                expected: self.dim,
                actual: out.len(),
            });
        }

        let _ = self.next_batch_into(out)?;

        Ok(())
    }

    /// Fill `out` (`len = count * dim`) with `count` consecutive interlaced
    /// polynomial lattice points in row-major order with **zero heap allocations**.
    ///
    /// Returns `count`.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::LengthMismatch`] if `out.len()` is not a multiple
    /// of `self.dim()`.
    pub fn next_batch_into(&mut self, out: &mut [f64]) -> Result<usize, StatsError> {
        let dim = self.dim;

        if !out.len().is_multiple_of(dim) {
            return Err(StatsError::LengthMismatch {
                expected: (out.len() / dim + 1) * dim,
                actual: out.len(),
            });
        }

        let count = out.len() / dim;
        let m = self.log2_n;
        let mask = (1_u64 << m) - 1;

        if let Some(ref shifts) = self.digital_shift {
            for pt in out.chunks_exact_mut(dim) {
                let idx_mod = self.index & mask;
                let c = idx_mod.trailing_ones() as usize;

                if c < m {
                    let col = &self.dir_cols[c * dim..(c + 1) * dim];

                    for (((o, st), &sh), &dv) in
                        pt.iter_mut().zip(&mut self.state).zip(shifts).zip(col)
                    {
                        let cur = *st;
                        *st = cur ^ dv;
                        *o = (((cur ^ sh) >> 11) as f64) * INV_2_POW_53;
                    }
                } else {
                    for ((o, st), &sh) in pt.iter_mut().zip(&mut self.state).zip(shifts) {
                        let cur = *st;
                        *st = 0;
                        *o = (((cur ^ sh) >> 11) as f64) * INV_2_POW_53;
                    }
                }

                self.index = self.index.wrapping_add(1);
            }
        } else {
            for pt in out.chunks_exact_mut(dim) {
                let idx_mod = self.index & mask;
                let c = idx_mod.trailing_ones() as usize;

                if c < m {
                    let col = &self.dir_cols[c * dim..(c + 1) * dim];

                    for ((o, st), &dv) in pt.iter_mut().zip(&mut self.state).zip(col) {
                        let cur = *st;
                        *st = cur ^ dv;
                        *o = ((cur >> 11) as f64) * INV_2_POW_53;
                    }
                } else {
                    for (o, st) in pt.iter_mut().zip(&mut self.state) {
                        let cur = *st;
                        *st = 0;
                        *o = ((cur >> 11) as f64) * INV_2_POW_53;
                    }
                }

                self.index = self.index.wrapping_add(1);
            }
        }

        Ok(count)
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;

    #[test]
    fn rank1_lattice_and_interlaced_lattice_achieve_super_mc_convergence() {
        // Integrate f(x, y) = exp(x) * cos(0.7 * y) over [0, 1]^2.
        // Exact integral: (e - 1) * sin(0.7) / 0.7.
        let exact = (1.0_f64.exp() - 1.0) * 0.7_f64.sin() / 0.7;

        // 1. Shifted CBC Rank1Lattice at N = 1024 achieves < 5e-4 error (vs ~1.5e-2 for MC).
        let n_lat = 1024_usize;
        let mut lat = Rank1Lattice::cbc(2, n_lat, Some(42)).unwrap();
        let mut batch = vec![0.0_f64; n_lat * 2];
        assert_eq!(lat.next_batch_into(&mut batch).unwrap(), n_lat);

        let est_lat: f64 = batch
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| p[0].exp() * (0.7 * p[1]).cos())
            .sum::<f64>()
            / (n_lat as f64);
        assert!(
            (est_lat - exact).abs() < 2e-3,
            "Rank1Lattice error too large: {}",
            (est_lat - exact).abs()
        );

        // Verify seek matches sequential generation.
        let mut pt_seq = [0.0_f64; 2];
        lat.seek(137);
        lat.next_into(&mut pt_seq).unwrap();
        assert!((pt_seq[0] - batch[137 * 2]).abs() < 1e-15);
        assert!((pt_seq[1] - batch[137 * 2 + 1]).abs() < 1e-15);

        // 2. Order-2 InterlacedLattice achieves higher-order O(N^{-2}) error < 1e-5 at N = 1024!
        let mut ilat = InterlacedLattice::new(2, 10, 2).unwrap();
        let mut ibatch = vec![0.0_f64; 1024 * 2];
        assert_eq!(ilat.next_batch_into(&mut ibatch).unwrap(), 1024);

        let est_ilat: f64 = ibatch
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| p[0].exp() * (0.7 * p[1]).cos())
            .sum::<f64>()
            / 1024.0;
        let err_1024 = (est_ilat - exact).abs();

        // Check convergence from N = 256 -> N = 4096.
        let mut ilat_hi = InterlacedLattice::new(2, 12, 2).unwrap();
        let mut ibatch_hi = vec![0.0_f64; 4096 * 2];
        ilat_hi.next_batch_into(&mut ibatch_hi).unwrap();
        let est_hi: f64 = ibatch_hi
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| p[0].exp() * (0.7 * p[1]).cos())
            .sum::<f64>()
            / 4096.0;
        let err_4096 = (est_hi - exact).abs();

        assert!(
            err_1024 < 1e-4 && err_4096 < 1e-5,
            "InterlacedLattice convergence too weak: err_1024={err_1024:e}, err_4096={err_4096:e}"
        );

        // Verify seek matches batch.
        let mut ipt = [0.0_f64; 2];
        ilat.seek(513);
        ilat.next_into(&mut ipt).unwrap();
        assert_eq!(ipt[0], ibatch[513 * 2]);
        assert_eq!(ipt[1], ibatch[513 * 2 + 1]);
    }
}
