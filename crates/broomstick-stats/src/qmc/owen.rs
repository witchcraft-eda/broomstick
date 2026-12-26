//! Randomized Owen-scrambled Sobol sequences and unbiased RQMC integration
//! (`OwenSobol`, `OwenSobolFixed`, `owen_sobol_integrate`).
//!
//! Combines 32-bit nested uniform Owen scrambling (Laine–Karras / Burley 2020)
//! with deterministic 21-bit sub-cell randomization so every coordinate lies
//! strictly in the open interval $(0, 1)$, preserves every base-2 $(t, m, s)$-net
//! dyadic stratification up to $2^{32}$ points, and achieves $O(N^{-3/2})$
//! root-mean-square error on smooth integrands with unbiased replicate error bars.
//!
//! Pure `#![no_std]` (`OwenSobol` and `owen_sobol_integrate` require `alloc`)
//! with `#![forbid(unsafe_code)]`.

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

use super::sobol::{owen_scramble_u32, sobol_direction_numbers};
use super::sobol_table::MAX_SOBOL_DIM;
use super::splitmix64;
use crate::StatsError;

const INV_2_POW_32: f64 = 2.328_306_436_538_696_3e-10; // 2^-32
const INV_2_POW_21: f64 = 4.768_371_582_031_25e-7; // 2^-21

/// Convert a 32-bit Sobol integer coordinate `x` into a full 53-bit unbiased
/// open-interval uniform in `(0, 1)` using nested Owen scrambling on the top
/// 32 bits and an independent hashed 21-bit sub-cell jitter strictly within
/// the dyadic cell `[s32 / 2^32, (s32 + 1) / 2^32)`.
#[inline]
fn owen_point_53(x: u32, scramble_seed: u32, subcell_seed: u64, point_idx: u32) -> f64 {
    let s32 = owen_scramble_u32(x, scramble_seed);

    let mut h =
        subcell_seed ^ (u64::from(point_idx).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ u64::from(s32);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;

    // 21-bit sub-cell midpoint strictly inside (0, 1), eliminating 2^-33 truncation bias.
    let low21 = (h >> 43) as u32;
    let frac = (f64::from(low21) + 0.5) * INV_2_POW_21;

    (f64::from(s32) + frac) * INV_2_POW_32
}

/// Zero-allocation stack-resident randomized Owen-scrambled Sobol generator
/// for compile-time fixed dimension `D` (`1 <= D <= MAX_SOBOL_DIM`).
///
/// Every coordinate lies strictly in `(0, 1)` with exact marginal expectation
/// `0.5` to IEEE-754 double precision, while strictly preserving all base-2
/// $(t, m, s)$-net stratification properties of the Sobol digital net.
#[derive(Clone, Debug)]
pub struct OwenSobolFixed<const D: usize> {
    /// Transposed bit-major direction columns `[bit][dim]` for contiguous SIMD XOR.
    dir_cols: [[u32; D]; 32],
    state: [u32; D],
    scramble_seeds: [u32; D],
    subcell_seeds: [u64; D],
    index: u32,
}

impl<const D: usize> OwenSobolFixed<D> {
    /// Construct a new randomized Owen-scrambled Sobol generator in `D` dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidDimension`] if `D == 0` or `D > MAX_SOBOL_DIM`.
    pub fn new(seed: u64) -> Result<Self, StatsError> {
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

        let mut seq = Self {
            dir_cols,
            state: [0_u32; D],
            scramble_seeds: [0_u32; D],
            subcell_seeds: [0_u64; D],
            index: 0,
        };

        seq.reseed(seed);

        Ok(seq)
    }

    /// Re-randomize the nested Owen scrambling tree with a new `seed` and rewind
    /// to point index `0` without rebuilding direction numbers.
    pub fn reseed(&mut self, mut seed: u64) {
        for d in 0..D {
            self.scramble_seeds[d] = (splitmix64(&mut seed) >> 32) as u32;
            self.subcell_seeds[d] = splitmix64(&mut seed);
            self.state[d] = 0;
        }

        self.index = 0;
    }

    /// Current 0-based point index.
    #[inline]
    #[must_use]
    pub const fn index(&self) -> u32 {
        self.index
    }

    /// Fast-forward directly to `target_index` via Gray-code bit decomposition.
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

    /// Emit the next randomized point in `(0, 1)^D`.
    #[inline]
    pub fn next_point(&mut self) -> [f64; D] {
        let mut out = [0.0_f64; D];
        let idx = self.index;
        let c = idx.trailing_ones() as usize;

        if c < 32 {
            let col = &self.dir_cols[c];

            for ((((o, st), &sc), &sub), &dv) in out
                .iter_mut()
                .zip(&mut self.state)
                .zip(&self.scramble_seeds)
                .zip(&self.subcell_seeds)
                .zip(col)
            {
                let cur = *st;
                *st = cur ^ dv;
                *o = owen_point_53(cur, sc, sub, idx);
            }
        } else {
            for (((o, &st), &sc), &sub) in out
                .iter_mut()
                .zip(&self.state)
                .zip(&self.scramble_seeds)
                .zip(&self.subcell_seeds)
            {
                *o = owen_point_53(st, sc, sub, idx);
            }
        }

        self.index = self.index.wrapping_add(1);

        out
    }
}

/// Runtime-dimensional randomized Owen-scrambled Sobol sequence generator
/// (`1 <= dim <= 1024`) with 53-bit unbiased open-interval coordinates in `(0, 1)^dim`.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug)]
pub struct OwenSobol {
    /// Flat bit-major direction columns `dir_cols[bit * dim + d]` (`len == 32 * dim`).
    dir_cols: Vec<u32>,
    state: Vec<u32>,
    scramble_seeds: Vec<u32>,
    subcell_seeds: Vec<u64>,
    index: u32,
}

#[cfg(feature = "alloc")]
impl OwenSobol {
    /// Construct a randomized Owen-scrambled Sobol generator in `dim` dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidDimension`] if `dim == 0` or `dim > MAX_SOBOL_DIM`.
    pub fn new(dim: usize, seed: u64) -> Result<Self, StatsError> {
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

        let mut seq = Self {
            dir_cols,
            state: vec![0_u32; dim],
            scramble_seeds: vec![0_u32; dim],
            subcell_seeds: vec![0_u64; dim],
            index: 0,
        };

        seq.reseed(seed);

        Ok(seq)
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

    /// Re-randomize the nested Owen scrambling tree with a new `seed` and reset
    /// to point index `0` without reallocating or recomputing direction numbers.
    pub fn reseed(&mut self, mut seed: u64) {
        let dim = self.state.len();

        for d in 0..dim {
            self.scramble_seeds[d] = (splitmix64(&mut seed) >> 32) as u32;
            self.subcell_seeds[d] = splitmix64(&mut seed);
            self.state[d] = 0;
        }

        self.index = 0;
    }

    /// Fast-forward directly to `target_index` via Gray-code decomposition.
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

    /// Write the next randomized point in `(0, 1)^dim` into `out` without allocating.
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

        let idx = self.index;
        let c = idx.trailing_ones() as usize;

        if c < 32 {
            let col = &self.dir_cols[c * dim..(c + 1) * dim];

            for ((((o, st), &sc), &sub), &dv) in out
                .iter_mut()
                .zip(&mut self.state)
                .zip(&self.scramble_seeds)
                .zip(&self.subcell_seeds)
                .zip(col)
            {
                let cur = *st;
                *st = cur ^ dv;
                *o = owen_point_53(cur, sc, sub, idx);
            }
        } else {
            for (((o, &st), &sc), &sub) in out
                .iter_mut()
                .zip(&self.state)
                .zip(&self.scramble_seeds)
                .zip(&self.subcell_seeds)
            {
                *o = owen_point_53(st, sc, sub, idx);
            }
        }

        self.index = self.index.wrapping_add(1);

        Ok(())
    }
}

/// Unbiased randomized quasi-Monte Carlo (RQMC) integral estimate returned by
/// [`owen_sobol_integrate`].
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RandomizedQmcEstimate {
    /// Grand mean across all independent Owen-scrambled replicates.
    pub mean: f64,
    /// Unbiased standard error $\hat{s} / \sqrt{R}$ estimated from the replicate means
    /// (`0.0` when `replicates == 1`).
    pub std_error: f64,
    /// Individual replicate sample means (`len == replicates`).
    pub replicate_means: Vec<f64>,
    /// Number of Sobol points evaluated per replicate.
    pub samples_per_replicate: usize,
    /// Total integrand evaluations (`samples_per_replicate * replicates`).
    pub total_evaluations: usize,
}

/// Estimate the $d$-dimensional unit-hypercube integral
/// $I = \int_{(0,1)^d} f(\mathbf{u}) \, d\mathbf{u}$ using `replicates`
/// independent Owen-scrambled Sobol nets of `samples_per_replicate` points each.
///
/// For optimal $O(N^{-3/2})$ root-mean-square error decay on smooth integrands,
/// choose `samples_per_replicate` as a power of two ($N = 2^m$) and `replicates >= 8`
/// for reliable replicate standard-error bars.
///
/// # Errors
///
/// Returns [`StatsError::InvalidDimension`] if `dim == 0` or `dim > MAX_SOBOL_DIM`,
/// [`StatsError::InvalidSampleCount`] if `samples_per_replicate == 0` or `replicates == 0`,
/// or [`StatsError::InvalidParameter`] if the integrand returns a non-finite value.
#[cfg(feature = "alloc")]
pub fn owen_sobol_integrate<F>(
    dim: usize,
    samples_per_replicate: usize,
    replicates: usize,
    mut seed: u64,
    mut integrand: F,
) -> Result<RandomizedQmcEstimate, StatsError>
where
    F: FnMut(&[f64]) -> f64,
{
    if samples_per_replicate == 0 || replicates == 0 {
        return Err(StatsError::InvalidSampleCount);
    }

    let total_evaluations = samples_per_replicate
        .checked_mul(replicates)
        .ok_or(StatsError::InvalidSampleCount)?;

    let mut seq = OwenSobol::new(dim, splitmix64(&mut seed))?;
    let mut point = vec![0.0_f64; dim];
    let mut replicate_means = Vec::with_capacity(replicates);

    for r in 0..replicates {
        if r > 0 {
            seq.reseed(splitmix64(&mut seed));
        }

        // Kahan compensated summation within each net replicate.
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;

        for _ in 0..samples_per_replicate {
            seq.next_into(&mut point)?;
            let val = integrand(&point);

            if !val.is_finite() {
                return Err(StatsError::InvalidParameter);
            }

            let y = val - comp;
            let t = sum + y;
            comp = (t - sum) - y;
            sum = t;
        }

        replicate_means.push(sum / (samples_per_replicate as f64));
    }

    let mean = replicate_means.iter().sum::<f64>() / (replicates as f64);

    let std_error = if replicates > 1 {
        let ss: f64 = replicate_means
            .iter()
            .map(|&m| {
                let d = m - mean;
                d * d
            })
            .sum();
        let var = ss / ((replicates - 1) as f64);

        (var / (replicates as f64)).sqrt()
    } else {
        0.0
    };

    Ok(RandomizedQmcEstimate {
        mean,
        std_error,
        replicate_means,
        samples_per_replicate,
        total_evaluations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owen_sobol_preserves_2d_elementary_interval_stratification() {
        // Any 2^6 = 64 point 2D Sobol net is a (0, 6, 2)-net: every elementary
        // interval of area 1/64 (e.g. 8x8, 4x16, 16x4, 1x64, 64x1) must contain
        // EXACTLY one point after nested Owen scrambling!
        let mut seq = OwenSobolFixed::<2>::new(0xDEAD_BEEF_1234).unwrap();
        let mut pts = [[0.0_f64; 2]; 64];

        for slot in &mut pts {
            *slot = seq.next_point();
            assert!(slot[0] > 0.0 && slot[0] < 1.0);
            assert!(slot[1] > 0.0 && slot[1] < 1.0);
        }

        for &(nx, ny) in &[(8_usize, 8_usize), (4, 16), (16, 4), (1, 64), (64, 1)] {
            let mut counts = [0_u8; 64];

            for p in &pts {
                let ix = (p[0] * (nx as f64)) as usize;
                let iy = (p[1] * (ny as f64)) as usize;
                counts[ix * ny + iy] += 1;
            }

            assert!(
                counts.iter().all(|&c| c == 1),
                "broken ({nx}x{ny}) elementary interval stratification: {counts:?}"
            );
        }
    }

    #[test]
    fn owen_sobol_seek_matches_sequential() {
        let mut seq = OwenSobolFixed::<4>::new(999).unwrap();
        let mut jumped = OwenSobolFixed::<4>::new(999).unwrap();

        for _ in 0..37 {
            let _ = seq.next_point();
        }

        jumped.seek(37);

        for _ in 0..16 {
            assert_eq!(seq.next_point(), jumped.next_point());
        }
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn owen_sobol_achieves_super_mc_convergence_on_smooth_integrand() {
        // Smooth 3D separable integrand on (0, 1)^3:
        // f(x, y, z) = exp(x) * cos(y) * (1 + z^2)
        // Exact integral = (e - 1) * sin(1) * (4/3).
        let exact = (core::f64::consts::E - 1.0) * 1.0_f64.sin() * (4.0 / 3.0);
        let integrand = |u: &[f64]| u[0].exp() * u[1].cos() * (1.0 + u[2] * u[2]);

        let est_small = owen_sobol_integrate(3, 64, 24, 101, integrand).unwrap();
        let est_mid = owen_sobol_integrate(3, 512, 24, 202, integrand).unwrap();
        let est_large = owen_sobol_integrate(3, 4096, 24, 303, integrand).unwrap();

        // Grand means must be unbiased within 5 standard errors (or 1e-10 floor).
        assert!((est_small.mean - exact).abs() < (5.0 * est_small.std_error).max(1e-10));
        assert!((est_mid.mean - exact).abs() < (5.0 * est_mid.std_error).max(1e-10));
        assert!((est_large.mean - exact).abs() < (5.0 * est_large.std_error).max(1e-10));

        // Empirical convergence slope of replicate RMSE from N=64 -> N=4096 (factor 64):
        // MC decays as 64^-0.5 = 1/8; Owen-scrambled Sobol decays near 64^-1.5 = 1/512!
        let rmse = |est: &RandomizedQmcEstimate| -> f64 {
            let mse: f64 = est
                .replicate_means
                .iter()
                .map(|&m| (m - exact) * (m - exact))
                .sum::<f64>()
                / (est.replicate_means.len() as f64);
            mse.sqrt()
        };

        let r_small = rmse(&est_small);
        let r_large = rmse(&est_large);
        let ratio = r_small / r_large;
        let slope = -ratio.ln() / (4096.0_f64 / 64.0).ln();

        assert!(
            slope < -1.2 && r_large < 2e-5,
            "expected super-1/sqrt(N) Owen-Sobol decay (slope < -1.2), got slope={slope:.3}, r64={r_small:.3e}, r4096={r_large:.3e}"
        );
    }
}
