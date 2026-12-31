//! Exact 256-layer Marsaglia–Tsang / Doornik Ziggurat samplers for the
//! standard normal $\mathcal{N}(0, 1)$ and standard exponential
//! $\operatorname{Exp}(1)$ distributions.
//!
//! Pure `#![no_std]`, zero-allocation, `#![forbid(unsafe_code)]`, using
//! 60-digit precomputed `const` tables and disjoint bit extraction (avoiding
//! the classical Marsaglia–Tsang bit-reuse correlation) with Marsaglia's exact
//! tail fallback for $|X| > R$.

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Elementary as _;

use super::ziggurat_tables::{EXP_F, EXP_R, EXP_X, NORM_F, NORM_R, NORM_X};
use super::{INV_2_POW_53, RngCore};

/// Exact 256-layer Marsaglia–Tsang / Doornik Ziggurat sampler namespace.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ziggurat;

impl Ziggurat {
    /// Sample a standard normal variate $Z \sim \mathcal{N}(0, 1)$ using the
    /// exact 256-layer Ziggurat method with Marsaglia's tail fallback.
    #[inline]
    pub fn sample_normal<R: RngCore + ?Sized>(rng: &mut R) -> f64 {
        sample_normal(rng)
    }

    /// Sample a standard exponential variate $E \sim \operatorname{Exp}(1)$
    /// using the exact 256-layer Ziggurat method with exact memoryless tail.
    #[inline]
    pub fn sample_exponential<R: RngCore + ?Sized>(rng: &mut R) -> f64 {
        sample_exponential(rng)
    }

    /// Fill `out` with independent $\mathcal{N}(0, 1)$ draws.
    #[inline]
    pub fn fill_normal_f64<R: RngCore + ?Sized>(rng: &mut R, out: &mut [f64]) {
        fill_normal_f64(rng, out);
    }

    /// Fill `out` with independent $\operatorname{Exp}(1)$ draws.
    #[inline]
    pub fn fill_exponential_f64<R: RngCore + ?Sized>(rng: &mut R, out: &mut [f64]) {
        fill_exponential_f64(rng, out);
    }
}

/// Exact Marsaglia polar/wedge tail sampler for $|Z| > R$ ($R \approx 3.65415$).
#[inline(never)]
fn sample_normal_tail<R: RngCore + ?Sized>(rng: &mut R, negative: bool) -> f64 {
    const INV_R: f64 = 1.0 / NORM_R;

    loop {
        let u1 = rng.next_f64_open();
        let u2 = rng.next_f64_open();

        let x = -u1.ln() * INV_R;
        let y = -u2.ln();

        if 2.0 * y >= x * x {
            let val = NORM_R + x;
            return if negative { -val } else { val };
        }
    }
}

/// Sample a standard normal variate $Z \sim \mathcal{N}(0, 1)$ via the exact
/// 256-layer Ziggurat algorithm.
///
/// Uses disjoint bit fields from a single `next_u64()` draw on the ~98.9%
/// fast path (bits `0..8` for layer index, bit `8` for sign, bits `11..64`
/// for the 53-bit uniform mantissa).
#[inline]
pub fn sample_normal<R: RngCore + ?Sized>(rng: &mut R) -> f64 {
    loop {
        let bits = rng.next_u64();
        let layer = (bits & 0xFF) as usize;
        let negative = (bits & 0x100) != 0;
        let u_unit = (((bits >> 11) as f64) + 0.5) * INV_2_POW_53;
        let x = u_unit * NORM_X[layer];

        if x < NORM_X[layer + 1] {
            return if negative { -x } else { x };
        }

        if layer == 0 {
            return sample_normal_tail(rng, negative);
        }

        let f_lo = NORM_F[layer];
        let f_hi = NORM_F[layer + 1];
        let v = rng.next_f64_unit();

        if f_lo + v * (f_hi - f_lo) < (-0.5 * x * x).exp() {
            return if negative { -x } else { x };
        }
    }
}

/// Sample a standard exponential variate $E \sim \operatorname{Exp}(1)$ via
/// the exact 256-layer Ziggurat algorithm.
///
/// Uses disjoint bit fields from a single `next_u64()` draw on the ~98.9%
/// fast path and handles the tail $E > R$ iteratively via the exact memoryless
/// property of the exponential distribution.
#[inline]
pub fn sample_exponential<R: RngCore + ?Sized>(rng: &mut R) -> f64 {
    let mut tail_offset = 0.0_f64;

    loop {
        let bits = rng.next_u64();
        let layer = (bits & 0xFF) as usize;
        let u_unit = (((bits >> 11) as f64) + 0.5) * INV_2_POW_53;
        let x = u_unit * EXP_X[layer];

        if x < EXP_X[layer + 1] {
            return tail_offset + x;
        }

        if layer == 0 {
            tail_offset += EXP_R;
            continue;
        }

        let f_lo = EXP_F[layer];
        let f_hi = EXP_F[layer + 1];
        let v = rng.next_f64_unit();

        if f_lo + v * (f_hi - f_lo) < (-x).exp() {
            return tail_offset + x;
        }
    }
}

/// Fill `out` with independent standard normal $\mathcal{N}(0, 1)$ draws.
#[inline]
pub fn fill_normal_f64<R: RngCore + ?Sized>(rng: &mut R, out: &mut [f64]) {
    for slot in out.iter_mut() {
        *slot = sample_normal(rng);
    }
}

/// Fill `out` with independent standard exponential $\operatorname{Exp}(1)$ draws.
#[inline]
pub fn fill_exponential_f64<R: RngCore + ?Sized>(rng: &mut R, out: &mut [f64]) {
    for slot in out.iter_mut() {
        *slot = sample_exponential(rng);
    }
}

#[cfg(test)]
mod tests {
    use super::super::ziggurat_tables::{EXP_V, NORM_V};
    use super::*;

    #[test]
    fn ziggurat_tables_satisfy_exact_layer_area_closure() {
        let mut max_norm_err = 0.0_f64;

        for i in 1..256 {
            let area = NORM_X[i] * (NORM_F[i + 1] - NORM_F[i]);
            max_norm_err = max_norm_err.max((area - NORM_V).abs());
            assert!(NORM_X[i] > NORM_X[i + 1]);
            assert!(NORM_F[i] < NORM_F[i + 1]);
        }

        assert!(max_norm_err < 1e-15, "max_norm_err = {max_norm_err}");
        assert!((NORM_X[0] * NORM_F[1] - NORM_V).abs() < 1e-15);

        let mut max_exp_err = 0.0_f64;

        for i in 1..256 {
            let area = EXP_X[i] * (EXP_F[i + 1] - EXP_F[i]);
            max_exp_err = max_exp_err.max((area - EXP_V).abs());
            assert!(EXP_X[i] > EXP_X[i + 1]);
            assert!(EXP_F[i] < EXP_F[i + 1]);
        }

        assert!(max_exp_err < 1e-15, "max_exp_err = {max_exp_err}");
        assert!((EXP_X[0] * EXP_F[1] - EXP_V).abs() < 1e-15);
    }
}
