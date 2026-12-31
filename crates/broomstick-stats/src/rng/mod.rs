//! Pure `#![no_std]`, zero-allocation pseudorandom number generators and exact
//! 256-layer Marsaglia–Tsang / Doornik Ziggurat samplers.
//!
//! - [`Philox4x32`] and [`Philox4x64`]: Salmon et al. (Random123) 10-round
//!   counter-based PRNGs with $O(1)$ stateless block evaluation, stream
//!   splitting, counter seeking, and bit-for-bit Random123 KAT parity.
//! - [`Sfc64`] and [`SplitMix64`]: Chris Doty-Humphrey's 256-bit Small Fast
//!   Counting PRNG and Vigna's golden-ratio 64-bit mixer/seeder.
//! - [`Ziggurat`]: Exact 256-layer standard normal $\mathcal{N}(0, 1)$ and
//!   standard exponential $\operatorname{Exp}(1)$ samplers with `const` tables
//!   and exact Marsaglia tail fallbacks.

mod philox;
mod sfc;
mod ziggurat;
mod ziggurat_tables;

pub use philox::{Philox4x32, Philox4x64, philox4x32_10, philox4x64_10};
pub use sfc::{Sfc64, SplitMix64};
pub use ziggurat::{
    Ziggurat, fill_exponential_f64, fill_normal_f64, sample_exponential, sample_normal,
};

const INV_2_POW_53: f64 = 1.0 / ((1_u64 << 53) as f64);
const INV_2_POW_24: f32 = 1.0 / ((1_u32 << 24) as f32);

/// Minimal `#![no_std]` pseudorandom number generator core trait.
///
/// Implemented for [`Philox4x32`], [`Philox4x64`], [`Sfc64`], and [`SplitMix64`].
pub trait RngCore {
    /// Generate the next 64-bit unsigned pseudorandom integer.
    fn next_u64(&mut self) -> u64;

    /// Generate the next 32-bit unsigned pseudorandom integer.
    #[inline]
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Generate a uniform `f64` in `[0, 1)` using the top 53 bits.
    #[inline]
    fn next_f64_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * INV_2_POW_53
    }

    /// Generate a uniform `f64` strictly inside `(0, 1)` using 53-bit midpoint quantization.
    #[inline]
    fn next_f64_open(&mut self) -> f64 {
        (((self.next_u64() >> 11) as f64) + 0.5) * INV_2_POW_53
    }

    /// Generate a uniform `f32` in `[0, 1)` using the top 24 bits.
    #[inline]
    fn next_f32_unit(&mut self) -> f32 {
        ((self.next_u32() >> 8) as f32) * INV_2_POW_24
    }

    /// Fill `out` with uniform `f64` draws in `[0, 1)`.
    #[inline]
    fn fill_uniform_f64(&mut self, out: &mut [f64]) {
        for slot in out.iter_mut() {
            *slot = self.next_f64_unit();
        }
    }

    /// Generate a uniform `f64` in `[low, high)`.
    #[inline]
    fn next_f64_range(&mut self, low: f64, high: f64) -> f64 {
        low + self.next_f64_unit() * (high - low)
    }

    /// Generate an unbiased uniform index in `0..bound` (returns `0` when `bound <= 1`).
    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }

        let bound_u64 = bound as u64;
        let threshold = bound_u64.wrapping_neg() % bound_u64;

        loop {
            let r = self.next_u64();

            if r >= threshold {
                return (r % bound_u64) as usize;
            }
        }
    }

    /// Perform an unbiased in-place Fisher–Yates shuffle using this generator.
    #[inline]
    fn shuffle<T>(&mut self, slice: &mut [T]) {
        if slice.len() <= 1 {
            return;
        }

        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }

    /// Draw a standard normal $\mathcal{N}(0, 1)$ variate via the exact 256-layer [`Ziggurat`] sampler.
    #[inline]
    fn next_normal(&mut self) -> f64
    where
        Self: Sized,
    {
        sample_normal(self)
    }

    /// Draw a standard exponential $\operatorname{Exp}(1)$ variate via the exact 256-layer [`Ziggurat`] sampler.
    #[inline]
    fn next_exponential(&mut self) -> f64
    where
        Self: Sized,
    {
        sample_exponential(self)
    }

    /// Fill `out` with independent standard normal $\mathcal{N}(0, 1)$ draws
    /// via the exact 256-layer [`Ziggurat`] sampler.
    #[inline]
    fn fill_normal_f64(&mut self, out: &mut [f64]) {
        fill_normal_f64(self, out);
    }

    /// Fill `out` with independent standard exponential $\operatorname{Exp}(1)$ draws
    /// via the exact 256-layer [`Ziggurat`] sampler.
    #[inline]
    fn fill_exponential_f64(&mut self, out: &mut [f64]) {
        fill_exponential_f64(self, out);
    }
}
