//! Fast `#![no_std]`, zero-allocation stateful PRNGs: [`Sfc64`] (Chris
//! Doty-Humphrey's 256-bit Small Fast Counting generator) and [`SplitMix64`]
//! (Sebastiano Vigna's golden-ratio 64-bit seeder and mixer).

use super::RngCore;

/// Sebastiano Vigna's `SplitMix64` golden-ratio 64-bit PRNG and seeder.
///
/// Advances an internal 64-bit Weyl sequence by `0x9E37_79B9_7F4A_7C15` and
/// applies Stafford's Mix13 bijective finalizer. Ideal for seeding wider-state
/// generators such as [`Sfc64`] or fast counter mixing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Construct a `SplitMix64` generator initialized to `seed`.
    #[inline]
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Return the current internal 64-bit counter state.
    #[inline]
    #[must_use]
    pub const fn state(&self) -> u64 {
        self.state
    }

    /// Advance `state` by one golden-ratio Weyl increment and return the mixed output.
    #[inline]
    pub const fn step(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);

        Self::mix(*state)
    }

    /// Stateless Stafford Mix13 64-bit bijection.
    #[inline]
    #[must_use]
    pub const fn mix(mut z: u64) -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);

        z ^ (z >> 31)
    }

    /// Generate the next 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        Self::step(&mut self.state)
    }

    /// Generate the next 32-bit unsigned integer.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        RngCore::next_u32(self)
    }

    /// Generate a uniform `f64` in `[0, 1)` with 53-bit precision.
    #[inline]
    pub fn next_f64_unit(&mut self) -> f64 {
        RngCore::next_f64_unit(self)
    }

    /// Generate a uniform `f64` strictly inside `(0, 1)`.
    #[inline]
    pub fn next_f64_open(&mut self) -> f64 {
        RngCore::next_f64_open(self)
    }

    /// Generate a uniform `f32` in `[0, 1)` with 24-bit precision.
    #[inline]
    pub fn next_f32_unit(&mut self) -> f32 {
        RngCore::next_f32_unit(self)
    }

    /// Fill `out` with uniform `f64` draws in `[0, 1)`.
    #[inline]
    pub fn fill_uniform_f64(&mut self, out: &mut [f64]) {
        RngCore::fill_uniform_f64(self, out);
    }

    /// Generate a uniform `f64` in `[low, high)`.
    #[inline]
    pub fn next_f64_range(&mut self, low: f64, high: f64) -> f64 {
        RngCore::next_f64_range(self, low, high)
    }

    /// Generate an unbiased uniform index in `0..bound` (returns `0` when `bound <= 1`).
    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        RngCore::next_usize(self, bound)
    }

    /// Perform an unbiased in-place Fisher–Yates shuffle using this generator.
    #[inline]
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        RngCore::shuffle(self, slice);
    }

    /// Draw a standard normal $\mathcal{N}(0, 1)$ variate via the exact 256-layer Ziggurat sampler.
    #[inline]
    pub fn next_normal(&mut self) -> f64 {
        RngCore::next_normal(self)
    }

    /// Draw a standard exponential $\operatorname{Exp}(1)$ variate via the exact 256-layer Ziggurat sampler.
    #[inline]
    pub fn next_exponential(&mut self) -> f64 {
        RngCore::next_exponential(self)
    }

    /// Fill `out` with independent standard normal $\mathcal{N}(0, 1)$ draws.
    #[inline]
    pub fn fill_normal_f64(&mut self, out: &mut [f64]) {
        RngCore::fill_normal_f64(self, out);
    }

    /// Fill `out` with independent standard exponential $\operatorname{Exp}(1)$ draws.
    #[inline]
    pub fn fill_exponential_f64(&mut self, out: &mut [f64]) {
        RngCore::fill_exponential_f64(self, out);
    }
}

impl RngCore for SplitMix64 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        SplitMix64::next_u64(self)
    }
}

/// Chris Doty-Humphrey's Small Fast Counting 64-bit PRNG (`SFC64`, 256-bit state).
///
/// Combines a 192-bit chaotic mixing state `(a, b, c)` with a 64-bit monotonic
/// Weyl counter (`counter`) guaranteeing a minimum period of at least $2^{64}$
/// and an expected period of $\approx 2^{255}$ while passing PractRand and
/// BigCrush with zero heap allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Sfc64 {
    a: u64,
    b: u64,
    c: u64,
    counter: u64,
}

impl Sfc64 {
    /// Construct an `Sfc64` generator seeded deterministically from a 64-bit `seed`.
    ///
    /// Expands `seed` via [`SplitMix64`] into the 192-bit state `(a, b, c)` with
    /// `counter = 1` and executes 12 warm-up rounds to guarantee full diffusion.
    #[inline]
    #[must_use]
    pub fn new(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let a = sm.next_u64();
        let b = sm.next_u64();
        let c = sm.next_u64();

        Self::from_state_warmup(a, b, c, 1)
    }

    /// Construct an `Sfc64` generator from a `(seed, stream_id)` pair.
    #[inline]
    #[must_use]
    pub fn from_seed_and_stream(seed: u64, stream_id: u64) -> Self {
        let mixed_seed = SplitMix64::mix(seed ^ stream_id.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut sm = SplitMix64::new(mixed_seed);
        let a = sm.next_u64();
        let b = sm.next_u64() ^ stream_id;
        let c = sm.next_u64();

        Self::from_state_warmup(a, b, c, 1)
    }

    /// Construct an `Sfc64` generator directly from explicit raw state words
    /// `(a, b, c, counter)` without warm-up rounds.
    #[inline]
    #[must_use]
    pub const fn from_raw_state(a: u64, b: u64, c: u64, counter: u64) -> Self {
        Self { a, b, c, counter }
    }

    #[inline]
    fn from_state_warmup(a: u64, b: u64, c: u64, counter: u64) -> Self {
        let mut rng = Self { a, b, c, counter };

        for _ in 0..12 {
            let _ = rng.next_u64();
        }

        rng
    }

    /// Inspect the internal 256-bit state `(a, b, c, counter)`.
    #[inline]
    #[must_use]
    pub const fn raw_state(&self) -> (u64, u64, u64, u64) {
        (self.a, self.b, self.c, self.counter)
    }

    /// Generate the next 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let tmp = self.a.wrapping_add(self.b).wrapping_add(self.counter);
        self.counter = self.counter.wrapping_add(1);
        self.a = self.b ^ (self.b >> 11);
        self.b = self.c.wrapping_add(self.c << 3);
        self.c = self.c.rotate_left(24).wrapping_add(tmp);

        tmp
    }

    /// Generate the next 32-bit unsigned integer.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        RngCore::next_u32(self)
    }

    /// Generate a uniform `f64` in `[0, 1)` with 53-bit precision.
    #[inline]
    pub fn next_f64_unit(&mut self) -> f64 {
        RngCore::next_f64_unit(self)
    }

    /// Generate a uniform `f64` strictly inside `(0, 1)`.
    #[inline]
    pub fn next_f64_open(&mut self) -> f64 {
        RngCore::next_f64_open(self)
    }

    /// Generate a uniform `f32` in `[0, 1)` with 24-bit precision.
    #[inline]
    pub fn next_f32_unit(&mut self) -> f32 {
        RngCore::next_f32_unit(self)
    }

    /// Fill `out` with uniform `f64` draws in `[0, 1)`.
    #[inline]
    pub fn fill_uniform_f64(&mut self, out: &mut [f64]) {
        RngCore::fill_uniform_f64(self, out);
    }

    /// Generate a uniform `f64` in `[low, high)`.
    #[inline]
    pub fn next_f64_range(&mut self, low: f64, high: f64) -> f64 {
        RngCore::next_f64_range(self, low, high)
    }

    /// Generate an unbiased uniform index in `0..bound` (returns `0` when `bound <= 1`).
    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        RngCore::next_usize(self, bound)
    }

    /// Perform an unbiased in-place Fisher–Yates shuffle using this generator.
    #[inline]
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        RngCore::shuffle(self, slice);
    }

    /// Draw a standard normal $\mathcal{N}(0, 1)$ variate via the exact 256-layer Ziggurat sampler.
    #[inline]
    pub fn next_normal(&mut self) -> f64 {
        RngCore::next_normal(self)
    }

    /// Draw a standard exponential $\operatorname{Exp}(1)$ variate via the exact 256-layer Ziggurat sampler.
    #[inline]
    pub fn next_exponential(&mut self) -> f64 {
        RngCore::next_exponential(self)
    }

    /// Fill `out` with independent standard normal $\mathcal{N}(0, 1)$ draws.
    #[inline]
    pub fn fill_normal_f64(&mut self, out: &mut [f64]) {
        RngCore::fill_normal_f64(self, out);
    }

    /// Fill `out` with independent standard exponential $\operatorname{Exp}(1)$ draws.
    #[inline]
    pub fn fill_exponential_f64(&mut self, out: &mut [f64]) {
        RngCore::fill_exponential_f64(self, out);
    }
}

impl RngCore for Sfc64 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        Sfc64::next_u64(self)
    }
}
