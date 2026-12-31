//! Salmon et al. (SC11, Random123) 10-round counter-based PRNGs:
//! [`Philox4x32`] and [`Philox4x64`].
//!
//! Matches the official Random123 `philox.h` specification and known-answer
//! test (KAT) vectors bit-for-bit, guaranteeing exact cross-architecture and
//! CPU/GPU (Metal/HIP/CUDA) parity. Pure `#![no_std]`, zero-alloc,
//! `#![forbid(unsafe_code)]`.

use super::RngCore;

const PHILOX_M4X32_0: u32 = 0xD251_1F53;
const PHILOX_M4X32_1: u32 = 0xCD9E_8D57;
const PHILOX_W32_0: u32 = 0x9E37_79B9;
const PHILOX_W32_1: u32 = 0xBB67_AE85;

const PHILOX_M4X64_0: u64 = 0xD2E7_470E_E14C_6C93;
const PHILOX_M4X64_1: u64 = 0xCA5A_8263_9512_1157;
const PHILOX_W64_0: u64 = 0x9E37_79B9_7F4A_7C15;
const PHILOX_W64_1: u64 = 0xBB67_AE85_84CA_A73B;

#[inline(always)]
const fn mulhilo32(a: u32, b: u32) -> (u32, u32) {
    let prod = (a as u64) * (b as u64);

    ((prod >> 32) as u32, prod as u32)
}

#[inline(always)]
const fn mulhilo64(a: u64, b: u64) -> (u64, u64) {
    let prod = (a as u128) * (b as u128);

    ((prod >> 64) as u64, prod as u64)
}

#[inline(always)]
const fn philox4x32_round(ctr: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let (hi0, lo0) = mulhilo32(PHILOX_M4X32_0, ctr[0]);
    let (hi1, lo1) = mulhilo32(PHILOX_M4X32_1, ctr[2]);

    [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0]
}

#[inline(always)]
const fn philox4x32_bump_key(key: [u32; 2]) -> [u32; 2] {
    [
        key[0].wrapping_add(PHILOX_W32_0),
        key[1].wrapping_add(PHILOX_W32_1),
    ]
}

#[inline(always)]
const fn philox4x64_round(ctr: [u64; 4], key: [u64; 2]) -> [u64; 4] {
    let (hi0, lo0) = mulhilo64(PHILOX_M4X64_0, ctr[0]);
    let (hi1, lo1) = mulhilo64(PHILOX_M4X64_1, ctr[2]);

    [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0]
}

#[inline(always)]
const fn philox4x64_bump_key(key: [u64; 2]) -> [u64; 2] {
    [
        key[0].wrapping_add(PHILOX_W64_0),
        key[1].wrapping_add(PHILOX_W64_1),
    ]
}

/// Evaluate one stateless 10-round Random123 `Philox4x32-10` block in $O(1)$.
///
/// Maps a 128-bit counter `[u32; 4]` and 64-bit key `[u32; 2]` to four
/// pseudorandom `u32` words matching Random123 `philox4x32_R(10, ctr, key)`.
#[inline]
#[must_use]
pub const fn philox4x32_10(mut counter: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    counter = philox4x32_round(counter, key);
    key = philox4x32_bump_key(key);
    counter = philox4x32_round(counter, key);
    key = philox4x32_bump_key(key);
    counter = philox4x32_round(counter, key);
    key = philox4x32_bump_key(key);
    counter = philox4x32_round(counter, key);
    key = philox4x32_bump_key(key);
    counter = philox4x32_round(counter, key);
    key = philox4x32_bump_key(key);
    counter = philox4x32_round(counter, key);
    key = philox4x32_bump_key(key);
    counter = philox4x32_round(counter, key);
    key = philox4x32_bump_key(key);
    counter = philox4x32_round(counter, key);
    key = philox4x32_bump_key(key);
    counter = philox4x32_round(counter, key);
    key = philox4x32_bump_key(key);
    philox4x32_round(counter, key)
}

/// Evaluate one stateless 10-round Random123 `Philox4x64-10` block in $O(1)$.
///
/// Maps a 256-bit counter `[u64; 4]` and 128-bit key `[u64; 2]` to four
/// pseudorandom `u64` words matching Random123 `philox4x64_R(10, ctr, key)`.
#[inline]
#[must_use]
pub const fn philox4x64_10(mut counter: [u64; 4], mut key: [u64; 2]) -> [u64; 4] {
    counter = philox4x64_round(counter, key);
    key = philox4x64_bump_key(key);
    counter = philox4x64_round(counter, key);
    key = philox4x64_bump_key(key);
    counter = philox4x64_round(counter, key);
    key = philox4x64_bump_key(key);
    counter = philox4x64_round(counter, key);
    key = philox4x64_bump_key(key);
    counter = philox4x64_round(counter, key);
    key = philox4x64_bump_key(key);
    counter = philox4x64_round(counter, key);
    key = philox4x64_bump_key(key);
    counter = philox4x64_round(counter, key);
    key = philox4x64_bump_key(key);
    counter = philox4x64_round(counter, key);
    key = philox4x64_bump_key(key);
    counter = philox4x64_round(counter, key);
    key = philox4x64_bump_key(key);
    philox4x64_round(counter, key)
}

#[inline]
const fn increment_u32x4(mut ctr: [u32; 4]) -> [u32; 4] {
    let (c0, ov0) = ctr[0].overflowing_add(1);
    ctr[0] = c0;

    if ov0 {
        let (c1, ov1) = ctr[1].overflowing_add(1);
        ctr[1] = c1;

        if ov1 {
            let (c2, ov2) = ctr[2].overflowing_add(1);
            ctr[2] = c2;

            if ov2 {
                ctr[3] = ctr[3].wrapping_add(1);
            }
        }
    }

    ctr
}

#[inline]
const fn add_u64_to_u32x4(mut ctr: [u32; 4], delta: u64) -> [u32; 4] {
    let lo = delta as u32;
    let hi = (delta >> 32) as u32;

    let (c0, ov0) = ctr[0].overflowing_add(lo);
    ctr[0] = c0;

    let (t1, ov1a) = ctr[1].overflowing_add(hi);
    let (c1, ov1b) = t1.overflowing_add(ov0 as u32);
    ctr[1] = c1;

    if ov1a | ov1b {
        let (c2, ov2) = ctr[2].overflowing_add(1);
        ctr[2] = c2;

        if ov2 {
            ctr[3] = ctr[3].wrapping_add(1);
        }
    }

    ctr
}

#[inline]
const fn increment_u64x4(mut ctr: [u64; 4]) -> [u64; 4] {
    let (c0, ov0) = ctr[0].overflowing_add(1);
    ctr[0] = c0;

    if ov0 {
        let (c1, ov1) = ctr[1].overflowing_add(1);
        ctr[1] = c1;

        if ov1 {
            let (c2, ov2) = ctr[2].overflowing_add(1);
            ctr[2] = c2;

            if ov2 {
                ctr[3] = ctr[3].wrapping_add(1);
            }
        }
    }

    ctr
}

#[inline]
const fn add_u64_to_u64x4(mut ctr: [u64; 4], delta: u64) -> [u64; 4] {
    let (c0, ov0) = ctr[0].overflowing_add(delta);
    ctr[0] = c0;

    if ov0 {
        let (c1, ov1) = ctr[1].overflowing_add(1);
        ctr[1] = c1;

        if ov1 {
            let (c2, ov2) = ctr[2].overflowing_add(1);
            ctr[2] = c2;

            if ov2 {
                ctr[3] = ctr[3].wrapping_add(1);
            }
        }
    }

    ctr
}

/// Stateful stream wrapper over 10-round Random123 `Philox4x32-10`.
///
/// Buffers four `u32` words per cipher evaluation, supports $O(1)$ counter
/// jumps via [`Self::jump_to`], and derives statistically independent child
/// streams via [`Self::split`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Philox4x32 {
    key: [u32; 2],
    counter: [u32; 4],
    buffer: [u32; 4],
    index: usize,
}

impl Philox4x32 {
    /// Construct a `Philox4x32` stream with explicit 64-bit `key` and 128-bit `counter`.
    #[inline]
    #[must_use]
    pub const fn new(key: [u32; 2], counter: [u32; 4]) -> Self {
        Self {
            key,
            counter,
            buffer: [0; 4],
            index: 4,
        }
    }

    /// Construct a `Philox4x32` stream from a 64-bit seed and zero initial counter.
    #[inline]
    #[must_use]
    pub const fn from_seed(seed: u64) -> Self {
        Self::new([seed as u32, (seed >> 32) as u32], [0; 4])
    }

    /// Construct a `Philox4x32` stream from a 32-bit `(seed, stream_id)` key pair
    /// and zero initial counter.
    #[inline]
    #[must_use]
    pub const fn from_seed_and_stream(seed: u32, stream_id: u32) -> Self {
        Self::new([seed, stream_id], [0; 4])
    }

    /// Return the stream's 64-bit key.
    #[inline]
    #[must_use]
    pub const fn key(&self) -> [u32; 2] {
        self.key
    }

    /// Return the counter value that will be evaluated for the next block.
    #[inline]
    #[must_use]
    pub const fn counter(&self) -> [u32; 4] {
        self.counter
    }

    /// Return the current word offset (`0..4`) within the 4-word block for the
    /// next [`Self::next_u32`] draw.
    #[inline]
    #[must_use]
    pub const fn word_index(&self) -> usize {
        if self.index >= 4 { 0 } else { self.index }
    }

    /// Seek directly to `counter` in $O(1)$, discarding any buffered words.
    #[inline]
    pub const fn jump_to(&mut self, counter: [u32; 4]) {
        self.counter = counter;
        self.index = 4;
    }

    /// Advance the stream forward by `words` 32-bit output words in $O(1)$,
    /// matching `words` calls to [`Self::next_u32`].
    #[inline]
    pub fn advance_words(&mut self, words: u64) {
        if words == 0 {
            return;
        }

        let rem = (4 - self.index) as u64;

        if words <= rem {
            self.index += words as usize;
            return;
        }

        let after_buf = words - rem;
        let blocks_skip = after_buf / 4;
        let offset = (after_buf % 4) as usize;

        if blocks_skip != 0 {
            self.counter = add_u64_to_u32x4(self.counter, blocks_skip);
        }

        if offset == 0 {
            self.index = 4;
        } else {
            self.buffer = philox4x32_10(self.counter, self.key);
            self.counter = increment_u32x4(self.counter);
            self.index = offset;
        }
    }

    /// Derive a domain-separated independent child stream for `stream_id`.
    ///
    /// Uses a full 10-round Philox block evaluation mixing `stream_id` and the
    /// parent's counter under the parent's key to produce a fresh child key
    /// starting at counter `[0; 4]`.
    #[inline]
    #[must_use]
    pub const fn split(&self, stream_id: u64) -> Self {
        let lo = stream_id as u32;
        let hi = (stream_id >> 32) as u32;
        let domain = [
            lo ^ self.counter[0],
            hi ^ self.counter[1],
            self.counter[2] ^ 0xA5A5_5A5A,
            self.counter[3] ^ 0x5A5A_A5A5,
        ];
        let mixed = philox4x32_10(domain, self.key);

        Self::new([mixed[0] ^ mixed[2], mixed[1] ^ mixed[3]], [0; 4])
    }

    /// Evaluate the next `[u32; 4]` block directly and advance the 128-bit counter.
    #[inline]
    pub fn next_block(&mut self) -> [u32; 4] {
        let block = philox4x32_10(self.counter, self.key);
        self.counter = increment_u32x4(self.counter);
        self.index = 4;

        block
    }

    /// Generate the next 32-bit unsigned integer.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.index >= 4 {
            self.buffer = philox4x32_10(self.counter, self.key);
            self.counter = increment_u32x4(self.counter);
            self.index = 0;
        }

        let word = self.buffer[self.index];
        self.index += 1;

        word
    }

    /// Generate the next 64-bit unsigned integer from two consecutive 32-bit words.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let lo = u64::from(self.next_u32());
        let hi = u64::from(self.next_u32());

        lo | (hi << 32)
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

impl RngCore for Philox4x32 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        Philox4x32::next_u64(self)
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        Philox4x32::next_u32(self)
    }
}

/// Stateful stream wrapper over 10-round Random123 `Philox4x64-10`.
///
/// Buffers four `u64` words per cipher evaluation, supports $O(1)$ counter
/// jumps via [`Self::jump_to`], and derives statistically independent child
/// streams via [`Self::split`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Philox4x64 {
    key: [u64; 2],
    counter: [u64; 4],
    buffer: [u64; 4],
    index: usize,
}

impl Philox4x64 {
    /// Construct a `Philox4x64` stream with explicit 128-bit `key` and 256-bit `counter`.
    #[inline]
    #[must_use]
    pub const fn new(key: [u64; 2], counter: [u64; 4]) -> Self {
        Self {
            key,
            counter,
            buffer: [0; 4],
            index: 4,
        }
    }

    /// Construct a `Philox4x64` stream from a 64-bit seed and zero initial counter.
    #[inline]
    #[must_use]
    pub const fn from_seed(seed: u64) -> Self {
        Self::new([seed, 0], [0; 4])
    }

    /// Construct a `Philox4x64` stream from a 64-bit `(seed, stream_id)` key pair
    /// and zero initial counter.
    #[inline]
    #[must_use]
    pub const fn from_seed_and_stream(seed: u64, stream_id: u64) -> Self {
        Self::new([seed, stream_id], [0; 4])
    }

    /// Return the stream's 128-bit key.
    #[inline]
    #[must_use]
    pub const fn key(&self) -> [u64; 2] {
        self.key
    }

    /// Return the counter value that will be evaluated for the next block.
    #[inline]
    #[must_use]
    pub const fn counter(&self) -> [u64; 4] {
        self.counter
    }

    /// Return the current word offset (`0..4`) within the 4-word block for the
    /// next [`Self::next_u64`] draw.
    #[inline]
    #[must_use]
    pub const fn word_index(&self) -> usize {
        if self.index >= 4 { 0 } else { self.index }
    }

    /// Seek directly to `counter` in $O(1)$, discarding any buffered words.
    #[inline]
    pub const fn jump_to(&mut self, counter: [u64; 4]) {
        self.counter = counter;
        self.index = 4;
    }

    /// Advance the stream forward by `words` 64-bit output words in $O(1)$,
    /// matching `words` calls to [`Self::next_u64`].
    #[inline]
    pub fn advance_words(&mut self, words: u64) {
        if words == 0 {
            return;
        }

        let rem = (4 - self.index) as u64;

        if words <= rem {
            self.index += words as usize;
            return;
        }

        let after_buf = words - rem;
        let blocks_skip = after_buf / 4;
        let offset = (after_buf % 4) as usize;

        if blocks_skip != 0 {
            self.counter = add_u64_to_u64x4(self.counter, blocks_skip);
        }

        if offset == 0 {
            self.index = 4;
        } else {
            self.buffer = philox4x64_10(self.counter, self.key);
            self.counter = increment_u64x4(self.counter);
            self.index = offset;
        }
    }

    /// Derive a domain-separated independent child stream for `stream_id`.
    ///
    /// Uses a full 10-round Philox4x64 block evaluation mixing `stream_id` and
    /// the parent's counter under the parent's key to produce a fresh 128-bit
    /// child key starting at counter `[0; 4]`.
    #[inline]
    #[must_use]
    pub const fn split(&self, stream_id: u64) -> Self {
        let domain = [
            stream_id ^ self.counter[0],
            self.counter[1] ^ 0xA5A5_5A5A_A5A5_5A5A,
            self.counter[2] ^ 0x5A5A_A5A5_5A5A_A5A5,
            self.counter[3] ^ 0x3C3C_C3C3_3C3C_C3C3,
        ];
        let mixed = philox4x64_10(domain, self.key);

        Self::new([mixed[0] ^ mixed[2], mixed[1] ^ mixed[3]], [0; 4])
    }

    /// Evaluate the next `[u64; 4]` block directly and advance the 256-bit counter.
    #[inline]
    pub fn next_block(&mut self) -> [u64; 4] {
        let block = philox4x64_10(self.counter, self.key);
        self.counter = increment_u64x4(self.counter);
        self.index = 4;

        block
    }

    /// Generate the next 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        if self.index >= 4 {
            self.buffer = philox4x64_10(self.counter, self.key);
            self.counter = increment_u64x4(self.counter);
            self.index = 0;
        }

        let word = self.buffer[self.index];
        self.index += 1;

        word
    }

    /// Generate the next 32-bit unsigned integer from the upper half of [`Self::next_u64`].
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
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

impl RngCore for Philox4x64 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        Philox4x64::next_u64(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn philox4x32_matches_random123_kat_vectors() {
        assert_eq!(
            philox4x32_10([0, 0, 0, 0], [0, 0]),
            [0x6627_E8D5, 0xE169_C58D, 0xBC57_AC4C, 0x9B00_DBD8]
        );

        assert_eq!(
            philox4x32_10([u32::MAX; 4], [u32::MAX; 2]),
            [0x408F_276D, 0x41C8_3B0E, 0xA20B_C7C6, 0x6D54_51FD]
        );

        assert_eq!(
            philox4x32_10(
                [0x243F_6A88, 0x85A3_08D3, 0x1319_8A2E, 0x0370_7344],
                [0xA409_3822, 0x299F_31D0],
            ),
            [0xD16C_FE09, 0x94FD_CCEB, 0x5001_E420, 0x2412_6EA1]
        );
    }

    #[test]
    fn philox4x64_matches_random123_kat_vectors() {
        assert_eq!(
            philox4x64_10([0, 0, 0, 0], [0, 0]),
            [
                0x1655_4D9E_CA36_314C,
                0xDB20_FE9D_672D_0FDC,
                0xD7E7_72CE_E186_176B,
                0x7E68_B68A_EC7B_A23B,
            ]
        );

        assert_eq!(
            philox4x64_10([u64::MAX; 4], [u64::MAX; 2]),
            [
                0x87B0_92C3_013F_E90B,
                0x438C_3C67_BE8D_0224,
                0x9CC7_D7C6_9CD7_77B6,
                0xA09C_AEBF_594F_0BA0,
            ]
        );

        assert_eq!(
            philox4x64_10(
                [
                    0x243F_6A88_85A3_08D3,
                    0x1319_8A2E_0370_7344,
                    0xA409_3822_299F_31D0,
                    0x082E_FA98_EC4E_6C89,
                ],
                [0x4528_21E6_38D0_1377, 0xBE54_66CF_34E9_0C6C],
            ),
            [
                0xA528_F454_03E6_1D95,
                0x38C7_2DBD_566E_9788,
                0xA5A1_610E_72FD_18B5,
                0x57BD_43B5_E52B_7FE6,
            ]
        );
    }
}
