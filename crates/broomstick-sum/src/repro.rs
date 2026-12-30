//! ReproBLAS-style fixed-exponent binned superaccumulator (`AccSum`) for
//! bit-reproducible, order-independent, correctly rounded summation across
//! arbitrary permutations and parallel thread partitions.
//!
//! Uses a stack-allocated 35-limb radix-$2^{64}$ signed fixed-point bin array
//! covering the entire IEEE-754 `f64` exponent span `[-1074, +1023]` with zero
//! heap allocations (`#![no_std]`, `#![forbid(unsafe_code)]`).

use broomstick_core::compensated::two_prod;

use crate::LengthMismatch;

/// Number of radix-$2^{64}$ signed bins covering bit positions `-1074..=1165`.
const NUM_BINS: usize = 35;

/// Bit offset mapping the smallest `f64` subnormal (`2^-1074`) to bit position `0`.
const EXP_BIAS_OFFSET: i32 = 1074;

/// Bit position of the smallest `f32` subnormal (`2^-149`) relative to `2^-1074`.
const F32_SUB_LSB: i32 = EXP_BIAS_OFFSET - 149;

/// Fixed-exponent binned superaccumulator guaranteeing bit-identical results
/// regardless of summation order, vector length, chunking, or thread merge tree.
///
/// Every finite `f64` or `f32` value is accumulated exactly at its fixed binary
/// exponent position, then rounded once with IEEE-754 round-to-nearest-even on
/// [`Self::finish`] or [`Self::finish_f32`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BinnedAccumulator {
    bins: [i128; NUM_BINS],
    has_nan: bool,
    has_pos_inf: bool,
    has_neg_inf: bool,
    non_empty: bool,
    all_neg_zero: bool,
}

impl Default for BinnedAccumulator {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl BinnedAccumulator {
    /// Create an empty binned accumulator initialized to zero.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bins: [0; NUM_BINS],
            has_nan: false,
            has_pos_inf: false,
            has_neg_inf: false,
            non_empty: false,
            all_neg_zero: true,
        }
    }

    /// Reset the accumulator to zero for zero-allocation reuse.
    #[inline]
    pub fn reset(&mut self) {
        self.bins = [0; NUM_BINS];
        self.has_nan = false;
        self.has_pos_inf = false;
        self.has_neg_inf = false;
        self.non_empty = false;
        self.all_neg_zero = true;
    }

    /// Add one `f64` value into its fixed-exponent bins.
    #[inline]
    pub fn add(&mut self, value: f64) {
        self.non_empty = true;
        let bits = value.to_bits();
        let neg = (bits >> 63) != 0;
        let exp_raw = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & 0x000f_ffff_ffff_ffff;

        if exp_raw == 0x7ff {
            self.all_neg_zero = false;

            if frac != 0 {
                self.has_nan = true;
            } else if neg {
                self.has_neg_inf = true;
            } else {
                self.has_pos_inf = true;
            }

            return;
        }

        if exp_raw == 0 && frac == 0 {
            if !neg {
                self.all_neg_zero = false;
            }

            return;
        }

        self.all_neg_zero = false;

        let (mant, exp) = if exp_raw == 0 {
            // Subnormal: value = (-1)^neg * frac * 2^-1074.
            (frac, -1074_i32)
        } else {
            // Normal: value = (-1)^neg * (2^52 + frac) * 2^(exp_raw - 1023 - 52).
            (frac | (1_u64 << 52), exp_raw - 1075)
        };

        let bit_pos = (exp + EXP_BIAS_OFFSET) as usize;
        let limb = bit_pos >> 6;
        let shift = bit_pos & 63;

        // `mant` has at most 53 bits and `shift <= 63`, so `mant << shift` fits in 116 <= 128 bits.
        let wide = u128::from(mant) << shift;
        let lo = (wide as u64) as i128;
        let hi = (wide >> 64) as i128;

        if neg {
            self.bins[limb] -= lo;
            self.bins[limb + 1] -= hi;
        } else {
            self.bins[limb] += lo;
            self.bins[limb + 1] += hi;
        }
    }

    /// Add one `f32` value exactly (widened losslessly to `f64`).
    #[inline]
    pub fn add_f32(&mut self, value: f32) {
        self.add(f64::from(value));
    }

    /// Add an exact product `a * b` using error-free [`two_prod`].
    #[inline]
    pub fn add_product(&mut self, a: f64, b: f64) {
        let (hi, lo) = two_prod(a, b);
        self.add(hi);

        if hi.is_finite() && lo != 0.0 {
            self.add(lo);
        }
    }

    /// Accumulate all elements of an `f64` slice.
    #[inline]
    pub fn add_slice(&mut self, values: &[f64]) {
        for &v in values {
            self.add(v);
        }
    }

    /// Accumulate all elements of an `f32` slice.
    #[inline]
    pub fn add_slice_f32(&mut self, values: &[f32]) {
        for &v in values {
            self.add_f32(v);
        }
    }

    /// Merge another thread/partition's accumulator into `self`.
    ///
    /// Strictly associative and commutative: any binary merge tree over any
    /// partition of inputs produces bit-identical [`Self::finish`] output.
    #[inline]
    pub fn merge(&mut self, other: &Self) {
        for (dst, &src) in self.bins.iter_mut().zip(&other.bins) {
            *dst += src;
        }

        self.has_nan |= other.has_nan;
        self.has_pos_inf |= other.has_pos_inf;
        self.has_neg_inf |= other.has_neg_inf;
        self.non_empty |= other.non_empty;
        self.all_neg_zero &= other.all_neg_zero;
    }

    /// Combine two accumulators into a new accumulator without modifying either.
    #[inline]
    #[must_use]
    pub fn combined(mut self, other: &Self) -> Self {
        self.merge(other);
        self
    }

    /// Canonicalize signed radix-$2^{64}$ bins into `(neg, magnitude_limbs)`.
    fn canonical_magnitude(&self) -> (bool, [u64; NUM_BINS + 1]) {
        let mut limbs = [0u64; NUM_BINS];
        let mut carry: i128 = 0;
        let radix: i128 = 1_i128 << 64;

        for (slot, &bin) in limbs.iter_mut().zip(&self.bins) {
            let total = bin + carry;
            let rem = total.rem_euclid(radix);
            *slot = rem as u64;
            carry = (total - rem) >> 64;
        }

        let neg = carry < 0;
        let mut mag = [0u64; NUM_BINS + 1];

        if neg {
            let mut c = 1u128;

            for (m, &l) in mag[..NUM_BINS].iter_mut().zip(&limbs) {
                let v = u128::from(!l) + c;
                *m = v as u64;
                c = v >> 64;
            }

            let top = u128::from(!((carry as i64) as u64)) + c;
            mag[NUM_BINS] = top as u64;
        } else {
            mag[..NUM_BINS].copy_from_slice(&limbs);
            mag[NUM_BINS] = carry as u64;
        }

        (neg, mag)
    }

    /// Finalize the exact accumulated sum into a correctly rounded `f64`
    /// (IEEE-754 round-to-nearest-even, `<= 0.5 ULP`, order-independent).
    #[must_use]
    pub fn finish(&self) -> f64 {
        if self.has_nan || (self.has_pos_inf && self.has_neg_inf) {
            return f64::NAN;
        }

        if self.has_pos_inf {
            return f64::INFINITY;
        }

        if self.has_neg_inf {
            return f64::NEG_INFINITY;
        }

        let (neg, mag) = self.canonical_magnitude();
        let sign_bit = if neg { 1_u64 << 63 } else { 0 };

        let Some(top_idx) = (0..mag.len()).rev().find(|&i| mag[i] != 0) else {
            return if self.non_empty && self.all_neg_zero {
                -0.0
            } else {
                0.0
            };
        };

        let bit_in_limb = 63 - mag[top_idx].leading_zeros() as usize;
        let msb_pos = top_idx * 64 + bit_in_limb;
        let mut exp = (msb_pos as i32) - EXP_BIAS_OFFSET;

        if exp > 1023 {
            return if neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }

        // Subnormal range: bit 0 is exact 2^-1074, so `mag[0]` is already exact.
        if msb_pos < 52 {
            return f64::from_bits(sign_bit | mag[0]);
        }

        let shift_lo = msb_pos - 52;
        let mut sig53 = extract_bits_53(&mag, shift_lo);

        if shift_lo > 0 {
            let round_pos = shift_lo - 1;
            let round_bit = bit_at(&mag, round_pos);
            let sticky = any_bit_below(&mag, round_pos);

            if round_bit && (sticky || (sig53 & 1) != 0) {
                sig53 += 1;

                if sig53 == (1_u64 << 53) {
                    sig53 >>= 1;
                    exp += 1;

                    if exp > 1023 {
                        return if neg {
                            f64::NEG_INFINITY
                        } else {
                            f64::INFINITY
                        };
                    }
                }
            }
        }

        let biased_exp = (exp + 1023) as u64;

        f64::from_bits(sign_bit | (biased_exp << 52) | (sig53 & 0x000f_ffff_ffff_ffff))
    }

    /// Finalize the exact accumulated sum directly into a correctly rounded `f32`
    /// without double rounding through `f64`.
    #[must_use]
    pub fn finish_f32(&self) -> f32 {
        if self.has_nan || (self.has_pos_inf && self.has_neg_inf) {
            return f32::NAN;
        }

        if self.has_pos_inf {
            return f32::INFINITY;
        }

        if self.has_neg_inf {
            return f32::NEG_INFINITY;
        }

        let (neg, mag) = self.canonical_magnitude();
        let sign_bit = if neg { 1_u32 << 31 } else { 0 };

        let Some(top_idx) = (0..mag.len()).rev().find(|&i| mag[i] != 0) else {
            return if self.non_empty && self.all_neg_zero {
                -0.0
            } else {
                0.0
            };
        };

        let bit_in_limb = 63 - mag[top_idx].leading_zeros() as usize;
        let msb_pos = top_idx * 64 + bit_in_limb;
        let mut exp = (msb_pos as i32) - EXP_BIAS_OFFSET;

        if exp > 127 {
            return if neg {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            };
        }

        if exp < -150 {
            return f32::from_bits(sign_bit);
        }

        if exp < -126 {
            // Subnormal f32: LSB sits at bit position `F32_SUB_LSB = 925`.
            let shift_lo = F32_SUB_LSB as usize;
            let mut sig = extract_bits_24(&mag, shift_lo);
            let round_bit = bit_at(&mag, shift_lo - 1);
            let sticky = any_bit_below(&mag, shift_lo - 1);

            if round_bit && (sticky || (sig & 1) != 0) {
                sig += 1;

                if sig == (1_u32 << 23) {
                    return f32::from_bits(sign_bit | (1_u32 << 23));
                }
            }

            return f32::from_bits(sign_bit | sig);
        }

        let shift_lo = msb_pos - 23;
        let mut sig24 = extract_bits_24(&mag, shift_lo);
        let round_bit = bit_at(&mag, shift_lo - 1);
        let sticky = any_bit_below(&mag, shift_lo - 1);

        if round_bit && (sticky || (sig24 & 1) != 0) {
            sig24 += 1;

            if sig24 == (1_u32 << 24) {
                sig24 >>= 1;
                exp += 1;

                if exp > 127 {
                    return if neg {
                        f32::NEG_INFINITY
                    } else {
                        f32::INFINITY
                    };
                }
            }
        }

        let biased_exp = (exp + 127) as u32;

        f32::from_bits(sign_bit | (biased_exp << 23) | (sig24 & 0x007f_ffff))
    }
}

#[inline]
fn extract_bits_53(mag: &[u64; NUM_BINS + 1], lo_bit: usize) -> u64 {
    let limb = lo_bit >> 6;
    let shift = lo_bit & 63;

    let low = mag[limb] >> shift;
    let high = if shift == 0 || limb + 1 >= mag.len() {
        0
    } else {
        mag[limb + 1] << (64 - shift)
    };

    (low | high) & ((1_u64 << 53) - 1)
}

#[inline]
fn extract_bits_24(mag: &[u64; NUM_BINS + 1], lo_bit: usize) -> u32 {
    let limb = lo_bit >> 6;
    let shift = lo_bit & 63;

    let low = mag[limb] >> shift;
    let high = if shift == 0 || limb + 1 >= mag.len() {
        0
    } else {
        mag[limb + 1] << (64 - shift)
    };

    ((low | high) as u32) & ((1_u32 << 24) - 1)
}

#[inline]
fn bit_at(mag: &[u64; NUM_BINS + 1], bit_pos: usize) -> bool {
    let limb = bit_pos >> 6;
    let shift = bit_pos & 63;

    ((mag[limb] >> shift) & 1) != 0
}

#[inline]
fn any_bit_below(mag: &[u64; NUM_BINS + 1], bit_pos: usize) -> bool {
    let limb = bit_pos >> 6;
    let shift = bit_pos & 63;

    if shift > 0 && (mag[limb] & ((1_u64 << shift) - 1)) != 0 {
        return true;
    }

    for &word in &mag[..limb] {
        if word != 0 {
            return true;
        }
    }

    false
}

/// Bit-reproducible, order-independent, correctly rounded ReproBLAS `AccSum` for `f64`.
#[inline]
#[must_use]
pub fn acc_sum(values: &[f64]) -> f64 {
    let mut acc = BinnedAccumulator::new();
    acc.add_slice(values);
    acc.finish()
}

/// Bit-reproducible, order-independent, correctly rounded ReproBLAS `AccSum` for `f32`.
#[inline]
#[must_use]
pub fn acc_sum_f32(values: &[f32]) -> f32 {
    let mut acc = BinnedAccumulator::new();
    acc.add_slice_f32(values);
    acc.finish_f32()
}

/// Bit-reproducible, order-independent exact dot product via [`BinnedAccumulator`] + [`two_prod`].
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `a` and `b` have different lengths.
#[inline]
pub fn acc_dot(a: &[f64], b: &[f64]) -> Result<f64, LengthMismatch> {
    LengthMismatch::check(a.len(), b.len())?;

    let mut acc = BinnedAccumulator::new();

    for (&x, &y) in a.iter().zip(b) {
        acc.add_product(x, y);
    }

    Ok(acc.finish())
}
