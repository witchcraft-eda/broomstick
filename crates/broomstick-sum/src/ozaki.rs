//! Ozaki-I (`f64` -> `i8` / `bf16` / `f16` hierarchical slicing) and Ozaki-II
//! (multi-prime CRT modular `i8` splitting & reconstruction) primitives.
//!
//! Designed for `#![no_std]`, zero-heap-allocation emulation of `f64` GEMM on
//! low-precision integer / half-precision tensor hardware (INT8 SME2/AMX/DP4A,
//! BF16/FP16 matrix units).

use broomstick_core::DoubleDouble;
use broomstick_core::scaled::{decompose, scale_pow2};

/// Maximum number of CRT moduli supported by stack-allocated [`OzakiCrtPlan`].
pub const MAX_CRT_MODULI: usize = 20;

/// Standard Ozaki-II table of 20 pairwise-coprime moduli `<= 256` whose balanced
/// signed residues fit directly in `i8` (`[-128, 127]`).
///
/// - First 8 moduli: product `≈ 1.37 × 10^19 > 2^63`.
/// - First 15 moduli: product `> 2^116` (exact 53×53-bit `f64` products + `K` accumulation).
/// - First 16 moduli: product `> 2^123` (exact `u128`/`i128` CRT path).
/// - All 20 moduli: product `> 2^153` (`DoubleDouble` CRT path).
pub const OZAKI_II_MODULI: [u16; MAX_CRT_MODULI] = [
    256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191, 181, 179, 173,
    167,
];

/// Errors returned by Ozaki slicing and CRT reconstruction helpers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum OzakiError {
    /// A slice length does not match the input length.
    #[error("expected slice length {expected}, got {actual}")]
    LengthMismatch {
        /// Expected slice length.
        expected: usize,
        /// Supplied slice length.
        actual: usize,
    },

    /// Zero slices or more slices than supported were supplied.
    #[error("invalid Ozaki slice count {count} (expected 1..={max})")]
    InvalidSliceCount {
        /// Provided slice count.
        count: usize,
        /// Maximum supported slice count.
        max: usize,
    },

    /// Requested bit budget per slice is outside the representable range.
    #[error("invalid bits per slice {bits} (expected {min}..={max})")]
    InvalidBitBudget {
        /// Requested bit count.
        bits: u32,
        /// Minimum allowed value.
        min: u32,
        /// Maximum allowed value.
        max: u32,
    },

    /// CRT moduli were out of `2..=256` or not pairwise coprime.
    #[error("CRT moduli must be in 2..=256 and pairwise coprime")]
    InvalidModuli,

    /// Input contained a non-finite (`NaN` or `±∞`) element that cannot be quantized.
    #[error("non-finite input cannot be split into finite Ozaki slices")]
    NonFiniteInput,
}

/// Scale metadata produced by [`ozaki_split_i8_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OzakiI8Meta {
    /// Binary exponent of slice `0` (`slice_exp(k) = slice0_exp - k * bits_per_slice`).
    pub slice0_exp: i32,
    /// Number of bits extracted per signed `i8` slice (`1..=7`).
    pub bits_per_slice: u8,
    /// Number of slices written.
    pub num_slices: usize,
    /// Whether the entire input was zero (all slices are zero).
    pub is_zero: bool,
}

impl OzakiI8Meta {
    /// Binary exponent `e_k` such that slice `k` contributes `slices[k][i] * 2^(e_k)`.
    #[inline]
    #[must_use]
    pub const fn slice_exp(&self, k: usize) -> i32 {
        self.slice0_exp - (k as i32) * (self.bits_per_slice as i32)
    }
}

/// Scale metadata produced by [`ozaki_split_bf16_into`] and [`ozaki_split_f16_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OzakiHalfMeta {
    /// Binary exponent of slice `0` (`slice_exp(k) = slice0_exp - k * stride_bits`).
    pub slice0_exp: i32,
    /// Exponent step in bits between consecutive slices (`7` for BF16, `10` for FP16).
    pub stride_bits: u8,
    /// Number of slices written.
    pub num_slices: usize,
    /// Whether the entire input was zero.
    pub is_zero: bool,
}

impl OzakiHalfMeta {
    /// Binary exponent `e_k` such that slice `k` contributes `decode(slices[k][i]) * 2^(e_k)`.
    #[inline]
    #[must_use]
    pub const fn slice_exp(&self, k: usize) -> i32 {
        self.slice0_exp - (k as i32) * (self.stride_bits as i32)
    }
}

/// Metadata produced by [`OzakiCrtPlan::split_i8_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OzakiCrtMeta {
    /// Binary shift exponent such that `src[i] ≈ q[i] * 2^shift_exp`.
    pub shift_exp: i32,
    /// Integer precision budget in bits (`1..=53`).
    pub precision_bits: u32,
    /// Whether all inputs were zero.
    pub is_zero: bool,
}

/// Round to nearest even integer without requiring `std`.
#[inline]
fn round_ties_even(x: f64) -> f64 {
    if !x.is_finite() || x.abs() >= 4_503_599_627_370_496.0 {
        return x;
    }

    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let t = if exp < 0 {
        f64::from_bits(bits & (1_u64 << 63))
    } else if exp >= 52 {
        x
    } else {
        f64::from_bits(bits & !((1_u64 << (52 - exp)) - 1))
    };

    let rem = x - t;
    let abs_rem = rem.abs();

    if abs_rem > 0.5 {
        if rem > 0.0 { t + 1.0 } else { t - 1.0 }
    } else if abs_rem == 0.5 {
        let half_t = t * 0.5;
        let half_bits = half_t.to_bits();
        let half_exp = ((half_bits >> 52) & 0x7ff) as i32 - 1023;
        let is_even = if half_exp < 0 {
            half_t == 0.0
        } else if half_exp >= 52 {
            true
        } else {
            (half_bits & ((1_u64 << (52 - half_exp)) - 1)) == 0
        };

        if is_even {
            t
        } else if rem > 0.0 {
            t + 1.0
        } else {
            t - 1.0
        }
    } else {
        t
    }
}

/// Exact round-to-nearest-even `f64 -> bf16` (`u16` bits).
#[inline]
#[must_use]
pub fn f64_to_bf16_bits(x: f64) -> u16 {
    let f = x as f32;
    let bits = f.to_bits();

    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }

    let rounding_bias = 0x0000_7fff_u32 + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

/// Exact lossless `bf16` (`u16` bits) `-> f64`.
#[inline]
#[must_use]
pub fn bf16_bits_to_f64(bits: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

/// Exact round-to-nearest-even `f64 -> IEEE binary16` (`u16` bits).
#[inline]
#[must_use]
pub fn f64_to_f16_bits(x: f64) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & 0x000f_ffff_ffff_ffff;

    if exp == 0x7ff {
        return if frac != 0 {
            sign | 0x7e00 | ((frac >> 42) as u16)
        } else {
            sign | 0x7c00
        };
    }

    let unbiased = exp - 1023;

    if unbiased > 15 {
        return sign | 0x7c00;
    }

    if unbiased < -25 {
        return sign;
    }

    if unbiased < -14 {
        // Subnormal binary16: shift 53-bit significand right by (-14 - unbiased) + 42.
        let sig = frac | (1_u64 << 52);
        let shift = (-14 - unbiased) as u32 + 42;
        let mant = sig >> shift;
        let rem_mask = (1_u64 << shift) - 1;
        let rem = sig & rem_mask;
        let half = 1_u64 << (shift - 1);
        let rounded = if rem > half || (rem == half && (mant & 1) != 0) {
            mant + 1
        } else {
            mant
        };

        return sign | (rounded as u16);
    }

    // Normal binary16: round 52-bit fraction to 10 bits (shift = 42).
    let mant = frac >> 42;
    let rem = frac & ((1_u64 << 42) - 1);
    let half = 1_u64 << 41;
    let mut rounded = if rem > half || (rem == half && (mant & 1) != 0) {
        mant + 1
    } else {
        mant
    };

    let mut h_exp = (unbiased + 15) as u16;

    if rounded == 0x400 {
        rounded = 0;
        h_exp += 1;

        if h_exp >= 31 {
            return sign | 0x7c00;
        }
    }

    sign | (h_exp << 10) | (rounded as u16)
}

/// Exact lossless `IEEE binary16` (`u16` bits) `-> f64`.
#[inline]
#[must_use]
pub fn f16_bits_to_f64(bits: u16) -> f64 {
    let sign = u64::from(bits & 0x8000) << 48;
    let exp = (bits >> 10) & 0x1f;
    let frac = bits & 0x03ff;

    if exp == 0 {
        if frac == 0 {
            return f64::from_bits(sign);
        }

        // Normalize subnormal binary16 exactly.
        let val = f64::from(frac) * f64::from_bits((1023 - 24) << 52);

        return if sign != 0 { -val } else { val };
    }

    if exp == 31 {
        let f64_frac = u64::from(frac) << 42;
        return f64::from_bits(sign | (0x7ff_u64 << 52) | f64_frac);
    }

    let f64_exp = u64::from(exp) + (1023 - 15);
    let f64_frac = u64::from(frac) << 42;

    f64::from_bits(sign | (f64_exp << 52) | f64_frac)
}

fn find_max_abs(src: &[f64]) -> Result<f64, OzakiError> {
    let mut peak = 0.0_f64;

    for &x in src {
        if !x.is_finite() {
            return Err(OzakiError::NonFiniteInput);
        }

        let ax = x.abs();

        if ax > peak {
            peak = ax;
        }
    }

    Ok(peak)
}

/// Ozaki-I hierarchical `f64` -> signed `i8` slice splitter (`bits_per_slice ∈ 1..=7`).
///
/// With `bits_per_slice = 7`, every extracted slice entry lies strictly in `[-64, 64]`
/// with zero clipping and `8` slices cover `55 > 53` bits for exact round-trip
/// reconstruction of any finite `f64` vector within normal dynamic range.
///
/// Performs zero heap allocations.
///
/// # Errors
///
/// Returns [`OzakiError`] on empty slice list, invalid `bits_per_slice`, mismatched
/// slice lengths, or non-finite inputs.
pub fn ozaki_split_i8_into(
    src: &[f64],
    slices: &mut [&mut [i8]],
    bits_per_slice: u8,
) -> Result<OzakiI8Meta, OzakiError> {
    let num_slices = slices.len();

    if num_slices == 0 {
        return Err(OzakiError::InvalidSliceCount {
            count: 0,
            max: usize::MAX,
        });
    }

    if bits_per_slice == 0 || bits_per_slice > 7 {
        return Err(OzakiError::InvalidBitBudget {
            bits: u32::from(bits_per_slice),
            min: 1,
            max: 7,
        });
    }

    for slice in slices.iter() {
        if slice.len() != src.len() {
            return Err(OzakiError::LengthMismatch {
                expected: src.len(),
                actual: slice.len(),
            });
        }
    }

    let peak = find_max_abs(src)?;

    if src.is_empty() || peak == 0.0 {
        for slice in slices.iter_mut() {
            slice.fill(0);
        }

        return Ok(OzakiI8Meta {
            slice0_exp: 0,
            bits_per_slice,
            num_slices,
            is_zero: true,
        });
    }

    let (_, e_max) = decompose(peak);
    let b = i32::from(bits_per_slice);
    let slice0_exp = e_max + 2 - b;
    let max_q = f64::from(1_i32 << (bits_per_slice - 1));

    for (i, &x) in src.iter().enumerate() {
        let mut rem = x;

        for (k, slice) in slices.iter_mut().enumerate() {
            let exp_k = slice0_exp - (k as i32) * b;
            let scaled = scale_pow2(rem, -exp_k);
            let q = round_ties_even(scaled).clamp(-max_q, max_q);

            slice[i] = q as i8;
            rem -= scale_pow2(q, exp_k);
        }
    }

    Ok(OzakiI8Meta {
        slice0_exp,
        bits_per_slice,
        num_slices,
        is_zero: false,
    })
}

/// Reconstruct an `f64` slice from Ozaki-I `i8` slices using `DoubleDouble` accumulation.
///
/// # Errors
///
/// Returns [`OzakiError`] if slice count or slice lengths do not match `meta` and `dst`.
pub fn ozaki_reconstruct_i8_into(
    slices: &[&[i8]],
    meta: OzakiI8Meta,
    dst: &mut [f64],
) -> Result<(), OzakiError> {
    if slices.len() != meta.num_slices {
        return Err(OzakiError::InvalidSliceCount {
            count: slices.len(),
            max: meta.num_slices,
        });
    }

    for slice in slices {
        if slice.len() != dst.len() {
            return Err(OzakiError::LengthMismatch {
                expected: dst.len(),
                actual: slice.len(),
            });
        }
    }

    if meta.is_zero {
        dst.fill(0.0);
        return Ok(());
    }

    for (i, out) in dst.iter_mut().enumerate() {
        let mut acc = DoubleDouble::from(0.0);

        for (k, slice) in slices.iter().enumerate() {
            let q = slice[i];

            if q != 0 {
                acc += DoubleDouble::from(scale_pow2(f64::from(q), meta.slice_exp(k)));
            }
        }

        *out = acc.rounded();
    }

    Ok(())
}

/// Ozaki-I hierarchical `f64` -> `bf16` (`u16` bits) slice splitter.
///
/// Uses a uniform `7`-bit exponent step per slice so every slice stays centered in
/// `[-2, 2]` with zero subnormal underflow and `8` slices recover full 53-bit `f64`
/// precision. Performs zero heap allocations.
///
/// # Errors
///
/// Returns [`OzakiError`] on empty slice list, length mismatch, or non-finite inputs.
pub fn ozaki_split_bf16_into(
    src: &[f64],
    slices: &mut [&mut [u16]],
) -> Result<OzakiHalfMeta, OzakiError> {
    ozaki_split_half_impl(src, slices, 7, f64_to_bf16_bits, bf16_bits_to_f64)
}

/// Reconstruct an `f64` slice from Ozaki-I `bf16` slices.
///
/// # Errors
///
/// Returns [`OzakiError`] on slice count or length mismatch.
pub fn ozaki_reconstruct_bf16_into(
    slices: &[&[u16]],
    meta: OzakiHalfMeta,
    dst: &mut [f64],
) -> Result<(), OzakiError> {
    ozaki_reconstruct_half_impl(slices, meta, dst, bf16_bits_to_f64)
}

/// Ozaki-I hierarchical `f64` -> IEEE `f16` (`u16` bits) slice splitter.
///
/// Uses a uniform `10`-bit exponent step per slice so every slice stays centered in
/// `[-2, 2]` (strictly inside FP16's normal exponent band `[-14, 15]`) and `6` slices
/// recover full 53-bit `f64` precision. Performs zero heap allocations.
///
/// # Errors
///
/// Returns [`OzakiError`] on empty slice list, length mismatch, or non-finite inputs.
pub fn ozaki_split_f16_into(
    src: &[f64],
    slices: &mut [&mut [u16]],
) -> Result<OzakiHalfMeta, OzakiError> {
    ozaki_split_half_impl(src, slices, 10, f64_to_f16_bits, f16_bits_to_f64)
}

/// Reconstruct an `f64` slice from Ozaki-I `f16` slices.
///
/// # Errors
///
/// Returns [`OzakiError`] on slice count or length mismatch.
pub fn ozaki_reconstruct_f16_into(
    slices: &[&[u16]],
    meta: OzakiHalfMeta,
    dst: &mut [f64],
) -> Result<(), OzakiError> {
    ozaki_reconstruct_half_impl(slices, meta, dst, f16_bits_to_f64)
}

fn ozaki_split_half_impl(
    src: &[f64],
    slices: &mut [&mut [u16]],
    stride_bits: u8,
    encode: fn(f64) -> u16,
    decode: fn(u16) -> f64,
) -> Result<OzakiHalfMeta, OzakiError> {
    let num_slices = slices.len();

    if num_slices == 0 {
        return Err(OzakiError::InvalidSliceCount {
            count: 0,
            max: usize::MAX,
        });
    }

    for slice in slices.iter() {
        if slice.len() != src.len() {
            return Err(OzakiError::LengthMismatch {
                expected: src.len(),
                actual: slice.len(),
            });
        }
    }

    let peak = find_max_abs(src)?;

    if src.is_empty() || peak == 0.0 {
        for slice in slices.iter_mut() {
            slice.fill(0);
        }

        return Ok(OzakiHalfMeta {
            slice0_exp: 0,
            stride_bits,
            num_slices,
            is_zero: true,
        });
    }

    let (_, e_max) = decompose(peak);
    let step = i32::from(stride_bits);

    for (i, &x) in src.iter().enumerate() {
        let mut rem = x;

        for (k, slice) in slices.iter_mut().enumerate() {
            let exp_k = e_max - (k as i32) * step;
            let scaled = scale_pow2(rem, -exp_k);
            let bits = encode(scaled);

            slice[i] = bits;
            rem -= scale_pow2(decode(bits), exp_k);
        }
    }

    Ok(OzakiHalfMeta {
        slice0_exp: e_max,
        stride_bits,
        num_slices,
        is_zero: false,
    })
}

fn ozaki_reconstruct_half_impl(
    slices: &[&[u16]],
    meta: OzakiHalfMeta,
    dst: &mut [f64],
    decode: fn(u16) -> f64,
) -> Result<(), OzakiError> {
    if slices.len() != meta.num_slices {
        return Err(OzakiError::InvalidSliceCount {
            count: slices.len(),
            max: meta.num_slices,
        });
    }

    for slice in slices {
        if slice.len() != dst.len() {
            return Err(OzakiError::LengthMismatch {
                expected: dst.len(),
                actual: slice.len(),
            });
        }
    }

    if meta.is_zero {
        dst.fill(0.0);
        return Ok(());
    }

    for (i, out) in dst.iter_mut().enumerate() {
        let mut acc = DoubleDouble::from(0.0);

        for (k, slice) in slices.iter().enumerate() {
            let bits = slice[i];

            if (bits & 0x7fff) != 0 {
                acc += DoubleDouble::from(scale_pow2(decode(bits), meta.slice_exp(k)));
            }
        }

        *out = acc.rounded();
    }

    Ok(())
}

/// Precomputed stack-allocated Ozaki-II Chinese Remainder Theorem (CRT) plan
/// for multi-prime INT8 modular splitting and exact `f64` reconstruction.
///
/// Uses exact `u128`/`i128` CRT arithmetic whenever the modulus product `M < 2^127`
/// (up to 16 standard moduli, `~123` bits), and seamless `DoubleDouble` floating-point
/// CRT for `17..=20` moduli (`~153` bits), with zero heap allocations.
#[derive(Clone, Copy, Debug)]
pub struct OzakiCrtPlan {
    num_moduli: usize,
    moduli: [u16; MAX_CRT_MODULI],
    inv_mk: [u16; MAX_CRT_MODULI],
    use_u128: bool,
    prod_u128: u128,
    mk_u128: [u128; MAX_CRT_MODULI],
    prod_dd: DoubleDouble,
    inv_m_dd: [DoubleDouble; MAX_CRT_MODULI],
}

impl OzakiCrtPlan {
    /// Build a plan using the first `num_moduli` entries (`1..=20`) of [`OZAKI_II_MODULI`].
    ///
    /// # Errors
    ///
    /// Returns [`OzakiError::InvalidSliceCount`] if `num_moduli == 0 || num_moduli > MAX_CRT_MODULI`.
    pub fn new(num_moduli: usize) -> Result<Self, OzakiError> {
        if num_moduli == 0 || num_moduli > MAX_CRT_MODULI {
            return Err(OzakiError::InvalidSliceCount {
                count: num_moduli,
                max: MAX_CRT_MODULI,
            });
        }

        Self::from_moduli(&OZAKI_II_MODULI[..num_moduli])
    }

    /// Build a plan from custom pairwise-coprime moduli in `2..=256`.
    ///
    /// # Errors
    ///
    /// Returns [`OzakiError`] if slice count is outside `1..=20` or moduli are invalid
    /// or not pairwise coprime.
    pub fn from_moduli(input: &[u16]) -> Result<Self, OzakiError> {
        let n = input.len();

        if n == 0 || n > MAX_CRT_MODULI {
            return Err(OzakiError::InvalidSliceCount {
                count: n,
                max: MAX_CRT_MODULI,
            });
        }

        for i in 0..n {
            if input[i] < 2 || input[i] > 256 {
                return Err(OzakiError::InvalidModuli);
            }

            for j in (i + 1)..n {
                if gcd_u16(input[i], input[j]) != 1 {
                    return Err(OzakiError::InvalidModuli);
                }
            }
        }

        let mut moduli = [1_u16; MAX_CRT_MODULI];
        moduli[..n].copy_from_slice(input);

        // Compute product M in u128 (if it fits below 2^127) and in DoubleDouble.
        let mut prod_u128 = Some(1_u128);
        let mut prod_dd = DoubleDouble::from(1.0);

        for &m in &moduli[..n] {
            prod_dd *= DoubleDouble::from(f64::from(m));

            prod_u128 = prod_u128.and_then(|p| {
                let next = p.checked_mul(u128::from(m))?;
                (next < (1_u128 << 127)).then_some(next)
            });
        }

        let mut inv_mk = [0_u16; MAX_CRT_MODULI];
        let mut mk_u128 = [0_u128; MAX_CRT_MODULI];
        let mut inv_m_dd = [DoubleDouble::from(0.0); MAX_CRT_MODULI];

        for k in 0..n {
            let m_k = u32::from(moduli[k]);
            let mut rem = 1_u32;

            for (j, &mj) in moduli[..n].iter().enumerate() {
                if j != k {
                    rem = (rem * (u32::from(mj) % m_k)) % m_k;
                }
            }

            let inv = mod_inverse(rem, m_k).ok_or(OzakiError::InvalidModuli)?;
            inv_mk[k] = inv as u16;
            inv_m_dd[k] = DoubleDouble::from(1.0) / DoubleDouble::from(f64::from(moduli[k]));

            if let Some(prod) = prod_u128 {
                mk_u128[k] = prod / u128::from(moduli[k]);
            }
        }

        Ok(Self {
            num_moduli: n,
            moduli,
            inv_mk,
            use_u128: prod_u128.is_some(),
            prod_u128: prod_u128.unwrap_or(0),
            mk_u128,
            prod_dd,
            inv_m_dd,
        })
    }

    /// Number of active CRT moduli.
    #[inline]
    #[must_use]
    pub const fn num_moduli(&self) -> usize {
        self.num_moduli
    }

    /// Active CRT moduli slice.
    #[inline]
    #[must_use]
    pub fn moduli(&self) -> &[u16] {
        &self.moduli[..self.num_moduli]
    }

    /// Quantize `src` to `precision_bits`-bit signed integers (`1..=53`) and encode
    /// balanced `i8` residues modulo each CRT modulus.
    ///
    /// # Errors
    ///
    /// Returns [`OzakiError`] on slice count/length mismatch, invalid `precision_bits`,
    /// or non-finite input.
    pub fn split_i8_into(
        &self,
        src: &[f64],
        slices: &mut [&mut [i8]],
        precision_bits: u32,
    ) -> Result<OzakiCrtMeta, OzakiError> {
        if slices.len() != self.num_moduli {
            return Err(OzakiError::InvalidSliceCount {
                count: slices.len(),
                max: self.num_moduli,
            });
        }

        if precision_bits == 0 || precision_bits > 53 {
            return Err(OzakiError::InvalidBitBudget {
                bits: precision_bits,
                min: 1,
                max: 53,
            });
        }

        for slice in slices.iter() {
            if slice.len() != src.len() {
                return Err(OzakiError::LengthMismatch {
                    expected: src.len(),
                    actual: slice.len(),
                });
            }
        }

        let peak = find_max_abs(src)?;

        if src.is_empty() || peak == 0.0 {
            for slice in slices.iter_mut() {
                slice.fill(0);
            }

            return Ok(OzakiCrtMeta {
                shift_exp: 0,
                precision_bits,
                is_zero: true,
            });
        }

        let (_, e_max) = decompose(peak);
        let shift_exp = e_max + 1 - (precision_bits as i32);

        for (i, &x) in src.iter().enumerate() {
            let q = round_ties_even(scale_pow2(x, -shift_exp)) as i64;

            for (k, slice) in slices.iter_mut().enumerate() {
                slice[i] = balanced_mod_i64(q, i64::from(self.moduli[k]));
            }
        }

        Ok(OzakiCrtMeta {
            shift_exp,
            precision_bits,
            is_zero: false,
        })
    }

    /// Reconstruct a single signed integer from `i32` modular residues and scale by `2^shift_exp`.
    #[inline]
    #[must_use]
    pub fn reconstruct_scalar_i32(&self, residues: &[i32], shift_exp: i32) -> f64 {
        if self.use_u128 {
            let val = self.crt_u128_from_iter(residues.iter().map(|&r| i64::from(r)));
            scale_pow2(val as f64, shift_exp)
        } else {
            let val = self.crt_dd_from_iter(residues.iter().map(|&r| i64::from(r)));
            scale_pow2(val, shift_exp)
        }
    }

    /// Reconstruct a single signed integer from `i64` modular residues and scale by `2^shift_exp`.
    #[inline]
    #[must_use]
    pub fn reconstruct_scalar_i64(&self, residues: &[i64], shift_exp: i32) -> f64 {
        if self.use_u128 {
            let val = self.crt_u128_from_iter(residues.iter().copied());
            scale_pow2(val as f64, shift_exp)
        } else {
            let val = self.crt_dd_from_iter(residues.iter().copied());
            scale_pow2(val, shift_exp)
        }
    }

    /// Reconstruct a slice of `f64` outputs from `num_moduli` slices of `i32` modular
    /// accumulators (e.g., outputs of INT8 GEMMs `C_k = A_k * B_k`).
    ///
    /// # Errors
    ///
    /// Returns [`OzakiError`] on slice count or length mismatch.
    pub fn reconstruct_i32_into(
        &self,
        residues: &[&[i32]],
        shift_exp: i32,
        dst: &mut [f64],
    ) -> Result<(), OzakiError> {
        if residues.len() != self.num_moduli {
            return Err(OzakiError::InvalidSliceCount {
                count: residues.len(),
                max: self.num_moduli,
            });
        }

        for r in residues {
            if r.len() != dst.len() {
                return Err(OzakiError::LengthMismatch {
                    expected: dst.len(),
                    actual: r.len(),
                });
            }
        }

        for (i, out) in dst.iter_mut().enumerate() {
            let iter = residues.iter().map(|r| i64::from(r[i]));
            let raw = if self.use_u128 {
                self.crt_u128_from_iter(iter) as f64
            } else {
                self.crt_dd_from_iter(iter)
            };

            *out = scale_pow2(raw, shift_exp);
        }

        Ok(())
    }

    /// Reconstruct a slice of `f64` outputs from `num_moduli` slices of `i64` modular
    /// accumulators.
    ///
    /// # Errors
    ///
    /// Returns [`OzakiError`] on slice count or length mismatch.
    pub fn reconstruct_i64_into(
        &self,
        residues: &[&[i64]],
        shift_exp: i32,
        dst: &mut [f64],
    ) -> Result<(), OzakiError> {
        if residues.len() != self.num_moduli {
            return Err(OzakiError::InvalidSliceCount {
                count: residues.len(),
                max: self.num_moduli,
            });
        }

        for r in residues {
            if r.len() != dst.len() {
                return Err(OzakiError::LengthMismatch {
                    expected: dst.len(),
                    actual: r.len(),
                });
            }
        }

        for (i, out) in dst.iter_mut().enumerate() {
            let iter = residues.iter().map(|r| r[i]);
            let raw = if self.use_u128 {
                self.crt_u128_from_iter(iter) as f64
            } else {
                self.crt_dd_from_iter(iter)
            };

            *out = scale_pow2(raw, shift_exp);
        }

        Ok(())
    }

    #[inline]
    fn crt_u128_from_iter(&self, residues: impl Iterator<Item = i64>) -> i128 {
        let m_tot = self.prod_u128;
        let mut acc = 0_u128;

        for (k, r_raw) in residues.take(self.num_moduli).enumerate() {
            let m_k = i64::from(self.moduli[k]);
            let r_pos = r_raw.rem_euclid(m_k) as u128;
            let t_k = (r_pos * u128::from(self.inv_mk[k])) % (m_k as u128);
            let term = t_k * self.mk_u128[k];

            // `acc < m_tot` and `term < m_tot`, while `2 * m_tot < 2^128` because `m_tot < 2^127`.
            acc += term;

            if acc >= m_tot {
                acc -= m_tot;
            }
        }

        if acc >= m_tot / 2 {
            (acc as i128) - (m_tot as i128)
        } else {
            acc as i128
        }
    }

    #[inline]
    fn crt_dd_from_iter(&self, residues: impl Iterator<Item = i64>) -> f64 {
        let mut frac = DoubleDouble::from(0.0);

        for (k, r_raw) in residues.take(self.num_moduli).enumerate() {
            let m_k = i64::from(self.moduli[k]);
            let r_pos = r_raw.rem_euclid(m_k) as u32;
            let t_k = (r_pos * u32::from(self.inv_mk[k])) % (m_k as u32);

            frac += DoubleDouble::from(f64::from(t_k)) * self.inv_m_dd[k];
        }

        let k_round = round_ties_even(frac.rounded());
        let centered = frac - DoubleDouble::from(k_round);

        (centered * self.prod_dd).rounded()
    }
}

/// Convenience helper for one-shot Ozaki-II CRT `i8` modular splitting using the
/// standard [`OZAKI_II_MODULI`] prefix matching `slices.len()`.
///
/// # Errors
///
/// Returns [`OzakiError`] on invalid slice count, mismatched lengths, invalid bit budget,
/// or non-finite inputs.
pub fn ozaki_crt_split_i8_into(
    src: &[f64],
    slices: &mut [&mut [i8]],
    precision_bits: u32,
) -> Result<OzakiCrtMeta, OzakiError> {
    let plan = OzakiCrtPlan::new(slices.len())?;
    plan.split_i8_into(src, slices, precision_bits)
}

#[inline]
fn balanced_mod_i64(q: i64, m: i64) -> i8 {
    let mut r = q.rem_euclid(m);

    if r >= (m + 1) / 2 {
        r -= m;
    }

    r as i8
}

#[inline]
const fn gcd_u16(mut a: u16, mut b: u16) -> u16 {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }

    a
}

#[inline]
fn mod_inverse(a: u32, m: u32) -> Option<u32> {
    let mut t: i64 = 0;
    let mut new_t: i64 = 1;
    let mut r: i64 = i64::from(m);
    let mut new_r: i64 = i64::from(a % m);

    while new_r != 0 {
        let q = r / new_r;
        let tmp_t = t - q * new_t;
        t = new_t;
        new_t = tmp_t;

        let tmp_r = r - q * new_r;
        r = new_r;
        new_r = tmp_r;
    }

    if r != 1 {
        return None;
    }

    if t < 0 {
        t += i64::from(m);
    }

    Some(t as u32)
}
