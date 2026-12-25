//! Base-two exponentiation with separate reduction of the phase and radius.

use core::f64::consts::{FRAC_PI_2, LN_2};

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _};
use broomstick_core::{Scaled, scaled::scale_pow2};

use super::float::LN_2_LO;
use super::{Complex, Float};

impl<T: Float> Complex<T> {
    /// Raise two to this complex power, preserving the phase of large imaginary inputs.
    pub fn exp2(self) -> Self {
        let radius = self.re.exp2();

        if self.im.is_zero() {
            return Self::new(radius, self.im);
        }

        if !self.im.is_finite() || self.re.is_nan() {
            return Self::new(T::NAN, T::NAN);
        }

        let x = self.re.to_f64();
        let y = self.im.to_f64();
        let angle = y * LN_2;

        if angle.is_subnormal() {
            // Here sin(y ln 2) rounds to y ln 2 and cos(y ln 2) to one.
            // Scaling first keeps significant bits even when the radius overflows.
            if !x.is_finite() {
                return Self::new(radius, radius.copysign(self.im));
            }

            let slope = Scaled::new(x.fract().exp2() * LN_2);
            let im = Scaled::new(y).product(slope);
            return Self::new(radius, T::from_f64(im.shifted(x as i32).rounded()));
        }

        let (s, c) = phase(y, angle);
        let radius64 = x.exp2();

        if radius64.is_normal() || !x.is_finite() {
            return Self::new(T::from_f64(radius64 * c), T::from_f64(radius64 * s));
        }

        // Split off the integer power of two so each component rounds separately.
        let fractional_power = x.fract().exp2();

        Complex::new(c, s).map(|v| T::from_f64(scale_pow2(v * fractional_power, x as i32)))
    }
}

// Up to 2^25 the quadratic term in the rotation is below one ulp of 1.
const FAST_PHASE_LIMIT: f64 = (1_u64 << 25) as f64;

// Correct both rounding the constant and rounding the multiplication.
fn phase(y: f64, angle: f64) -> (f64, f64) {
    if y.abs() <= FAST_PHASE_LIMIT {
        let tail = y.mul_add(LN_2, -angle) + y * LN_2_LO;
        let (s, c) = angle.sin_cos();

        // Close to a quadrant boundary the rotation can cancel a component.
        if s.abs().min(c.abs()) > 2.0 * tail.abs() {
            return (c.mul_add(tail, s), (-s).mul_add(tail, c));
        }
    }

    reduced_phase(y)
}

// Compute y * ln(2) / (2π) modulo one turn before rounding to f64.
// The table holds the integer word and 19 fractional words, most significant
// first. Word k is floor(2^(64k) * ln(2) / (2π)) modulo 2^64.
fn reduced_phase(y: f64) -> (f64, f64) {
    const TURNS: [u64; 20] = [
        0,
        0x1c3d_c98f_7e96_9bbb,
        0x2d82_160b_957f_bcf7,
        0x6384_efb3_4752_570d,
        0x875c_804e_baa7_e3f2,
        0x9dba_19bf_26d2_2f92,
        0x057d_72db_f62f_b884,
        0x40e5_36cc_0835_bad4,
        0x8c3f_ea6b_a432_f1cd,
        0x544d_633b_59f0_36cf,
        0x1243_456f_7646_8a7d,
        0x5a09_00ab_d7a3_e708,
        0xeffc_572f_1c7c_17fb,
        0x7f82_ec18_8aa3_23d9,
        0xdcc2_7116_9d40_8a0a,
        0xbab4_3090_d715_49ee,
        0xdd67_cd17_8b41_8a3a,
        0x2c69_58e8_94f9_8a46,
        0x3a97_ff6a_fab0_351e,
        0x73fb_6c6d_bf1e_2d0e,
    ];

    // |y| = significand * 2^(exponent - 52). Skip whole turns and read
    // 192 fractional bits so the 53-bit multiplication leaves 128 usable bits.
    debug_assert!(y.abs() >= 1.0 && y.is_finite());

    let bits = y.abs().to_bits();
    let significand = u128::from((bits & ((1 << 52) - 1)) | (1 << 52));
    let exponent = (bits >> 52) as usize - 1023;

    let start = 64 + exponent - 52;
    let words = &TURNS[start / 64..];
    let word = |i: usize| {
        let pair = (u128::from(words[i]) << 64) | u128::from(words[i + 1]);
        (pair << (start % 64)) >> 64
    };

    let high = (word(0) << 64) | word(1);
    let carry = (word(2) * significand) >> 64;
    let turns = high.wrapping_mul(significand).wrapping_add(carry);
    let turns = if y.is_sign_negative() {
        turns.wrapping_neg()
    } else {
        turns
    };

    // Round to the nearest quarter turn. The signed remainder is within ±π/4.
    let quadrant = turns.wrapping_add(1 << 125) >> 126;
    let remainder = (turns << 2) as i128;
    let angle = remainder as f64 * (FRAC_PI_2 * 2.0_f64.powi(-128));
    let (s, c) = angle.sin_cos();

    match quadrant {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}
