//! Exact `<= 1 ULP` scalar edge-case fallbacks for [`super`].
//!
//! Only invoked for rare lanes outside the fast normal SIMD domain (subnormals,
//! overflow/underflow boundaries, `NaN`/`±inf`, negative logarithm inputs, and
//! large-angle Payne–Hanek trigonometric reductions).
#![forbid(unsafe_code)]

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Arithmetic as _;
use broomstick_core::Elementary;
use broomstick_core::compensated::DoubleDouble;

const LN2_HI_F64: f64 = f64::from_bits(0x3fe6_2e42_fefa_3800);
const LN2_LO_F64: f64 = f64::from_bits(0x3d2e_f357_93c7_6730);
const LOG2_E_F64: f64 = core::f64::consts::LOG2_E;
const TWO_POW_54: f64 = f64::from_bits((1023 + 54) << 52);
const TWO_POW_NEG_512: f64 = f64::from_bits((1023 - 512) << 52);
const TWO_POW_POS_512: f64 = f64::from_bits((1023 + 512) << 52);

#[inline]
fn round_nearest_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.round_ties_even()
    }

    #[cfg(not(feature = "std"))]
    {
        const MAGIC: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52

        if x.abs() >= 4_503_599_627_370_496.0 {
            x
        } else {
            ((x + MAGIC) - MAGIC).copysign(x)
        }
    }
}

#[inline]
fn exp2_normal_f64(k: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&k));
    f64::from_bits(((k + 1023) as u64) << 52)
}

#[inline]
fn exp_m1_poly_f64(r: f64) -> f64 {
    let r2 = r * r;
    let r4 = r2 * r2;
    let r8 = r4 * r4;

    let p01 = r.mul_add(1.0 / 6.0, 0.5);
    let p23 = r.mul_add(1.0 / 120.0, 1.0 / 24.0);
    let p45 = r.mul_add(1.0 / 5_040.0, 1.0 / 720.0);
    let p67 = r.mul_add(1.0 / 362_880.0, 1.0 / 40_320.0);
    let p89 = r.mul_add(1.0 / 39_916_800.0, 1.0 / 3_628_800.0);
    let pab = r.mul_add(1.0 / 6_227_020_800.0, 1.0 / 479_001_600.0);
    let pcd = r.mul_add(1.0 / 1_307_674_368_000.0, 1.0 / 87_178_291_200.0);

    let q0 = r2.mul_add(p23, p01);
    let q1 = r2.mul_add(p67, p45);
    let q2 = r2.mul_add(pab, p89);
    let q = r8.mul_add(r4.mul_add(pcd, q2), r4.mul_add(q1, q0));

    r2.mul_add(q, r)
}

#[inline]
pub(super) fn exp_edge_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }

    if x > 709.782_712_893_384 {
        return f64::INFINITY;
    }

    if x < -745.133_219_101_941_2 {
        return 0.0;
    }

    let k = round_nearest_f64(x * LOG2_E_F64);
    let ki = k as i32;
    let r = (-k).mul_add(LN2_LO_F64, (-k).mul_add(LN2_HI_F64, x));
    let val = 1.0 + exp_m1_poly_f64(r);

    if ki > 1020 {
        (val * exp2_normal_f64(ki - 512)) * TWO_POW_POS_512
    } else if ki < -1020 {
        (val * exp2_normal_f64(ki + 512)) * TWO_POW_NEG_512
    } else {
        val * exp2_normal_f64(ki)
    }
}

#[inline]
pub(super) fn expm1_edge_f64(x: f64) -> f64 {
    if x.is_nan() || x == 0.0 {
        return x;
    }

    if x > 709.782_712_893_384 {
        return f64::INFINITY;
    }

    if x < -40.0 {
        return -1.0;
    }

    if x.abs() <= 0.55 {
        return exp_m1_poly_f64(x);
    }

    exp_edge_f64(x) - 1.0
}

#[inline]
fn ln_positive_normal_f64(x: f64) -> f64 {
    let bits = x.to_bits();
    let mut ef = ((bits >> 52) as i32 - 1023) as f64;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);

    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        ef += 1.0;
    }

    let f = m - 1.0;
    let s = f / (2.0 + f);
    let z = s * s;
    let z2 = z * z;
    let z4 = z2 * z2;

    let p01 = z.mul_add(1.0 / 5.0, 1.0 / 3.0);
    let p23 = z.mul_add(1.0 / 9.0, 1.0 / 7.0);
    let p45 = z.mul_add(1.0 / 13.0, 1.0 / 11.0);
    let p67 = z.mul_add(1.0 / 17.0, 1.0 / 15.0);
    let p89 = z.mul_add(1.0 / 21.0, 1.0 / 19.0);

    let q0 = z2.mul_add(p23, p01);
    let q1 = z2.mul_add(p67, p45);
    let poly = 2.0 * z * z4.mul_add(z4.mul_add(p89, q1), q0);

    let hfsq = 0.5 * f * f;
    let corr = ef.mul_add(LN2_LO_F64, s * (hfsq + poly));

    ef.mul_add(LN2_HI_F64, f - (hfsq - corr))
}

#[inline]
pub(super) fn ln_edge_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }

    if x == 0.0 {
        return f64::NEG_INFINITY;
    }

    if x.is_infinite() {
        return f64::INFINITY;
    }

    if x < f64::MIN_POSITIVE {
        // Normalize positive subnormal into normal range without rounding.
        let shifted = x * TWO_POW_54;
        let ln_s = ln_positive_normal_f64(shifted);
        let adjust = DoubleDouble::from(-54.0)
            * DoubleDouble::new(core::f64::consts::LN_2, 2.319_046_813_846_299_6e-17);

        (DoubleDouble::from(ln_s) + adjust).rounded()
    } else {
        ln_positive_normal_f64(x)
    }
}

#[inline]
pub(super) fn ln_1p_edge_f64(x: f64) -> f64 {
    if x.is_nan() || x < -1.0 {
        return f64::NAN;
    }

    if x == -1.0 {
        return f64::NEG_INFINITY;
    }

    if x.is_infinite() {
        return f64::INFINITY;
    }

    if x.abs() <= 0.29 {
        let f = x;
        let s = f / (2.0 + f);
        let z = s * s;
        let z2 = z * z;
        let z4 = z2 * z2;

        let p01 = z.mul_add(1.0 / 5.0, 1.0 / 3.0);
        let p23 = z.mul_add(1.0 / 9.0, 1.0 / 7.0);
        let p45 = z.mul_add(1.0 / 13.0, 1.0 / 11.0);
        let p67 = z.mul_add(1.0 / 17.0, 1.0 / 15.0);
        let p89 = z.mul_add(1.0 / 21.0, 1.0 / 19.0);

        let q0 = z2.mul_add(p23, p01);
        let q1 = z2.mul_add(p67, p45);
        let poly = 2.0 * z * z4.mul_add(z4.mul_add(p89, q1), q0);
        let hfsq = 0.5 * f * f;

        return f - (hfsq - s * (hfsq + poly));
    }

    if x > 1.0e300 {
        return ln_positive_normal_f64(x);
    }

    let u = 1.0 + x;
    let c = if x.abs() >= 1.0 {
        (x - u) + 1.0
    } else {
        (1.0 - u) + x
    };

    ln_edge_f64(u) + c / u
}

#[inline]
pub(super) fn sin_cos_edge_f64(x: f64) -> (f64, f64) {
    if !x.is_finite() {
        return (f64::NAN, f64::NAN);
    }

    if x == 0.0 {
        return (x, 1.0);
    }

    Elementary::sin_cos(x)
}

#[inline]
pub(super) fn tanh_edge_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }

    let ax = x.abs();

    if ax >= 20.0 {
        return 1.0_f64.copysign(x);
    }

    if ax <= 0.6 {
        let z = ax * ax;
        let p = z.mul_add(
            z.mul_add(
                z.mul_add(-4.933_338_266_671_6e-7, -0.000_293_040_293_040_293_04),
                -0.022_222_222_222_222_223,
            ),
            -1.0 / 3.0,
        );
        let q = z.mul_add(
            z.mul_add(
                z.mul_add(
                    z.mul_add(4.933_338_266_671_6e-7, 0.000_310_800_310_800_310_8),
                    0.025_641_025_641_025_64,
                ),
                0.466_666_666_666_666_7,
            ),
            1.0,
        );
        let mag = (ax * z).mul_add(p / q, ax);

        return mag.copysign(x);
    }

    let e = exp_edge_f64(2.0 * ax);
    (1.0 - 2.0 / (e + 1.0)).copysign(x)
}

#[inline]
pub(super) fn limexp_edge_f64(x: f64, x_max: f64) -> f64 {
    if x.is_nan() || x_max.is_nan() {
        return f64::NAN;
    }

    if x <= x_max {
        exp_edge_f64(x)
    } else if x.is_infinite() {
        f64::INFINITY
    } else {
        let em = DoubleDouble::from(x_max).exp();
        let d = x - x_max;

        if d.is_infinite() {
            return f64::INFINITY;
        }

        // Evaluate 0.5 * d * (d / (1 + d)) to prevent d^2 overflow for huge finite d.
        let tail = 1.0 + d + 0.5 * d * (d / (1.0 + d));
        em.rounded().mul_add(tail, em.lo() * tail)
    }
}

#[inline]
pub(super) fn softplus_edge_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }

    if x >= 37.0 {
        return x;
    }

    if x <= -37.0 {
        return exp_edge_f64(x);
    }

    let ax = x.abs();
    let max_x_0 = if x > 0.0 { x } else { 0.0 };

    max_x_0 + ln_1p_edge_f64(exp_edge_f64(-ax))
}

#[inline]
pub(super) fn exp_edge_f32(x: f32) -> f32 {
    exp_edge_f64(f64::from(x)) as f32
}

#[inline]
pub(super) fn expm1_edge_f32(x: f32) -> f32 {
    expm1_edge_f64(f64::from(x)) as f32
}

#[inline]
pub(super) fn ln_edge_f32(x: f32) -> f32 {
    ln_edge_f64(f64::from(x)) as f32
}

#[inline]
pub(super) fn ln_1p_edge_f32(x: f32) -> f32 {
    ln_1p_edge_f64(f64::from(x)) as f32
}

#[inline]
pub(super) fn sin_cos_edge_f32(x: f32) -> (f32, f32) {
    let (s, c) = sin_cos_edge_f64(f64::from(x));
    (s as f32, c as f32)
}

#[inline]
pub(super) fn tanh_edge_f32(x: f32) -> f32 {
    tanh_edge_f64(f64::from(x)) as f32
}

#[inline]
pub(super) fn limexp_edge_f32(x: f32, x_max: f32) -> f32 {
    limexp_edge_f64(f64::from(x), f64::from(x_max)) as f32
}

#[inline]
pub(super) fn softplus_edge_f32(x: f32) -> f32 {
    softplus_edge_f64(f64::from(x)) as f32
}
