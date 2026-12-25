//! Zero-allocation fixed-order quadrature rules (Gauss–Legendre 7/15/31 and Clenshaw–Curtis).
//!
//! All rules run in pure `#![no_std]` with zero heap allocations and constant
//! stack usage, making them suitable for inner loops and embedded targets.

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};
use broomstick_sum::{Neumaier, SumAlgorithm};

use crate::CallbackError;

/// Positive half + zero abscissae of 7-point Gauss–Legendre on `[-1, 1]` (exact up to deg 13).
const GL7_X: [f64; 4] = [
    0.949_107_912_342_758_5,
    0.741_531_185_599_394_5,
    0.405_845_151_377_397_2,
    0.0,
];
const GL7_W: [f64; 4] = [
    0.129_484_966_168_869_7,
    0.279_705_391_489_276_64,
    0.381_830_050_505_118_9,
    0.417_959_183_673_469_4,
];

/// Positive half + zero abscissae of 15-point Gauss–Legendre on `[-1, 1]` (exact up to deg 29).
const GL15_X: [f64; 8] = [
    0.987_992_518_020_485_4,
    0.937_273_392_400_706,
    0.848_206_583_410_427_2,
    0.724_417_731_360_170_1,
    0.570_972_172_608_538_8,
    0.394_151_347_077_563_4,
    0.201_194_093_997_434_51,
    0.0,
];
const GL15_W: [f64; 8] = [
    0.030_753_241_996_117_27,
    0.070_366_047_488_108_12,
    0.107_159_220_467_171_94,
    0.139_570_677_926_154_32,
    0.166_269_205_816_993_92,
    0.186_161_000_015_562_2,
    0.198_431_485_327_111_58,
    0.202_578_241_925_561_3,
];

/// Positive half + zero abscissae of 31-point Gauss–Legendre on `[-1, 1]` (exact up to deg 61).
const GL31_X: [f64; 16] = [
    0.997_087_481_819_477,
    0.984_685_909_665_152_5,
    0.962_503_925_092_949_7,
    0.930_756_997_896_648_1,
    0.889_760_029_948_271_1,
    0.839_920_320_146_267_4,
    0.781_733_148_416_624_9,
    0.715_776_784_586_853_2,
    0.642_706_722_924_260_3,
    0.563_249_161_407_149_3,
    0.478_193_782_044_902_5,
    0.388_385_901_608_232_94,
    0.294_718_069_981_701_64,
    0.198_121_199_335_570_62,
    0.099_555_312_152_341_52,
    0.0,
];
const GL31_W: [f64; 16] = [
    0.007_470_831_579_248_775_5,
    0.017_318_620_790_310_584,
    0.027_009_019_184_979_423,
    0.036_432_273_912_385_47,
    0.045_493_707_527_201_104,
    0.054_103_082_424_916_855,
    0.062_174_786_561_028_43,
    0.069_628_583_235_410_37,
    0.076_390_386_598_776_62,
    0.082_392_991_761_589_26,
    0.087_576_740_608_477_88,
    0.091_890_113_893_641_48,
    0.095_290_242_912_319_51,
    0.097_743_335_386_328_72,
    0.099_225_011_226_672_31,
    0.099_720_544_793_426_46,
];

fn eval_gl_odd<const HALF: usize, E>(
    a: f64,
    b: f64,
    xs: &[f64; HALF],
    ws: &[f64; HALF],
    mut f: impl FnMut(f64) -> Result<f64, E>,
) -> Result<f64, CallbackError<E>> {
    if !a.is_finite() || !b.is_finite() {
        return Err(CallbackError::NonFinite);
    }

    if a == b {
        return Ok(0.0);
    }

    let center = a.midpoint(b);
    let half = 0.5 * (b - a);

    if !center.is_finite() || !half.is_finite() {
        return Err(CallbackError::NonFinite);
    }

    let fc = f(center).map_err(CallbackError::Evaluation)?;

    if !fc.is_finite() {
        return Err(CallbackError::NonFinite);
    }

    let mut acc = Neumaier::start::<f64>();
    Neumaier::add(&mut acc, ws[HALF - 1] * fc);

    for j in 0..HALF - 1 {
        let offset = half * xs[j];
        let f1 = f(center - offset).map_err(CallbackError::Evaluation)?;
        let f2 = f(center + offset).map_err(CallbackError::Evaluation)?;

        if !f1.is_finite() || !f2.is_finite() {
            return Err(CallbackError::NonFinite);
        }

        Neumaier::add(&mut acc, ws[j] * (f1 + f2));
    }

    let total = half * Neumaier::total(acc);

    if total.is_finite() {
        Ok(total)
    } else {
        Err(CallbackError::NonFinite)
    }
}

/// Zero-allocation 7-point Gauss–Legendre quadrature over `[a, b]` (exact for polynomials up to degree 13).
///
/// # Errors
///
/// Rejects non-finite bounds, samples, or totals.
pub fn gauss_legendre_7(
    a: f64,
    b: f64,
    mut f: impl FnMut(f64) -> f64,
) -> Result<f64, CallbackError> {
    try_gauss_legendre_7(a, b, |x| Ok(f(x)))
}

/// Fallible zero-allocation 7-point Gauss–Legendre quadrature over `[a, b]`.
///
/// # Errors
///
/// Propagates [`CallbackError::Evaluation`] and rejects non-finite bounds, samples, or totals.
pub fn try_gauss_legendre_7<E>(
    a: f64,
    b: f64,
    f: impl FnMut(f64) -> Result<f64, E>,
) -> Result<f64, CallbackError<E>> {
    eval_gl_odd(a, b, &GL7_X, &GL7_W, f)
}

/// Zero-allocation 15-point Gauss–Legendre quadrature over `[a, b]` (exact for polynomials up to degree 29).
///
/// # Errors
///
/// Rejects non-finite bounds, samples, or totals.
pub fn gauss_legendre_15(
    a: f64,
    b: f64,
    mut f: impl FnMut(f64) -> f64,
) -> Result<f64, CallbackError> {
    try_gauss_legendre_15(a, b, |x| Ok(f(x)))
}

/// Fallible zero-allocation 15-point Gauss–Legendre quadrature over `[a, b]`.
///
/// # Errors
///
/// Propagates [`CallbackError::Evaluation`] and rejects non-finite bounds, samples, or totals.
pub fn try_gauss_legendre_15<E>(
    a: f64,
    b: f64,
    f: impl FnMut(f64) -> Result<f64, E>,
) -> Result<f64, CallbackError<E>> {
    eval_gl_odd(a, b, &GL15_X, &GL15_W, f)
}

/// Zero-allocation 31-point Gauss–Legendre quadrature over `[a, b]` (exact for polynomials up to degree 61).
///
/// # Errors
///
/// Rejects non-finite bounds, samples, or totals.
pub fn gauss_legendre_31(
    a: f64,
    b: f64,
    mut f: impl FnMut(f64) -> f64,
) -> Result<f64, CallbackError> {
    try_gauss_legendre_31(a, b, |x| Ok(f(x)))
}

/// Fallible zero-allocation 31-point Gauss–Legendre quadrature over `[a, b]`.
///
/// # Errors
///
/// Propagates [`CallbackError::Evaluation`] and rejects non-finite bounds, samples, or totals.
pub fn try_gauss_legendre_31<E>(
    a: f64,
    b: f64,
    f: impl FnMut(f64) -> Result<f64, E>,
) -> Result<f64, CallbackError<E>> {
    eval_gl_odd(a, b, &GL31_X, &GL31_W, f)
}

/// Zero-allocation fixed-order Clenshaw–Curtis quadrature over `[a, b]` using
/// `order + 1` Chebyshev–Lobatto nodes (`order >= 1`).
///
/// Exact for polynomials up to degree `order` (and `order + 1` for even `order`).
/// Computes weights on the fly with zero heap allocation.
///
/// # Errors
///
/// Rejects `order == 0` ([`CallbackError::InvalidTolerance`]) and non-finite bounds, samples, or totals.
pub fn clenshaw_curtis(
    a: f64,
    b: f64,
    order: usize,
    mut f: impl FnMut(f64) -> f64,
) -> Result<f64, CallbackError> {
    try_clenshaw_curtis(a, b, order, |x| Ok(f(x)))
}

/// Fallible zero-allocation Clenshaw–Curtis quadrature over `[a, b]`.
///
/// # Errors
///
/// Rejects `order == 0`, propagates [`CallbackError::Evaluation`], and rejects non-finite values.
pub fn try_clenshaw_curtis<E>(
    a: f64,
    b: f64,
    order: usize,
    mut f: impl FnMut(f64) -> Result<f64, E>,
) -> Result<f64, CallbackError<E>> {
    if order == 0 {
        return Err(CallbackError::InvalidTolerance);
    }

    if !a.is_finite() || !b.is_finite() {
        return Err(CallbackError::NonFinite);
    }

    if a == b {
        return Ok(0.0);
    }

    let center = a.midpoint(b);
    let half = 0.5 * (b - a);

    if !center.is_finite() || !half.is_finite() {
        return Err(CallbackError::NonFinite);
    }

    if order == 1 {
        let fa = f(a).map_err(CallbackError::Evaluation)?;
        let fb = f(b).map_err(CallbackError::Evaluation)?;

        if !fa.is_finite() || !fb.is_finite() {
            return Err(CallbackError::NonFinite);
        }

        let total = half * (fa + fb);

        return if total.is_finite() {
            Ok(total)
        } else {
            Err(CallbackError::NonFinite)
        };
    }

    let n_f = order as f64;
    let half_n = order / 2;
    let mut acc = Neumaier::start::<f64>();

    for j in 0..=order {
        let x = if j == 0 {
            a
        } else if j == order {
            b
        } else {
            let t = -(core::f64::consts::PI * (j as f64) / n_f).cos();
            t.mul_add(half, center)
        };

        let y = f(x).map_err(CallbackError::Evaluation)?;

        if !y.is_finite() {
            return Err(CallbackError::NonFinite);
        }

        // Exact Clenshaw–Curtis weight w_j = (c_j / N) * (1 - sum_{k=1}^{N/2} b_k / (4k^2 - 1) * cos(2*pi*k*j/N)).
        let mut inner = 0.0_f64;

        for k in 1..=half_n {
            let b_k = if 2 * k == order { 1.0 } else { 2.0 };
            let kf = k as f64;
            let angle = core::f64::consts::TAU * ((k * j) as f64) / n_f;

            inner += (b_k / (4.0 * kf * kf - 1.0)) * angle.cos();
        }

        let c_j = if j == 0 || j == order { 1.0 } else { 2.0 };
        let w = (c_j / n_f) * (1.0 - inner);

        Neumaier::add(&mut acc, w * y);
    }

    let total = half * Neumaier::total(acc);

    if total.is_finite() {
        Ok(total)
    } else {
        Err(CallbackError::NonFinite)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gauss_legendre_rules_match_exact_polynomial_degrees() {
        // GL7 exact up to deg 13, GL15 up to deg 29, GL31 up to deg 61.
        for p in (0_i32..=12).step_by(2) {
            let exact = 2.0 / f64::from(p + 1);
            let v7 = gauss_legendre_7(-1.0, 1.0, |x| x.powi(p)).unwrap();

            assert!((v7 - exact).abs() <= 4.0 * f64::EPSILON, "GL7 deg {p}");
        }

        for p in (0_i32..=28).step_by(2) {
            let exact = 2.0 / f64::from(p + 1);
            let v15 = gauss_legendre_15(-1.0, 1.0, |x| x.powi(p)).unwrap();

            assert!((v15 - exact).abs() <= 4.0 * f64::EPSILON, "GL15 deg {p}");
        }

        for p in (0_i32..=60).step_by(2) {
            let exact = 2.0 / f64::from(p + 1);
            let v31 = gauss_legendre_31(-1.0, 1.0, |x| x.powi(p)).unwrap();

            assert!((v31 - exact).abs() <= 8.0 * f64::EPSILON, "GL31 deg {p}");
        }

        // Reversed bounds negate integral.
        let r = gauss_legendre_15(core::f64::consts::PI, 0.0, f64::sin).unwrap();

        assert!((r + 2.0).abs() <= 1e-14);
    }

    #[test]
    fn clenshaw_curtis_matches_polynomials_and_smooth_integrals() {
        // Order 16 is exact for all polynomials up to degree 17.
        for p in 0_i32..=16 {
            let exact = (1.0_f64.powi(p + 1) - (-1.0_f64).powi(p + 1)) / f64::from(p + 1);
            let got = clenshaw_curtis(-1.0, 1.0, 16, |x| x.powi(p)).unwrap();

            assert!(
                (got - exact).abs() <= 8.0 * f64::EPSILON,
                "CC16 deg {p}: {got} vs {exact}"
            );
        }

        let s = clenshaw_curtis(0.0, core::f64::consts::PI, 24, f64::sin).unwrap();

        assert!((s - 2.0).abs() <= 1e-14);
        assert_eq!(
            clenshaw_curtis(0.0, 1.0, 0, |x| x),
            Err(CallbackError::InvalidTolerance)
        );
    }
}
