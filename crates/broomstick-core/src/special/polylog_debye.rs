//! Real dilogarithm ([`dilog`] / [`polylog2`]) and Debye functions ([`debye_1`],
//! [`debye_3`]).
//!
//! All implementations are `#![no_std]`, zero-allocation, and `#![forbid(unsafe_code)]`,
//! evaluated internally in `DoubleDouble` (~106-bit) arithmetic to achieve
//! near-correctly-rounded (`<= 1 ULP`) accuracy across the entire real domain.

use crate::compensated::DoubleDouble;
use crate::{Float, One, Zero};

/// Exact 106-bit `π² / 6 = ζ(2) = Li₂(1)`.
const DD_PI2_OVER_6: DoubleDouble =
    DoubleDouble::new(1.644_934_066_848_226_4, 3.040_672_350_398_476e-17);

/// Exact 106-bit `π² / 12 = -Li₂(-1)`.
const DD_PI2_OVER_12: DoubleDouble =
    DoubleDouble::new(0.822_467_033_424_113_2, 1.520_336_175_199_238e-17);

/// Exact 106-bit `π⁴ / 90 = ζ(4)`.
const DD_PI4_OVER_90: DoubleDouble =
    DoubleDouble::new(1.082_323_233_711_138_1, 4.748_512_042_855_365e-17);

/// Exact 106-bit `π⁴ / 5 = 18 * ζ(4)`.
const DD_PI4_OVER_5: DoubleDouble =
    DoubleDouble::new(19.481_818_206_800_487, 8.547_321_677_139_657e-16);

/// Exact 106-bit `1 / 6`.
const DD_ONE_SIXTH: DoubleDouble =
    DoubleDouble::new(0.166_666_666_666_666_66, 9.251_858_538_542_97e-18);

/// Exact 106-bit Bernoulli coefficients `B_{2m} / ((2m)! * (2m + 1))` for `m = 1..=30`.
///
/// Shared by both `D_1(x)` (all 30 terms for `x <= 2`) and `Li_2(1 - exp(-w))`
/// (first 18 terms for `|w| <= ln(2)`).
const DEBYE1_BERNOULLI: [DoubleDouble; 30] = [
    DoubleDouble::new(0.027_777_777_777_777_776, 1.541_976_423_090_495_1e-18),
    DoubleDouble::new(-0.000_277_777_777_777_777_8, -2.409_338_161_078_898_7e-22),
    DoubleDouble::new(4.724_111_866_969_01e-6, 4.443_241_612_959_066e-23),
    DoubleDouble::new(-9.185_773_074_661_964e-8, 5.312_318_260_098_344e-24),
    DoubleDouble::new(1.897_886_998_897_1e-9, -1.473_577_604_899_794_4e-25),
    DoubleDouble::new(-4.064_761_645_144_225_6e-11, 7.676_496_313_461_845e-28),
    DoubleDouble::new(8.921_691_020_456_452e-13, 2.504_088_288_493_853_8e-29),
    DoubleDouble::new(-1.993_929_586_072_107_4e-14, -1.252_812_685_396_022_9e-30),
    DoubleDouble::new(4.518_980_029_619_918e-16, -5.906_016_243_096_928_5e-33),
    DoubleDouble::new(-1.035_651_761_218_124_7e-17, 1.628_987_536_685_813e-34),
    DoubleDouble::new(2.395_218_621_026_187e-19, -2.367_884_564_895_390_3e-35),
    DoubleDouble::new(-5.581_785_874_325_009e-21, -3.538_383_091_281_489e-37),
    DoubleDouble::new(1.309_150_755_418_321_3e-22, 3.532_724_674_171_754_6e-39),
    DoubleDouble::new(-3.087_419_802_426_740_3e-24, -7.538_723_230_122_527e-42),
    DoubleDouble::new(7.315_975_652_702_203e-26, 4.948_176_085_990_111e-42),
    DoubleDouble::new(-1.740_845_657_234_001e-27, 1.354_882_781_750_496_5e-43),
    DoubleDouble::new(4.157_635_644_613_9e-29, -1.603_790_204_412_313_3e-45),
    DoubleDouble::new(-9.962_148_488_284_622e-31, -4.188_132_376_361_114_5e-47),
    DoubleDouble::new(2.394_034_424_896_165_2e-32, 8.156_850_623_272_498e-49),
    DoubleDouble::new(-5.768_347_355_367_39e-34, -3.884_454_087_479_587e-50),
    DoubleDouble::new(1.393_179_479_647_008e-35, -5.540_931_044_931_126e-52),
    DoubleDouble::new(-3.372_121_965_485_089_4e-37, -4.498_080_753_750_121_7e-54),
    DoubleDouble::new(8.178_208_777_562_102e-39, 1.322_655_005_980_974_4e-55),
    DoubleDouble::new(-1.987_010_831_152_386e-40, -2.050_189_936_348_609_3e-57),
    DoubleDouble::new(4.835_778_518_040_550_7e-42, 2.170_644_964_684_431e-58),
    DoubleDouble::new(-1.178_693_724_871_838_4e-43, -5.865_952_007_079_016e-60),
    DoubleDouble::new(2.877_096_408_117_257e-45, -5.555_064_033_778_288e-62),
    DoubleDouble::new(-7.032_059_098_156_028e-47, -4.052_027_685_282_917_6e-63),
    DoubleDouble::new(1.720_860_314_503_314_5e-48, 8.781_224_247_845_024e-65),
    DoubleDouble::new(-4.216_072_390_560_445_6e-50, 1.418_893_924_459_530_5e-66),
];

/// Exact 106-bit Bernoulli coefficients `3 * B_{2m} / ((2m)! * (2m + 3))` for `m = 1..=30`.
const DEBYE3_BERNOULLI: [DoubleDouble; 30] = [
    DoubleDouble::new(0.05, -2.775_557_561_562_891_5e-18),
    DoubleDouble::new(-0.000_595_238_095_238_095_3, 5.369_382_187_547_26e-20),
    DoubleDouble::new(1.102_292_768_959_435_7e-5, -7.433_573_096_185_888e-22),
    DoubleDouble::new(-2.254_689_754_689_754_7e-7, -1.955_631_624_252_352_9e-25),
    DoubleDouble::new(4.817_713_151_046_484_5e-9, -8.773_025_689_851_514e-26),
    DoubleDouble::new(-1.056_838_027_737_498_6e-10, 7.034_193_343_859_738e-28),
    DoubleDouble::new(2.361_624_093_650_237_4e-12, 1.876_742_134_564_224e-29),
    DoubleDouble::new(-5.352_126_783_667_236e-14, -2.698_509_077_455_840_7e-30),
    DoubleDouble::new(1.226_580_293_753_977_9e-15, -8.646_462_491_171_057e-32),
    DoubleDouble::new(-2.836_785_258_988_776_4e-17, 6.471_675_368_543_474e-34),
    DoubleDouble::new(6.610_803_394_032_275e-19, -1.797_925_826_333_988e-36),
    DoubleDouble::new(-1.550_496_076_201_391_3e-20, -1.484_428_448_373_478_6e-36),
    DoubleDouble::new(3.656_593_489_271_863e-22, -1.482_335_159_390_634e-39),
    DoubleDouble::new(-8.664_694_284_229_884e-24, -5.069_964_609_977_812e-40),
    DoubleDouble::new(2.061_774_956_670_621e-25, 7.683_348_777_018_184e-42),
    DoubleDouble::new(-4.924_106_287_604_745e-27, 1.425_636_834_606_860_5e-44),
    DoubleDouble::new(1.179_869_574_822_863_5e-28, -2.127_428_912_067_692e-45),
    DoubleDouble::new(-2.835_380_723_588_700_3e-30, 1.637_538_068_922_332_7e-46),
    DoubleDouble::new(6.831_756_773_484_179e-32, -2.078_072_631_087_383_6e-48),
    DoubleDouble::new(-1.650_015_638_860_904_7e-33, 7.784_479_514_140_426e-50),
    DoubleDouble::new(3.993_781_174_988_09e-35, -2.122_953_174_898_695_4e-51),
    DoubleDouble::new(-9.685_882_241_286_96e-37, 7.415_808_639_515_762e-53),
    DoubleDouble::new(2.353_321_301_298_482_4e-38, 1.792_197_202_961_553e-54),
    DoubleDouble::new(-5.727_266_513_321_583e-40, -1.550_540_697_535_558_6e-56),
    DoubleDouble::new(1.395_988_892_943_781_8e-41, -1.188_903_461_749_591e-57),
    DoubleDouble::new(-3.407_496_404_629_496_4e-43, -1.116_487_248_907_405_6e-59),
    DoubleDouble::new(8.328_436_970_865_744e-45, 2.649_807_706_653_382e-61),
    DoubleDouble::new(-2.038_105_264_041_832e-46, 7.867_714_729_558_088e-63),
    DoubleDouble::new(4.993_315_994_542_404_5e-48, 2.448_368_948_025_748_5e-64),
    DoubleDouble::new(-1.224_668_646_781_843_7e-49, -1.304_489_693_194_582_3e-66),
];

/// Direct Taylor series for `Li_2(z)` when `|z| < 1e-8` (105-bit accurate in 4 terms).
fn dilog_tiny_dd(z: DoubleDouble) -> DoubleDouble {
    let inv9 = DoubleDouble::ONE / DoubleDouble::from(9.0);
    let inv16 = DoubleDouble::from(0.0625);
    let inv4 = DoubleDouble::from(0.25);

    z * (DoubleDouble::ONE + z * (inv4 + z * (inv9 + z * inv16)))
}

/// Bernoulli series for `Li_2(z)` on `z in [-1, 0.5]`, using `w = -ln(1 - z)`
/// with `|w| <= ln(2)`:
///
/// `Li_2(1 - exp(-w)) = w - w^2 / 4 + sum_{m=1}^{18} (B_{2m} / (2m+1)!) w^{2m+1}`.
fn dilog_bernoulli_dd(z: DoubleDouble) -> DoubleDouble {
    if z.rounded().abs() < 1.0e-8 {
        return dilog_tiny_dd(z);
    }

    let w = -(-z).ln_1p();
    let w2 = w * w;

    let mut poly = DEBYE1_BERNOULLI[17];
    let mut k = 17_usize;

    while k > 0 {
        k -= 1;
        poly = poly * w2 + DEBYE1_BERNOULLI[k];
    }

    w - w2.shifted(-2) + (w * w2) * poly
}

fn dilog_f64(x: f64) -> f64 {
    if x.is_nan() || x > 1.0 {
        return f64::NAN;
    }

    if x == 0.0 {
        return x;
    }

    if x == 1.0 {
        return DD_PI2_OVER_6.rounded();
    }

    if x == -1.0 {
        return -DD_PI2_OVER_12.rounded();
    }

    if x == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }

    let xd = DoubleDouble::from(x);

    if x > 0.5 {
        // Euler reflection: Li_2(x) = pi^2/6 - ln(x) * ln(1 - x) - Li_2(1 - x),
        // with z = 1 - x in (0, 0.5) exact by Sterbenz's lemma.
        let z = DoubleDouble::ONE - xd;
        let ln_x = (-z).ln_1p();
        let ln_z = z.ln();

        return (DD_PI2_OVER_6 - ln_x * ln_z - dilog_bernoulli_dd(z)).rounded();
    }

    if x < -1.0 {
        // Inversion: Li_2(x) = -pi^2/6 - 0.5 * ln(-x)^2 - Li_2(1 / x),
        // with 1 / x in (-1, 0).
        let ln_neg_x = (-xd).ln();
        let inv_x = DoubleDouble::ONE / xd;

        return (-DD_PI2_OVER_6 - (ln_neg_x * ln_neg_x).halved() - dilog_bernoulli_dd(inv_x))
            .rounded();
    }

    dilog_bernoulli_dd(xd).rounded()
}

fn debye_1_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }

    if x == 0.0 {
        return 1.0;
    }

    if x.is_infinite() {
        return 0.0;
    }

    let xd = DoubleDouble::from(x);

    if x <= 2.0 {
        let x2 = xd * xd;
        let mut poly = DEBYE1_BERNOULLI[29];
        let mut k = 29_usize;

        while k > 0 {
            k -= 1;
            poly = poly * x2 + DEBYE1_BERNOULLI[k];
        }

        return (DoubleDouble::ONE - xd.shifted(-2) + x2 * poly).rounded();
    }

    // For x > 100, e^{-x} < 4e-44 is well below 106-bit DoubleDouble precision.
    if x > 100.0 {
        return (DD_PI2_OVER_6 / xd).rounded();
    }

    // Exact polylogarithmic tail: D_1(x) = (pi^2 / 6 - sum_{k>=1} e^{-kx} (1/k^2 + x/k)) / x.
    let ex = (-xd).exp();
    let mut ek = ex;
    let mut tail = DoubleDouble::ZERO;

    for k in 1..=50_u32 {
        let inv_k = DoubleDouble::ONE / DoubleDouble::from(f64::from(k));
        let term = ek * (inv_k * inv_k + xd * inv_k);
        tail += term;

        if term.rounded() <= 1.0e-34 * tail.rounded().max(1.0) {
            break;
        }

        ek *= ex;
    }

    ((DD_PI2_OVER_6 - tail) / xd).rounded()
}

fn debye_3_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }

    if x == 0.0 {
        return 1.0;
    }

    if x.is_infinite() {
        return 0.0;
    }

    let xd = DoubleDouble::from(x);

    if x <= 2.0 {
        let x2 = xd * xd;
        let mut poly = DEBYE3_BERNOULLI[29];
        let mut k = 29_usize;

        while k > 0 {
            k -= 1;
            poly = poly * x2 + DEBYE3_BERNOULLI[k];
        }

        let linear = (xd * DoubleDouble::from(3.0)).shifted(-3);

        return (DoubleDouble::ONE - linear + x2 * poly).rounded();
    }

    // Divide sequentially by x to avoid overflowing x^3 for huge x (e.g. x = 1e105).
    if x > 100.0 {
        return (((DD_PI4_OVER_5 / xd) / xd) / xd).rounded();
    }

    // Exact polylogarithmic tail:
    // D_3(x) = 18 / x^3 * (pi^4 / 90 - sum_{k>=1} e^{-kx} (1/k^4 + x/k^3 + x^2/(2k^2) + x^3/(6k))).
    let ex = (-xd).exp();
    let x2 = xd * xd;
    let x2_half = x2.halved();
    let x3 = x2 * xd;
    let x3_sixth = x3 * DD_ONE_SIXTH;

    let mut ek = ex;
    let mut tail = DoubleDouble::ZERO;

    for k in 1..=50_u32 {
        let inv_k = DoubleDouble::ONE / DoubleDouble::from(f64::from(k));
        let inv_k2 = inv_k * inv_k;
        let term =
            ek * (inv_k2 * inv_k2 + xd * inv_k2 * inv_k + x2_half * inv_k2 + x3_sixth * inv_k);
        tail += term;

        if term.rounded() <= 1.0e-34 * tail.rounded().max(1.0) {
            break;
        }

        ek *= ex;
    }

    ((DD_PI4_OVER_90 - tail) * DoubleDouble::from(18.0) / x3).rounded()
}

/// Real dilogarithm $\operatorname{Li}_2(x) = -\int_0^x \frac{\ln(1 - t)}{t}\, dt$
/// for $x \le 1$.
///
/// Returns `NaN` for $x > 1$ or `NaN`, exact $\pi^2 / 6$ at $x = 1$,
/// exact $-\pi^2 / 12$ at $x = -1$, signed `0` at $x = 0$, and $-\infty$ at
/// $x = -\infty$.
#[inline]
#[must_use]
pub fn dilog<F: Float>(x: F) -> F {
    F::from_f64(dilog_f64(x.to_f64()))
}

/// Alias for the real dilogarithm [`dilog`], $\operatorname{Li}_2(x)$ for $x \le 1$.
#[inline]
#[must_use]
pub fn polylog2<F: Float>(x: F) -> F {
    dilog(x)
}

/// First-order Debye function $D_1(x) = \frac{1}{x} \int_0^x \frac{t}{e^t - 1}\, dt$
/// for $x \ge 0$.
///
/// Returns `1` at $x = 0$, `0` at $x = +\infty$, and `NaN` for $x < 0$ or `NaN`.
/// Satisfies the large-$x$ asymptotic $D_1(x) \sim \frac{\pi^2}{6x}$.
#[inline]
#[must_use]
pub fn debye_1<F: Float>(x: F) -> F {
    F::from_f64(debye_1_f64(x.to_f64()))
}

/// Third-order Debye function $D_3(x) = \frac{3}{x^3} \int_0^x \frac{t^3}{e^t - 1}\, dt$
/// for $x \ge 0$ (governing lattice heat capacity and thermal conductivity in
/// electro-thermal semiconductor models).
///
/// Returns `1` at $x = 0$, `0` at $x = +\infty$, and `NaN` for $x < 0$ or `NaN`.
/// Satisfies the large-$x$ asymptotic $D_3(x) \sim \frac{\pi^4}{5x^3}$.
#[inline]
#[must_use]
pub fn debye_3<F: Float>(x: F) -> F {
    F::from_f64(debye_3_f64(x.to_f64()))
}
