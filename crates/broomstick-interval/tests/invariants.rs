//! Integration tests for interval containment, splitting, and batch error invariants.

use broomstick_interval::{
    BatchError, EnclosureError, Interval, Split, add_into, checked_div_into, gemm, mul_into,
    sub_into,
};
use broomstick_views::{MatrixView, MatrixViewMut, ShapeError};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1_u64 << 53) as f64)
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + self.unit() * (hi - lo)
    }
}

macro_rules! precision_invariants {
    (
        $module:ident,
        $f:ident,
        $bits:ty,
        $small_scale:expr,
        $large_scale:expr,
        $huge_val:expr,
        $tiny_val:expr,
        $below_half_pi:expr,
        $above_half_pi:expr,
        $frac_pi_2:expr,
        $pi:expr
    ) => {
        mod $module {
            use super::*;

            fn p(x: $f) -> Interval<$f> {
                Interval::point(x).unwrap()
            }

            fn iv(lo: $f, hi: $f) -> Interval<$f> {
                Interval::from_bounds(lo, hi).unwrap()
            }

            fn split_contains(split: Split<$f>, value: $f) -> bool {
                match split {
                    Split::Empty => false,
                    Split::One(a) => a.contains(value),
                    Split::Two(a, b) => a.contains(value) || b.contains(value),
                }
            }

            fn bit_pairs(slice: &[Interval<$f>]) -> Vec<Option<($bits, $bits)>> {
                slice
                    .iter()
                    .map(|x| x.bounds().map(|(a, b)| (a.to_bits(), b.to_bits())))
                    .collect()
            }

            #[cfg(feature = "exact")]
            fn ulp_distance(a: $f, b: $f) -> $bits {
                assert!(
                    a.is_finite() && b.is_finite(),
                    "expected finite endpoints, got {a} and {b}"
                );

                let sign_bit: $bits = 1 << (<$bits>::BITS - 1);
                let to_ordered = |x: $f| -> i128 {
                    let bits = x.to_bits();
                    let mag = i128::from(bits & !sign_bit);

                    if bits & sign_bit != 0 { -mag } else { mag }
                };

                to_ordered(a).abs_diff(to_ordered(b)) as $bits
            }

            #[cfg(feature = "exact")]
            fn assert_tight_point(actual: Interval<$f>, max_ulps: $bits, label: &str) {
                assert!(actual.is_bounded(), "{label}: expected bounded, got {actual}");

                let (lo, hi) = actual.bounds().unwrap();
                let span = ulp_distance(lo, hi);

                assert!(
                    span <= max_ulps,
                    "{label}: point enclosure too wide ({span} ULPs > {max_ulps}): {actual}"
                );
            }

            #[test]
            fn interval_operations_enclose_sampled_real_outputs_across_scales() {
                let mut rng = Rng(0x5566_7788_99AA_BBCC ^ u64::from(<$bits>::BITS));
                let scales: [($f, $f); 5] = [
                    (-5.0, 5.0),
                    (-1e-4, 1e-4),
                    (-$small_scale, $small_scale),
                    (-$large_scale, $large_scale),
                    (-100.0, 100.0),
                ];

                for (idx, &(s_lo, s_hi)) in scales.iter().enumerate() {
                    let span = (s_hi - s_lo) * 0.25;

                    for iter in 0..24 {
                        let a0 = rng.range(f64::from(s_lo), f64::from(s_hi)) as $f;
                        let a_width = if iter % 6 == 0 {
                            0.0
                        } else {
                            rng.range(0.0, f64::from(span)) as $f
                        };
                        let a1 = a0 + a_width;
                        let b0 = rng.range(f64::from(s_lo), f64::from(s_hi)) as $f;
                        let b1 = b0 + (rng.range(0.0, f64::from(span)) as $f);

                        if !a0.is_finite()
                            || !a1.is_finite()
                            || !b0.is_finite()
                            || !b1.is_finite()
                            || a0 > a1
                            || b0 > b1
                        {
                            continue;
                        }

                        let iv_a = iv(a0, a1);
                        let iv_b = iv(b0, b1);

                        let sum = iv_a + iv_b;
                        let diff = iv_a - iv_b;
                        let prod = iv_a * iv_b;
                        let sq = iv_a.square();
                        let hyp = iv_a.hypot(iv_b);
                        let div_s = iv_a.div_split(iv_b);
                        let pow3 = iv_a.powi(3).unwrap();
                        let pow4 = iv_a.powi(4).unwrap();

                        // Non-overflowing finite regimes must produce bounded enclosures.
                        if idx != 3 {
                            assert!(sum.is_bounded(), "sum unbounded for {iv_a} + {iv_b}");
                            assert!(diff.is_bounded(), "diff unbounded for {iv_a} - {iv_b}");
                            assert!(prod.is_bounded(), "prod unbounded for {iv_a} * {iv_b}");
                            assert!(sq.is_bounded(), "square unbounded for {iv_a}");
                            assert!(hyp.is_bounded(), "hypot unbounded for {iv_a}, {iv_b}");
                        }

                        for k in 0..=4 {
                            let t = (k as $f) * 0.25;
                            let x = a0 + t * (a1 - a0);
                            let y = b0 + t * (b1 - b0);

                            if (x + y).is_finite() {
                                assert!(sum.contains(x + y));
                            }

                            if (x - y).is_finite() {
                                assert!(diff.contains(x - y));
                            }

                            if (x * y).is_finite() {
                                assert!(prod.contains(x * y));
                            }

                            if (x * x).is_finite() {
                                assert!(sq.contains(x * x));
                            }

                            if x.hypot(y).is_finite() {
                                assert!(hyp.contains(x.hypot(y)));
                            }

                            let x3 = x * x * x;

                            if x3.is_finite() {
                                assert!(pow3.contains(x3));
                            }

                            let x4 = (x * x) * (x * x);

                            if x4.is_finite() {
                                assert!(pow4.contains(x4));
                            }

                            if y != 0.0 && (x / y).is_finite() {
                                assert!(
                                    split_contains(div_s, x / y),
                                    "{x}/{y} not in {div_s:?} for {iv_a} / {iv_b}"
                                );
                            }
                        }
                    }
                }
            }

            #[test]
            fn extreme_scales_subnormals_and_unbounded_rays() {
                let min_sub = <$f>::from_bits(1);
                let sub = iv(min_sub, <$f>::MIN_POSITIVE);
                let neg_sub = iv(-<$f>::MIN_POSITIVE, -min_sub);
                let huge = iv($huge_val, $huge_val * 2.0);
                let tiny = iv($tiny_val, $tiny_val * 2.0);

                // Subnormal arithmetic stays bounded and encloses endpoints.
                let sub_sum = sub + sub;

                assert!(sub_sum.is_bounded());
                assert!(sub_sum.contains(min_sub + min_sub));
                assert!(sub_sum.contains(<$f>::MIN_POSITIVE + <$f>::MIN_POSITIVE));

                let sub_sq = sub.square();

                assert!(sub_sq.is_bounded());
                assert!(sub_sq.contains(0.0));
                assert!(sub_sq.upper().unwrap() <= min_sub);

                let sub_neg = sub * neg_sub;

                assert!(sub_neg.is_bounded());
                assert!(sub_neg.lower().unwrap() >= -min_sub);
                assert!(sub_neg.upper().unwrap() <= 0.0);

                // Extreme scale cancellation-free hypot and multiplication.
                let huge_hyp = huge.hypot(huge);

                assert!(huge_hyp.is_bounded());
                assert!(huge_hyp.contains($huge_val.hypot($huge_val)));

                let tiny_hyp = tiny.hypot(tiny);

                assert!(tiny_hyp.is_bounded());
                assert!(tiny_hyp.contains($tiny_val.hypot($tiny_val)));

                // Unbounded rays stay tight (do not collapse to entire()).
                let pos_ray = iv(2.0, <$f>::INFINITY);
                let neg_ray = iv(<$f>::NEG_INFINITY, -3.0);

                assert_eq!(pos_ray + iv(3.0, <$f>::INFINITY), iv(5.0, <$f>::INFINITY));
                assert_eq!(pos_ray - neg_ray, iv(5.0, <$f>::INFINITY));
                assert_eq!(pos_ray * pos_ray, iv(4.0, <$f>::INFINITY));
                assert_eq!(neg_ray.square(), iv(9.0, <$f>::INFINITY));
                assert_eq!(pos_ray.sqrt().unwrap().upper(), Some(<$f>::INFINITY));
                assert!(pos_ray.sqrt().unwrap().lower().unwrap() > 1.4);

                let recip_ray = pos_ray.recip().unwrap();

                assert!(recip_ray.is_bounded());
                assert_eq!(recip_ray, iv(0.0, 0.5));

                assert_eq!(neg_ray.abs(), iv(3.0, <$f>::INFINITY));
                assert_eq!(neg_ray.mignitude(), Some(3.0));
                assert_eq!(neg_ray.magnitude(), Some(<$f>::INFINITY));
                assert_eq!(Interval::<$f>::entire().abs(), iv(0.0, <$f>::INFINITY));
                assert_eq!(Interval::<$f>::entire().square(), iv(0.0, <$f>::INFINITY));
            }

            #[test]
            fn batch_operations_preserve_destination_on_preflight_errors() {
                let sentinel = [
                    iv(11.0, 13.0),
                    iv(-7.0, -5.0),
                    iv(101.0, 103.0),
                    iv(-41.0, -37.0),
                ];
                let sentinel_bits = bit_pairs(&sentinel);

                let a3 = [p(1.0), p(2.0), p(3.0)];
                let a4 = [p(1.0), p(2.0), p(3.0), p(4.0)];
                let b4 = [p(2.0), p(4.0), p(8.0), p(16.0)];

                // add_into: left/right mismatch and left/output mismatch.
                let mut out = sentinel;

                assert_eq!(
                    add_into(&a3, &b4, &mut out),
                    Err(ShapeError::LengthMismatch {
                        expected: 3,
                        actual: 4,
                    })
                );
                assert_eq!(bit_pairs(&out), sentinel_bits);

                assert_eq!(
                    add_into(&a3, &a3, &mut out),
                    Err(ShapeError::LengthMismatch {
                        expected: 3,
                        actual: 4,
                    })
                );
                assert_eq!(bit_pairs(&out), sentinel_bits);

                // sub_into: left/right mismatch and left/output mismatch.
                assert_eq!(
                    sub_into(&a4, &a3, &mut out),
                    Err(ShapeError::LengthMismatch {
                        expected: 4,
                        actual: 3,
                    })
                );
                assert_eq!(bit_pairs(&out), sentinel_bits);

                assert_eq!(
                    sub_into(&a3, &a3, &mut out),
                    Err(ShapeError::LengthMismatch {
                        expected: 3,
                        actual: 4,
                    })
                );
                assert_eq!(bit_pairs(&out), sentinel_bits);

                // mul_into: left/right mismatch and left/output mismatch.
                assert_eq!(
                    mul_into(&a3, &b4, &mut out),
                    Err(ShapeError::LengthMismatch {
                        expected: 3,
                        actual: 4,
                    })
                );
                assert_eq!(bit_pairs(&out), sentinel_bits);

                assert_eq!(
                    mul_into(&a3, &a3, &mut out),
                    Err(ShapeError::LengthMismatch {
                        expected: 3,
                        actual: 4,
                    })
                );
                assert_eq!(bit_pairs(&out), sentinel_bits);

                // checked_div_into: shape errors and late domain error (valid prefix untouched).
                assert!(matches!(
                    checked_div_into(&a3, &b4, &mut out),
                    Err(BatchError::Shape(ShapeError::LengthMismatch {
                        expected: 3,
                        actual: 4,
                    }))
                ));
                assert_eq!(bit_pairs(&out), sentinel_bits);

                assert!(matches!(
                    checked_div_into(&a3, &a3, &mut out),
                    Err(BatchError::Shape(ShapeError::LengthMismatch {
                        expected: 3,
                        actual: 4,
                    }))
                ));
                assert_eq!(bit_pairs(&out), sentinel_bits);

                let bad_divisors = [p(2.0), p(4.0), iv(-1.0, 1.0), p(8.0)];

                assert_eq!(
                    checked_div_into(&a4, &bad_divisors, &mut out),
                    Err(BatchError::Element {
                        index: 2,
                        source: EnclosureError::DivisionByZero,
                    })
                );
                assert_eq!(bit_pairs(&out), sentinel_bits);

                // Empty numerator with zero divisor at index 0 skips to index 3 without writing.
                let with_empty = [Interval::empty(), p(2.0), p(3.0), p(4.0)];
                let divisors_skip = [Interval::ZERO, p(2.0), p(3.0), iv(0.0, 1.0)];

                assert_eq!(
                    checked_div_into(&with_empty, &divisors_skip, &mut out),
                    Err(BatchError::Element {
                        index: 3,
                        source: EnclosureError::DivisionByZero,
                    })
                );
                assert_eq!(bit_pairs(&out), sentinel_bits);

                // gemm: inner-dimension mismatch and output-shape mismatch leave output untouched.
                let lhs_2x2 = MatrixView::from_row_major(&a4, 2, 2).unwrap();
                let rhs_1x3 = MatrixView::from_row_major(&a3, 1, 3).unwrap();
                let rhs_2x2 = MatrixView::from_row_major(&b4, 2, 2).unwrap();

                assert_eq!(
                    gemm(
                        lhs_2x2,
                        rhs_1x3,
                        MatrixViewMut::from_row_major(&mut out, 2, 2).unwrap(),
                    ),
                    Err(ShapeError::LengthMismatch {
                        expected: 2,
                        actual: 1,
                    })
                );
                assert_eq!(bit_pairs(&out), sentinel_bits);

                assert_eq!(
                    gemm(
                        lhs_2x2,
                        rhs_2x2,
                        MatrixViewMut::from_row_major(&mut out, 1, 4).unwrap(),
                    ),
                    Err(ShapeError::ShapeMismatch {
                        expected: (2, 2),
                        actual: (1, 4),
                    })
                );
                assert_eq!(bit_pairs(&out), sentinel_bits);
            }

            #[cfg(feature = "exact")]
            #[test]
            fn elementary_interval_functions_enclose_samples_across_regimes() {
                let mut rng = Rng(0xCCBB_AA99_8877_6655 ^ u64::from(<$bits>::BITS));

                for iter in 0..24 {
                    let (a, b) = match iter % 4 {
                        0 => {
                            let a = rng.range(-4.0, 4.0) as $f;
                            (a, a + rng.range(0.0, 1.5) as $f)
                        }
                        1 => {
                            // Near-zero regime.
                            let a = rng.range(-1e-6, 1e-6) as $f;
                            (a, a + rng.range(0.0, 1e-6) as $f)
                        }
                        2 => {
                            // Point interval.
                            let a = rng.range(-10.0, 10.0) as $f;
                            (a, a)
                        }
                        _ => {
                            // Wide interval.
                            let a = rng.range(-20.0, 5.0) as $f;
                            (a, a + rng.range(2.0, 15.0) as $f)
                        }
                    };

                    let range = iv(a, b);
                    let iv_sin = range.sin();
                    let iv_cos = range.cos();
                    let iv_exp = range.exp();
                    let iv_exp2 = range.exp2();
                    let iv_atan = range.atan();
                    let iv_sinh = range.sinh();
                    let iv_cosh = range.cosh();
                    let iv_tanh = range.tanh();

                    // All of these finite inputs lie well below overflow; results must stay bounded.
                    assert!(iv_sin.is_bounded() && iv_cos.is_bounded());
                    assert!(iv_exp.is_bounded() && iv_exp2.is_bounded());
                    assert!(iv_atan.is_bounded());
                    assert!(iv_sinh.is_bounded() && iv_cosh.is_bounded() && iv_tanh.is_bounded());

                    if a == b {
                        assert_tight_point(iv_sin, 2, "sin point");
                        assert_tight_point(iv_cos, 2, "cos point");
                        assert_tight_point(iv_exp, 2, "exp point");
                        assert_tight_point(iv_exp2, 2, "exp2 point");
                        assert_tight_point(iv_atan, 2, "atan point");
                        assert_tight_point(iv_sinh, 2, "sinh point");
                        assert_tight_point(iv_cosh, 2, "cosh point");
                        assert_tight_point(iv_tanh, 2, "tanh point");
                    }

                    for k in 0..=4 {
                        let x = a + (k as $f) * 0.25 * (b - a);
                        let pt = p(x);

                        assert!(pt.sin().is_subset_of(iv_sin), "sin({x}) not in {iv_sin}");
                        assert!(pt.cos().is_subset_of(iv_cos), "cos({x}) not in {iv_cos}");
                        assert!(pt.exp().is_subset_of(iv_exp), "exp({x}) not in {iv_exp}");
                        assert!(
                            pt.exp2().is_subset_of(iv_exp2),
                            "exp2({x}) not in {iv_exp2}"
                        );
                        assert!(
                            pt.atan().is_subset_of(iv_atan),
                            "atan({x}) not in {iv_atan}"
                        );
                        assert!(pt.sinh().is_subset_of(iv_sinh));
                        assert!(pt.cosh().is_subset_of(iv_cosh));
                        assert!(pt.tanh().is_subset_of(iv_tanh));
                    }

                    // Positive domain for ln, log2, log10.
                    let pa = rng.range(0.05, 5.0) as $f;
                    let pb = pa + rng.range(0.0, 3.0) as $f;
                    let piv = iv(pa, pb);
                    let piv_ln = piv.ln().unwrap();
                    let piv_log2 = piv.log2().unwrap();
                    let piv_log10 = piv.log10().unwrap();

                    assert!(piv_ln.is_bounded() && piv_log2.is_bounded() && piv_log10.is_bounded());

                    for k in 0..=4 {
                        let x = pa + (k as $f) * 0.25 * (pb - pa);
                        let pt = p(x);

                        assert!(pt.ln().unwrap().is_subset_of(piv_ln));
                        assert!(pt.log2().unwrap().is_subset_of(piv_log2));
                        assert!(pt.log10().unwrap().is_subset_of(piv_log10));
                    }

                    // Unit domain for asin / acos.
                    let ua = rng.range(-0.98, 0.5) as $f;
                    let ub = (ua + rng.range(0.0, 0.45) as $f).min(0.98);
                    let uiv = iv(ua, ub);
                    let uiv_asin = uiv.asin().unwrap();
                    let uiv_acos = uiv.acos().unwrap();

                    assert!(uiv_asin.is_bounded() && uiv_acos.is_bounded());

                    for k in 0..=4 {
                        let x = ua + (k as $f) * 0.25 * (ub - ua);
                        let pt = p(x);

                        assert!(pt.asin().unwrap().is_subset_of(uiv_asin));
                        assert!(pt.acos().unwrap().is_subset_of(uiv_acos));
                    }
                }

                // Extreme finite scales and subnormals produce tight bounded enclosures.
                let min_sub = <$f>::from_bits(1);

                for x in [min_sub, $tiny_val, $huge_val, <$f>::MAX] {
                    let pt = p(x);

                    assert_tight_point(pt.sin(), 2, "extreme sin");
                    assert_tight_point(pt.cos(), 2, "extreme cos");
                    assert_tight_point(pt.atan(), 2, "extreme atan");
                    assert_tight_point(pt.tanh(), 2, "extreme tanh");
                    assert_tight_point(pt.ln().unwrap(), 2, "extreme ln");
                    assert_tight_point(pt.log2().unwrap(), 2, "extreme log2");
                    assert_tight_point(pt.log10().unwrap(), 2, "extreme log10");
                }

                for x in [-min_sub, min_sub, -$tiny_val, $tiny_val] {
                    let pt = p(x);

                    assert_tight_point(pt.exp(), 2, "tiny exp");
                    assert_tight_point(pt.exp2(), 2, "tiny exp2");
                    assert_tight_point(pt.sinh(), 2, "tiny sinh");
                    assert_tight_point(pt.cosh(), 2, "tiny cosh");
                    assert_tight_point(pt.asin().unwrap(), 2, "tiny asin");
                    assert_tight_point(pt.acos().unwrap(), 2, "tiny acos");
                }

                // Unbounded rays for elementary functions stay tight and sound.
                let pos_ray = iv(2.0, <$f>::INFINITY);
                let neg_ray = iv(<$f>::NEG_INFINITY, -2.0);
                let entire = Interval::<$f>::entire();

                assert_eq!(pos_ray.sin(), iv(-1.0, 1.0));
                assert_eq!(neg_ray.cos(), iv(-1.0, 1.0));
                assert_eq!(entire.sin(), iv(-1.0, 1.0));
                assert_eq!(entire.cos(), iv(-1.0, 1.0));

                let neg_exp = neg_ray.exp();

                assert!(neg_exp.is_bounded());
                assert_eq!(neg_exp.lower(), Some(0.0));
                assert!(neg_exp.upper().unwrap() < 0.2);

                assert_eq!(entire.exp(), iv(0.0, <$f>::INFINITY));
                assert_eq!(entire.exp2(), iv(0.0, <$f>::INFINITY));

                assert!(pos_ray.ln().unwrap().lower().unwrap() > 0.69);
                assert_eq!(pos_ray.ln().unwrap().upper(), Some(<$f>::INFINITY));
                assert!(pos_ray.log2().unwrap().lower().unwrap() == 1.0);
                assert_eq!(pos_ray.log2().unwrap().upper(), Some(<$f>::INFINITY));
                assert!(pos_ray.log10().unwrap().lower().unwrap() > 0.3);
                assert_eq!(pos_ray.log10().unwrap().upper(), Some(<$f>::INFINITY));

                let entire_atan = entire.atan();

                assert!(entire_atan.is_bounded());
                assert!(entire_atan.contains(-$frac_pi_2));
                assert!(entire_atan.contains($frac_pi_2));
                assert!(entire_atan.upper().unwrap() < 1.58);

                let pos_atan = pos_ray.atan();

                assert!(pos_atan.is_bounded());
                assert!(pos_atan.lower().unwrap() > 1.1);

                assert_eq!(entire.cosh(), iv(1.0, <$f>::INFINITY));
                assert!(neg_ray.cosh().lower().unwrap() > 3.7);
                assert_eq!(neg_ray.cosh().upper(), Some(<$f>::INFINITY));

                assert_eq!(entire.tanh(), iv(-1.0, 1.0));
                assert_eq!(iv(0.0, <$f>::INFINITY).tanh(), iv(0.0, 1.0));
                assert_eq!(iv(<$f>::NEG_INFINITY, 0.0).tanh(), iv(-1.0, 0.0));

                // Domain errors on out-of-domain intervals and rays.
                assert_eq!(iv(-1.5, 0.5).asin(), Err(EnclosureError::OutsideDomain));
                assert_eq!(iv(0.5, 1.5).acos(), Err(EnclosureError::OutsideDomain));
                assert_eq!(entire.asin(), Err(EnclosureError::OutsideDomain));
                assert_eq!(entire.acos(), Err(EnclosureError::OutsideDomain));
                assert_eq!(neg_ray.ln(), Err(EnclosureError::OutsideDomain));
                assert_eq!(iv(-1.0, 2.0).log2(), Err(EnclosureError::OutsideDomain));
                assert_eq!(iv(0.0, 2.0).log10(), Err(EnclosureError::OutsideDomain));
            }

            #[cfg(feature = "exact")]
            #[test]
            fn atan2_covers_all_quadrants_branch_cuts_and_rays() {
                // Strict quadrants must stay tightly inside their quadrant angle range.
                let quadrants = [
                    (iv(1.0, 3.0), iv(1.0, 4.0), 0.0 as $f, $frac_pi_2),
                    (iv(1.0, 3.0), iv(-4.0, -1.0), $frac_pi_2, $pi),
                    (iv(-3.0, -1.0), iv(-4.0, -1.0), -$pi, -$frac_pi_2),
                    (iv(-3.0, -1.0), iv(1.0, 4.0), -$frac_pi_2, 0.0),
                ];

                for (y_iv, x_iv, min_angle, max_angle) in quadrants {
                    let actual = y_iv.atan2(x_iv);
                    let (lo, hi) = actual.bounds().unwrap();

                    assert!(actual.is_bounded());
                    assert!(
                        lo >= min_angle - 1e-5 && hi <= max_angle + 1e-5,
                        "quadrant atan2({y_iv}, {x_iv}) = {actual} outside [{min_angle}, {max_angle}]"
                    );

                    let (y0, y1) = y_iv.bounds().unwrap();
                    let (x0, x1) = x_iv.bounds().unwrap();

                    for ky in 0..=4 {
                        for kx in 0..=4 {
                            let y = y0 + (ky as $f) * 0.25 * (y1 - y0);
                            let x = x0 + (kx as $f) * 0.25 * (x1 - x0);
                            let pt = p(y).atan2(p(x));

                            assert!(pt.is_subset_of(actual), "atan2({y}, {x}) not in {actual}");
                        }
                    }
                }

                // Boxes crossing axes away from the negative real cut stay strictly tighter than [-pi, pi].
                let pos_x_cross = iv(-1.0, 1.0).atan2(iv(1.0, 2.0));

                assert!(pos_x_cross.lower().unwrap() > -0.8 && pos_x_cross.upper().unwrap() < 0.8);

                let pos_y_cross = iv(1.0, 2.0).atan2(iv(-1.0, 1.0));

                assert!(pos_y_cross.lower().unwrap() > 0.7 && pos_y_cross.upper().unwrap() < 2.4);

                let neg_y_cross = iv(-2.0, -1.0).atan2(iv(-1.0, 1.0));

                assert!(neg_y_cross.lower().unwrap() > -2.4 && neg_y_cross.upper().unwrap() < -0.7);

                // Negative real axis touched from above (y >= 0) stays in (0, pi].
                let above_cut = iv(0.0, 1.0).atan2(iv(-2.0, -1.0));

                assert!(above_cut.lower().unwrap() > 2.3);
                assert!(above_cut.contains($pi));

                // Pure negative real axis encloses pi tightly.
                assert_tight_point(Interval::<$f>::ZERO.atan2(iv(-2.0, -1.0)), 2, "atan2(0, -x)");

                // Crossing the negative real branch cut encloses [-pi, pi].
                let cut_cross = iv(-1e-6, 1e-6).atan2(iv(-2.0, -1.0));

                assert!(cut_cross.contains(-$pi));
                assert!(cut_cross.contains($pi));
                assert!(p(1e-6).atan2(p(-1.5)).is_subset_of(cut_cross));
                assert!(p(-1e-6).atan2(p(-1.5)).is_subset_of(cut_cross));

                let touch_below = iv(-1.0, 0.0).atan2(iv(-2.0, -1.0));

                assert!(p(0.0).atan2(p(-1.0)).is_subset_of(touch_below));
                assert!(p(-0.5).atan2(p(-1.5)).is_subset_of(touch_below));

                // Origin singleton is empty; box containing origin encloses [-pi, pi].
                assert!(Interval::<$f>::ZERO.atan2(Interval::ZERO).is_empty());

                let origin_box = iv(-1.0, 1.0).atan2(iv(-1.0, 1.0));

                assert!(origin_box.contains(-$pi) && origin_box.contains($pi));

                // Unbounded rays in each quadrant and half-plane.
                let q1_ray = iv(1.0, <$f>::INFINITY).atan2(iv(1.0, <$f>::INFINITY));

                assert!(q1_ray.is_bounded());
                assert_eq!(q1_ray.lower(), Some(0.0));
                assert!(q1_ray.contains($frac_pi_2));
                assert!(q1_ray.upper().unwrap() < 1.58);

                let q2_ray = iv(1.0, <$f>::INFINITY).atan2(iv(<$f>::NEG_INFINITY, -1.0));

                assert!(q2_ray.is_bounded());
                assert!(q2_ray.lower().unwrap() > 1.56 && q2_ray.contains($pi));

                let q3_ray = iv(<$f>::NEG_INFINITY, -1.0).atan2(iv(<$f>::NEG_INFINITY, -1.0));

                assert!(q3_ray.is_bounded());
                assert!(q3_ray.contains(-$pi) && q3_ray.upper().unwrap() < -1.56);

                let q4_ray = iv(<$f>::NEG_INFINITY, -1.0).atan2(iv(1.0, <$f>::INFINITY));

                assert!(q4_ray.is_bounded());
                assert!(q4_ray.lower().unwrap() > -1.58 && q4_ray.upper() == Some(0.0));

                let upper_half = iv(1.0, <$f>::INFINITY).atan2(Interval::entire());

                assert!(upper_half.is_bounded());
                assert_eq!(upper_half.lower(), Some(0.0));
                assert!(upper_half.contains($pi));

                // Extreme scale ratios.
                let min_sub = <$f>::from_bits(1);

                assert_tight_point(p(min_sub).atan2(p($huge_val)), 2, "tiny/huge atan2");
                assert_tight_point(p($huge_val).atan2(p(-min_sub)), 2, "huge/-tiny atan2");
                assert_tight_point(p(-min_sub).atan2(p(-min_sub)), 2, "-sub/-sub atan2");
            }

            #[cfg(feature = "exact")]
            #[test]
            fn powf_covers_negative_fractional_extreme_and_ray_exponents() {
                let cases = [
                    (iv(2.0, 4.0), iv(-3.5, -0.5)),
                    (iv(0.25, 0.75), iv(-2.5, -0.25)),
                    (iv(0.5, 3.0), iv(0.25, 0.75)),
                    (iv(0.5, 4.0), iv(-1.5, 2.5)),
                    (iv(2.0, 2.0), iv(-0.5, -0.5)),
                    (iv(3.0, 5.0), iv(0.333_333_34, 0.666_666_7)),
                    (iv($tiny_val, $tiny_val * 4.0), iv(0.1, 0.2)),
                    (iv($huge_val, $huge_val * 2.0), iv(-0.1, 0.1)),
                ];

                for (base, exp) in cases {
                    let actual = base.powf(exp).unwrap();

                    assert!(
                        actual.is_bounded(),
                        "powf({base}, {exp}) expected bounded, got {actual}"
                    );
                    assert!(actual.lower().unwrap() >= 0.0);

                    let (a0, a1) = base.bounds().unwrap();
                    let (e0, e1) = exp.bounds().unwrap();

                    for ka in 0..=4 {
                        for ke in 0..=4 {
                            let x = a0 + (ka as $f) * 0.25 * (a1 - a0);
                            let y = e0 + (ke as $f) * 0.25 * (e1 - e0);
                            let pt = p(x).powf(p(y)).unwrap();

                            assert!(
                                pt.is_subset_of(actual),
                                "powf({x}, {y}) = {pt} not in {actual} for {base}^{exp}"
                            );
                        }
                    }
                }

                // Point tightness including subnormal exponents and exact unit cases.
                let min_sub = <$f>::from_bits(1);

                assert_eq!(iv(0.25, 8.0).powf(Interval::ZERO), Ok(Interval::ONE));
                assert_eq!(Interval::<$f>::ONE.powf(Interval::entire()), Ok(Interval::ONE));
                assert_eq!(
                    iv(2.0, <$f>::INFINITY).powf(Interval::ZERO),
                    Ok(Interval::ONE)
                );
                assert_tight_point(p(2.0).powf(p(min_sub)).unwrap(), 2, "2^min_sub");
                assert_tight_point(p(0.5).powf(p(-min_sub)).unwrap(), 2, "0.5^-min_sub");
                assert_tight_point(p(3.0).powf(p(-1.5)).unwrap(), 2, "3^-1.5");

                // Unbounded ray powf stays tight.
                let decaying = iv(2.0, <$f>::INFINITY).powf(iv(-2.0, -1.0)).unwrap();

                assert!(decaying.is_bounded());
                assert_eq!(decaying.lower(), Some(0.0));
                assert!(decaying.upper().unwrap() <= 0.51);
                assert!(p(100.0).powf(p(-1.5)).unwrap().is_subset_of(decaying));

                let growing = iv(2.0, <$f>::INFINITY).powf(iv(1.0, 2.0)).unwrap();

                assert_eq!(growing.upper(), Some(<$f>::INFINITY));
                assert!(growing.lower().unwrap() >= 1.99);

                // Domain errors and empty propagation.
                assert_eq!(
                    iv(0.0, 2.0).powf(Interval::ONE),
                    Err(EnclosureError::OutsideDomain)
                );
                assert_eq!(
                    iv(-1.0, 2.0).powf(Interval::ONE),
                    Err(EnclosureError::OutsideDomain)
                );
                assert_eq!(
                    iv(-1.0, 2.0).powf(Interval::empty()),
                    Ok(Interval::empty())
                );
                assert_eq!(
                    Interval::<$f>::empty().powf(Interval::entire()),
                    Ok(Interval::empty())
                );
            }

            #[cfg(feature = "exact")]
            #[test]
            fn tan_handles_pole_approaches_and_rejects_pole_crossings() {
                let min_sub = <$f>::from_bits(1);
                let below_pole: $f = $below_half_pi;
                let above_pole: $f = $above_half_pi;

                // Approaching +pi/2 from below and above on separate pole-free intervals.
                let near_below = iv(below_pole - 1e-4, below_pole);
                let tan_below = near_below.tan().unwrap();

                assert!(tan_below.is_bounded());
                assert!(tan_below.lower().unwrap() > 9_000.0);

                for k in 0..=4 {
                    let x = (below_pole - 1e-4) + (k as $f) * 0.25 * 1e-4;
                    assert!(p(x).tan().unwrap().is_subset_of(tan_below));
                }

                let near_above = iv(above_pole, above_pole + 1e-4);
                let tan_above = near_above.tan().unwrap();

                assert!(tan_above.is_bounded());
                assert!(tan_above.upper().unwrap() < -9_000.0);

                for k in 0..=4 {
                    let x = above_pole + (k as $f) * 0.25 * 1e-4;
                    assert!(p(x).tan().unwrap().is_subset_of(tan_above));
                }

                // Approaching -pi/2 from above and below, plus high branches.
                let neg_above = iv(-below_pole, -below_pole + 1e-4).tan().unwrap();

                assert!(neg_above.is_bounded() && neg_above.upper().unwrap() < -9_000.0);

                let neg_below = iv(-above_pole - 1e-4, -above_pole).tan().unwrap();

                assert!(neg_below.is_bounded() && neg_below.lower().unwrap() > 9_000.0);

                let high_branch = iv(100.0 * $pi + 0.25, 100.0 * $pi + 0.75);
                let tan_high = high_branch.tan().unwrap();

                assert!(tan_high.is_bounded());
                assert!(p(100.0 * $pi + 0.5).tan().unwrap().is_subset_of(tan_high));

                // Subnormal tan is tight around zero.
                assert_tight_point(p(min_sub).tan().unwrap(), 1, "tan(min_sub)");
                assert_tight_point(p(-min_sub).tan().unwrap(), 1, "tan(-min_sub)");

                let sub_span = iv(-min_sub, min_sub).tan().unwrap();

                assert!(sub_span.is_bounded());
                assert!(sub_span.lower().unwrap() >= -2.0 * min_sub);
                assert!(sub_span.upper().unwrap() <= 2.0 * min_sub);

                // Pole-crossing and unbounded intervals must be rejected.
                assert_eq!(
                    iv(below_pole, above_pole).tan(),
                    Err(EnclosureError::OutsideDomain)
                );
                assert_eq!(
                    iv(-above_pole, -below_pole).tan(),
                    Err(EnclosureError::OutsideDomain)
                );
                assert_eq!(
                    iv(4.7, 4.8).tan(),
                    Err(EnclosureError::OutsideDomain)
                );
                assert_eq!(
                    iv(0.0, 3.2).tan(),
                    Err(EnclosureError::OutsideDomain)
                );
                assert_eq!(
                    iv(0.0, <$f>::INFINITY).tan(),
                    Err(EnclosureError::OutsideDomain)
                );
                assert_eq!(
                    Interval::<$f>::entire().tan(),
                    Err(EnclosureError::OutsideDomain)
                );
            }

            #[test]
            fn bisect_and_contains_zero_satisfy_partition_invariants() {
                assert!(Interval::<$f>::ZERO.contains_zero());
                assert!(iv(-1.0, 1.0).contains_zero());
                assert!(iv(-1.0, 0.0).contains_zero());
                assert!(iv(0.0, 1.0).contains_zero());
                assert!(!iv(1.0, 2.0).contains_zero());
                assert!(!iv(-2.0, -1.0).contains_zero());
                assert!(!Interval::<$f>::empty().contains_zero());
                assert!(Interval::<$f>::entire().contains_zero());

                // Empty, unbounded, point, and adjacent floats cannot bisect further.
                assert!(Interval::<$f>::empty().bisect().is_none());
                assert!(Interval::<$f>::entire().bisect().is_none());
                assert!(iv(0.0, <$f>::INFINITY).bisect().is_none());
                assert!(p(1.0).bisect().is_none());

                let one = 1.0 as $f;
                let next = <$f>::from_bits(one.to_bits() + 1);

                assert!(iv(one, next).bisect().is_none());

                // Bounded non-adjacent intervals split cleanly with hull == original.
                for box_iv in [
                    iv(-1.0, 1.0),
                    iv(1.0, 4.0),
                    iv(-<$f>::MAX, <$f>::MAX),
                    iv(-1e-20 as $f, 1e-20 as $f),
                ] {
                    let (left, right) = box_iv.bisect().expect("expected valid split");

                    assert_eq!(left.hull(right), box_iv);
                    assert_eq!(left.upper(), right.lower());
                    assert!(left.upper().unwrap() < box_iv.upper().unwrap());
                    assert!(right.lower().unwrap() > box_iv.lower().unwrap());
                }
            }

            #[cfg(feature = "exact")]
            #[test]
            fn bs03_transcendentals_enclose_reference_values_and_reject_out_of_domain() {
                let min_sub = <$f>::from_bits(1);

                // exp_m1: exact at 0, tight near 0 (including subnormals), and large negative.
                assert_eq!(p(0.0).exp_m1(), p(0.0));
                assert_tight_point(p(min_sub).exp_m1(), 1, "exp_m1(min_sub)");
                assert_tight_point(p(-min_sub).exp_m1(), 1, "exp_m1(-min_sub)");
                assert_tight_point(p(1e-6 as $f).exp_m1(), 1, "exp_m1(1e-6)");
                assert_tight_point(p(-1e-6 as $f).exp_m1(), 1, "exp_m1(-1e-6)");
                assert_tight_point(p(0.25).exp_m1(), 1, "exp_m1(0.25)");
                assert_tight_point(p(1.5).exp_m1(), 1, "exp_m1(1.5)");
                assert_tight_point(p(-100.0).exp_m1(), 1, "exp_m1(-100)");
                assert!(p(-100.0).exp_m1().lower().unwrap() == -1.0);
                assert!(p(0.25).exp_m1().contains((0.25 as $f).exp_m1()));
                assert!(p(-0.25).exp_m1().contains((-0.25 as $f).exp_m1()));

                // ln_1p: exact at 0, tight near 0, rejects <= -1.
                assert_eq!(p(0.0).ln_1p().unwrap(), p(0.0));
                assert_tight_point(p(min_sub).ln_1p().unwrap(), 1, "ln_1p(min_sub)");
                assert_tight_point(p(-min_sub).ln_1p().unwrap(), 1, "ln_1p(-min_sub)");
                assert_tight_point(p(1e-6 as $f).ln_1p().unwrap(), 1, "ln_1p(1e-6)");
                assert_tight_point(p(-0.5).ln_1p().unwrap(), 1, "ln_1p(-0.5)");
                assert_tight_point(p(2.5).ln_1p().unwrap(), 1, "ln_1p(2.5)");
                assert!(p(0.25).ln_1p().unwrap().contains((0.25 as $f).ln_1p()));
                assert_eq!(iv(-1.0, 0.5).ln_1p(), Err(EnclosureError::OutsideDomain));
                assert_eq!(iv(-2.0, -1.5).ln_1p(), Err(EnclosureError::OutsideDomain));

                // cbrt: exact on perfect cubes (positive and negative) and tight elsewhere.
                assert_eq!(p(0.0).cbrt(), p(0.0));
                assert_eq!(p(8.0).cbrt(), p(2.0));
                assert_eq!(p(-27.0).cbrt(), p(-3.0));
                assert_eq!(p(0.125).cbrt(), p(0.5));
                assert_tight_point(p(2.0).cbrt(), 1, "cbrt(2)");
                assert_tight_point(p(-10.0).cbrt(), 1, "cbrt(-10)");
                assert_tight_point(p(min_sub).cbrt(), 1, "cbrt(min_sub)");
                assert_tight_point(p(<$f>::MAX).cbrt(), 1, "cbrt(MAX)");
                assert!(p(2.0).cbrt().contains((2.0 as $f).cbrt()));

                // asinh: odd, tight near 0 and at MAX.
                assert_eq!(p(0.0).asinh(), p(0.0));
                assert_tight_point(p(min_sub).asinh(), 1, "asinh(min_sub)");
                assert_tight_point(p(1.0).asinh(), 1, "asinh(1)");
                assert_tight_point(p(-3.5).asinh(), 1, "asinh(-3.5)");
                assert_tight_point(p(<$f>::MAX).asinh(), 1, "asinh(MAX)");
                assert!(p(1.5).asinh().contains((1.5 as $f).asinh()));
                assert!(p(-1.5).asinh().contains((-1.5 as $f).asinh()));

                // acosh: exact at 1, tight on [1, MAX], rejects < 1.
                assert_eq!(p(1.0).acosh().unwrap(), p(0.0));
                assert_tight_point(p(2.0).acosh().unwrap(), 1, "acosh(2)");
                assert_tight_point(p(100.0).acosh().unwrap(), 1, "acosh(100)");
                assert_tight_point(p(<$f>::MAX).acosh().unwrap(), 1, "acosh(MAX)");
                assert!(p(2.0).acosh().unwrap().contains((2.0 as $f).acosh()));
                assert_eq!(iv(0.5, 2.0).acosh(), Err(EnclosureError::OutsideDomain));

                // atanh: odd, exact at 0, tight on (-1, 1), rejects poles at ±1.
                assert_eq!(p(0.0).atanh().unwrap(), p(0.0));
                assert_tight_point(p(min_sub).atanh().unwrap(), 1, "atanh(min_sub)");
                assert_tight_point(p(0.5).atanh().unwrap(), 1, "atanh(0.5)");
                assert_tight_point(p(-0.75).atanh().unwrap(), 1, "atanh(-0.75)");
                assert!(p(0.5).atanh().unwrap().contains((0.5 as $f).atanh()));
                assert_eq!(iv(-1.0, 0.5).atanh(), Err(EnclosureError::OutsideDomain));
                assert_eq!(iv(-0.5, 1.0).atanh(), Err(EnclosureError::OutsideDomain));

                // Inverse-function round-trips enclose the original point.
                let x = p(0.625);
                assert!(x.exp_m1().ln_1p().unwrap().contains(0.625));
                assert!(x.sinh().asinh().contains(0.625));
                assert!(p(2.0).cosh().acosh().unwrap().contains(2.0));
                assert!(x.tanh().atanh().unwrap().contains(0.625));
            }
        }
    };
}

precision_invariants!(
    single,
    f32,
    u32,
    1e-30_f32,
    1e16_f32,
    1e35_f32,
    1e-35_f32,
    f32::from_bits(std::f32::consts::FRAC_PI_2.to_bits() - 1),
    std::f32::consts::FRAC_PI_2,
    std::f32::consts::FRAC_PI_2,
    std::f32::consts::PI
);
precision_invariants!(
    double,
    f64,
    u64,
    1e-120_f64,
    1e120_f64,
    1e200_f64,
    1e-200_f64,
    std::f64::consts::FRAC_PI_2,
    f64::from_bits(std::f64::consts::FRAC_PI_2.to_bits() + 1),
    std::f64::consts::FRAC_PI_2,
    std::f64::consts::PI
);
