use broomstick_interval::{Interval, Split};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / (1_u64 << 53) as f64);
        lo + u * (hi - lo)
    }
}

fn split_contains(split: Split<f64>, value: f64) -> bool {
    match split {
        Split::Empty => false,
        Split::One(a) => a.contains(value),
        Split::Two(a, b) => a.contains(value) || b.contains(value),
    }
}

#[test]
fn interval_operations_enclose_sampled_real_outputs() {
    let mut rng = Rng(0x5566_7788_99AA_BBCC);

    for _ in 0..80 {
        let a0 = rng.range(-5.0, 5.0);
        let a1 = a0 + rng.range(0.0, 2.0);
        let b0 = rng.range(-5.0, 5.0);
        let b1 = b0 + rng.range(0.0, 2.0);

        let iv_a = Interval::from_bounds(a0, a1).unwrap();
        let iv_b = Interval::from_bounds(b0, b1).unwrap();

        let sum = iv_a + iv_b;
        let diff = iv_a - iv_b;
        let prod = iv_a * iv_b;
        let sq = iv_a.square();
        let hyp = iv_a.hypot(iv_b);
        let div_s = iv_a.div_split(iv_b);
        let pow3 = iv_a.powi(3).unwrap();
        let pow4 = iv_a.powi(4).unwrap();

        for k in 0..=4 {
            let t = f64::from(k) * 0.25;
            let x = a0 + t * (a1 - a0);
            let y = b0 + t * (b1 - b0);

            assert!(sum.contains(x + y));
            assert!(diff.contains(x - y));
            assert!(prod.contains(x * y));
            assert!(sq.contains(x * x));
            assert!(hyp.contains(x.hypot(y)));
            assert!(pow3.contains(x * x * x));
            assert!(pow4.contains((x * x) * (x * x)));

            if y != 0.0 {
                assert!(
                    split_contains(div_s, x / y),
                    "{x}/{y} not in {div_s:?} for {iv_a} / {iv_b}"
                );
            }
        }
    }
}

#[cfg(feature = "exact")]
#[test]
fn elementary_interval_functions_enclose_interior_samples() {
    let mut rng = Rng(0xCCBB_AA99_8877_6655);

    for _ in 0..12 {
        let a = rng.range(-4.0, 4.0);
        let b = a + rng.range(0.0, 1.5);
        let iv = Interval::from_bounds(a, b).unwrap();

        let iv_sin = iv.sin();
        let iv_cos = iv.cos();
        let iv_exp = iv.exp();
        let iv_atan = iv.atan();

        for k in 0..=4 {
            let x = a + f64::from(k) * 0.25 * (b - a);
            let pt = Interval::point(x).unwrap();

            assert!(pt.sin().is_subset_of(iv_sin), "sin({x}) not in {iv_sin}");
            assert!(pt.cos().is_subset_of(iv_cos), "cos({x}) not in {iv_cos}");
            assert!(pt.exp().is_subset_of(iv_exp), "exp({x}) not in {iv_exp}");
            assert!(
                pt.atan().is_subset_of(iv_atan),
                "atan({x}) not in {iv_atan}"
            );
        }

        // Positive domain for ln.
        let pa = rng.range(0.05, 5.0);
        let pb = pa + rng.range(0.0, 3.0);
        let piv = Interval::from_bounds(pa, pb).unwrap();
        let piv_ln = piv.ln().unwrap();

        for k in 0..=4 {
            let x = pa + f64::from(k) * 0.25 * (pb - pa);
            let pt = Interval::point(x).unwrap();

            assert!(
                pt.ln().unwrap().is_subset_of(piv_ln),
                "ln({x}) not in {piv_ln}"
            );
        }

        // Pole-free subinterval of (-pi/2, pi/2) for tan.
        let ta = rng.range(-1.3, 0.8);
        let tb = (ta + rng.range(0.0, 0.4)).min(1.3);
        let tiv = Interval::from_bounds(ta, tb).unwrap();
        let tiv_tan = tiv.tan().unwrap();

        for k in 0..=4 {
            let x = ta + f64::from(k) * 0.25 * (tb - ta);
            let pt = Interval::point(x).unwrap();

            assert!(
                pt.tan().unwrap().is_subset_of(tiv_tan),
                "tan({x}) not in {tiv_tan}"
            );
        }

        // Hyperbolic, exp2/log2/log10, powf, asin/acos, and atan2 isotonicity.
        let iv_sinh = iv.sinh();
        let iv_cosh = iv.cosh();
        let iv_tanh = iv.tanh();
        let iv_exp2 = iv.exp2();
        let piv_log2 = piv.log2().unwrap();
        let piv_log10 = piv.log10().unwrap();
        let piv_powf = piv.powf(iv).unwrap();

        for k in 0..=4 {
            let x = a + f64::from(k) * 0.25 * (b - a);
            let px = pa + f64::from(k) * 0.25 * (pb - pa);
            let pt = Interval::point(x).unwrap();
            let ppt = Interval::point(px).unwrap();

            assert!(pt.sinh().is_subset_of(iv_sinh));
            assert!(pt.cosh().is_subset_of(iv_cosh));
            assert!(pt.tanh().is_subset_of(iv_tanh));
            assert!(pt.exp2().is_subset_of(iv_exp2));
            assert!(ppt.log2().unwrap().is_subset_of(piv_log2));
            assert!(ppt.log10().unwrap().is_subset_of(piv_log10));
            assert!(ppt.powf(pt).unwrap().is_subset_of(piv_powf));
        }

        let ua = rng.range(-0.95, 0.5);
        let ub = (ua + rng.range(0.0, 0.45)).min(0.95);
        let uiv = Interval::from_bounds(ua, ub).unwrap();
        let uiv_asin = uiv.asin().unwrap();
        let uiv_acos = uiv.acos().unwrap();

        for k in 0..=4 {
            let x = ua + f64::from(k) * 0.25 * (ub - ua);
            let pt = Interval::point(x).unwrap();

            assert!(pt.asin().unwrap().is_subset_of(uiv_asin));
            assert!(pt.acos().unwrap().is_subset_of(uiv_acos));
        }

        let xa = rng.range(-3.0, 3.0);
        let xb = xa + rng.range(0.0, 2.0);
        let xiv = Interval::from_bounds(xa, xb).unwrap();
        let iv_atan2 = iv.atan2(xiv);

        for k in 0..=4 {
            let y = a + f64::from(k) * 0.25 * (b - a);
            let x = xa + f64::from(k) * 0.25 * (xb - xa);

            if x != 0.0 || y != 0.0 {
                let pt = Interval::point(y)
                    .unwrap()
                    .atan2(Interval::point(x).unwrap());

                assert!(
                    pt.is_subset_of(iv_atan2),
                    "atan2({y}, {x}) = {pt} not in {iv_atan2} for {iv}, {xiv}"
                );
            }
        }
    }

    // Domain errors on asin, acos, log2, log10, powf, and empty atan2([0,0], [0,0]).
    assert!(
        Interval::from_bounds(-1.5_f64, 0.5)
            .unwrap()
            .asin()
            .is_err()
    );
    assert!(Interval::from_bounds(0.5_f64, 1.5).unwrap().acos().is_err());
    assert!(
        Interval::from_bounds(-1.0_f64, 2.0)
            .unwrap()
            .log2()
            .is_err()
    );
    assert!(
        Interval::from_bounds(0.0_f64, 2.0)
            .unwrap()
            .log10()
            .is_err()
    );
    assert!(
        Interval::from_bounds(-1.0_f64, 2.0)
            .unwrap()
            .powf(Interval::ONE)
            .is_err()
    );
    assert!(Interval::<f64>::ZERO.atan2(Interval::ZERO).is_empty());
}
