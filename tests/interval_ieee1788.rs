//! IEEE 1788.1 (ITF1788) conformance vectors, 100-digit exact enclosure
//! verification, and active 4-rounding-mode hardware soundness suite.

use broomstick::interval::{
    EnclosureError, Interval, Split, TaylorModel, add_into, checked_div_into, dot, gemm, mul_into,
    sub_into, sum,
};
use broomstick::views::{MatrixView, MatrixViewMut, VectorView};

const INTERVAL_ORACLE: &str = include_str!("oracles/interval_exact.tsv");

fn iv(lo: f64, hi: f64) -> Interval<f64> {
    Interval::from_bounds(lo, hi).unwrap()
}

fn pt(x: f64) -> Interval<f64> {
    Interval::point(x).unwrap()
}

fn eval_oracle_op(func: &str, a: f64, b: f64) -> Interval<f64> {
    let x = pt(a);
    let y = pt(b);

    match func {
        "add" => x + y,
        "sub" => x - y,
        "mul" => x * y,
        "div" => x.checked_div(y).unwrap(),
        "sqrt" => x.sqrt().unwrap(),
        "cbrt" => x.cbrt(),
        "hypot" => x.hypot(y),
        "sin" => x.sin(),
        "cos" => x.cos(),
        "tan" => x.tan().unwrap(),
        "asin" => x.asin().unwrap(),
        "acos" => x.acos().unwrap(),
        "atan" => x.atan(),
        "atan2" => x.atan2(y),
        "sinh" => x.sinh(),
        "cosh" => x.cosh(),
        "tanh" => x.tanh(),
        "asinh" => x.asinh(),
        "acosh" => x.acosh().unwrap(),
        "atanh" => x.atanh().unwrap(),
        "exp" => x.exp(),
        "exp_m1" => x.exp_m1(),
        "exp2" => x.exp2(),
        "ln" => x.ln().unwrap(),
        "ln_1p" => x.ln_1p().unwrap(),
        "log2" => x.log2().unwrap(),
        "log10" => x.log10().unwrap(),
        "powf" => x.powf(y).unwrap(),
        other => panic!("unknown interval oracle op: {other}"),
    }
}

fn verify_all_oracle_enclosures(mode_label: &str) {
    let mut checked = 0_usize;

    for line in INTERVAL_ORACLE.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let parts: Vec<&str> = line.split('\t').collect();
        assert_eq!(parts.len(), 6, "malformed interval oracle row: {line}");

        let func = parts[0];
        let a = f64::from_bits(u64::from_str_radix(parts[2], 16).unwrap());
        let b = f64::from_bits(u64::from_str_radix(parts[3], 16).unwrap());
        let exact_down = f64::from_bits(u64::from_str_radix(parts[4], 16).unwrap());
        let exact_up = f64::from_bits(u64::from_str_radix(parts[5], 16).unwrap());

        let got = eval_oracle_op(func, a, b);
        let (lo, hi) = got
            .bounds()
            .unwrap_or_else(|| panic!("[{mode_label}] {func}({a:e}, {b:e}) returned empty"));

        assert!(
            lo <= exact_down && hi >= exact_up,
            "[{mode_label}] {func}({a:e}, {b:e}) unsound enclosure: got [{lo:e} ({:#018x}), {hi:e} ({:#018x})], exact truth requires <= {exact_down:e} ({:#018x}) and >= {exact_up:e} ({:#018x})",
            lo.to_bits(),
            hi.to_bits(),
            exact_down.to_bits(),
            exact_up.to_bits()
        );

        checked += 1;
    }

    assert!(
        checked >= 180,
        "expected >= 180 interval oracle vectors, got {checked}"
    );
}

#[test]
fn itf1788_standard_arithmetic_and_set_vectors() {
    let empty = Interval::<f64>::empty();
    let entire = Interval::<f64>::entire();

    // Empty propagation.
    assert!((empty + pt(1.0)).is_empty());
    assert!((pt(1.0) - empty).is_empty());
    assert!((empty * entire).is_empty());
    assert!(empty.checked_div(pt(0.0)).unwrap().is_empty());
    assert_eq!(empty.div_split(pt(0.0)), Split::Empty);
    assert!(empty.square().is_empty());
    assert!(empty.sqrt().unwrap().is_empty());
    assert!(empty.abs().is_empty());
    assert!(empty.min(pt(1.0)).is_empty());
    assert!(empty.max(pt(1.0)).is_empty());
    assert!(empty.intersection(entire).is_empty());
    assert_eq!(empty.hull(iv(1.0, 2.0)), iv(1.0, 2.0));
    assert!(empty.bisect().is_none());

    // Exact arithmetic vectors.
    assert_eq!(iv(1.0, 2.0) + iv(3.0, 4.0), iv(4.0, 6.0));
    assert_eq!(iv(1.0, 2.0) - iv(3.0, 4.0), iv(-3.0, -1.0));
    assert_eq!(iv(-2.0, 3.0) * iv(-4.0, 5.0), iv(-12.0, 15.0));
    assert_eq!(
        iv(2.0, 6.0).checked_div(iv(1.0, 2.0)).unwrap(),
        iv(1.0, 6.0)
    );
    assert_eq!(
        iv(1.0, 2.0).checked_div(iv(-1.0, 1.0)),
        Err(EnclosureError::DivisionByZero)
    );

    // IEEE 1788.1 extended division (mulRevToPair / div_split).
    assert_eq!(
        iv(1.0, 2.0).div_split(iv(-2.0, 4.0)),
        Split::Two(iv(f64::NEG_INFINITY, -0.5), iv(0.25, f64::INFINITY))
    );
    assert_eq!(
        iv(-2.0, -1.0).div_split(iv(-2.0, 4.0)),
        Split::Two(iv(f64::NEG_INFINITY, -0.25), iv(0.5, f64::INFINITY))
    );
    assert_eq!(
        iv(1.0, 2.0).div_split(iv(0.0, 4.0)),
        Split::One(iv(0.25, f64::INFINITY))
    );
    assert_eq!(
        iv(1.0, 2.0).div_split(iv(-2.0, 0.0)),
        Split::One(iv(f64::NEG_INFINITY, -0.5))
    );
    assert_eq!(iv(-1.0, 1.0).div_split(iv(-2.0, 4.0)), Split::One(entire));
    assert_eq!(iv(0.0, 0.0).div_split(pt(0.0)), Split::One(entire));
    assert_eq!(iv(1.0, 2.0).div_split(pt(0.0)), Split::Empty);

    // Square vs self-multiplication tightness across zero.
    let s = iv(-2.0, 3.0);
    assert_eq!(s.square(), iv(0.0, 9.0));
    assert_eq!(s * s, iv(-6.0, 9.0));

    // powi across even/odd positive/negative exponents.
    assert_eq!(iv(-2.0, 3.0).powi(0).unwrap(), Interval::ONE);
    assert_eq!(iv(-2.0, 3.0).powi(2).unwrap(), iv(0.0, 9.0));
    assert_eq!(iv(-2.0, 3.0).powi(3).unwrap(), iv(-8.0, 27.0));
    assert_eq!(iv(2.0, 4.0).powi(-2).unwrap(), iv(0.0625, 0.25));
    assert_eq!(iv(-1.0, 1.0).powi(-1), Err(EnclosureError::DivisionByZero));

    // Order, abs, mignitude, magnitude, intersection, hull, bisect.
    assert_eq!(iv(-3.0, 2.0).abs(), iv(0.0, 3.0));
    assert_eq!(iv(-3.0, -1.0).mignitude(), Some(1.0));
    assert_eq!(iv(-3.0, 2.0).mignitude(), Some(0.0));
    assert_eq!(iv(-3.0, 2.0).magnitude(), Some(3.0));
    assert!(iv(-1.0, 1.0).contains_zero());
    assert!(!iv(1.0, 2.0).contains_zero());
    assert_eq!(iv(1.0, 5.0).intersection(iv(3.0, 7.0)), iv(3.0, 5.0));
    assert!(iv(1.0, 2.0).intersection(iv(3.0, 4.0)).is_empty());
    assert_eq!(iv(1.0, 2.0).min(iv(0.0, 3.0)), iv(0.0, 2.0));
    assert_eq!(iv(1.0, 2.0).max(iv(0.0, 3.0)), iv(1.0, 3.0));

    let (left, right) = iv(1.0, 5.0).bisect().unwrap();
    assert_eq!(left, iv(1.0, 3.0));
    assert_eq!(right, iv(3.0, 5.0));
    assert!(pt(1.0).bisect().is_none());
    assert!(iv(1.0, 1.0_f64.next_up()).bisect().is_none());
}

#[test]
fn itf1788_elementary_domain_and_monotonicity_vectors() {
    // Domain rejections.
    assert_eq!(iv(-1.0, 1.0).sqrt(), Err(EnclosureError::OutsideDomain));
    assert_eq!(iv(-1.0, 1.0).ln(), Err(EnclosureError::OutsideDomain));
    assert_eq!(iv(-1.0, 0.5).ln_1p(), Err(EnclosureError::OutsideDomain));
    assert_eq!(iv(0.0, 2.0).log2(), Err(EnclosureError::OutsideDomain));
    assert_eq!(iv(0.0, 2.0).log10(), Err(EnclosureError::OutsideDomain));
    assert_eq!(iv(-1.5, 0.5).asin(), Err(EnclosureError::OutsideDomain));
    assert_eq!(iv(-0.5, 1.5).acos(), Err(EnclosureError::OutsideDomain));
    assert_eq!(iv(0.5, 2.0).acosh(), Err(EnclosureError::OutsideDomain));
    assert_eq!(iv(-1.0, 0.5).atanh(), Err(EnclosureError::OutsideDomain));
    assert_eq!(iv(0.0, 2.0).tan(), Err(EnclosureError::OutsideDomain));
    assert_eq!(
        iv(-1.0, 2.0).powf(iv(0.5, 1.5)),
        Err(EnclosureError::OutsideDomain)
    );

    // Wide intervals with interior extrema must enclose the true extrema.
    let s = iv(0.0, 4.0).sin();
    assert!(s.contains(1.0) && s.contains(4.0_f64.sin()));

    let c = iv(2.0, 4.0).cos();
    assert!(c.contains(-1.0) && c.contains(2.0_f64.cos()) && c.contains(4.0_f64.cos()));

    let ch = iv(-2.0, 3.0).cosh();
    assert_eq!(ch.lower(), Some(1.0));
    assert!(ch.upper().unwrap() >= 3.0_f64.cosh());

    // atan2 crossing the negative real axis encloses [-π, π].
    let cut = iv(-1.0, 1.0).atan2(iv(-2.0, -1.0));
    assert!(cut.lower().unwrap() <= -core::f64::consts::PI);
    assert!(cut.upper().unwrap() >= core::f64::consts::PI);
}

#[test]
fn oracle_exact_enclosures_under_default_rounding() {
    verify_all_oracle_enclosures("default");
}

#[cfg(target_arch = "aarch64")]
mod hw_rounding {
    use core::arch::asm;

    pub(super) const MODES: [(&str, u64); 5] = [
        ("RNE", 0 << 22),
        ("RTP (+inf)", 1 << 22),
        ("RTN (-inf)", 2 << 22),
        ("RTZ (0)", 3 << 22),
        ("RTN + FTZ", (2 << 22) | (1 << 24)),
    ];

    pub(super) fn read_control() -> u64 {
        let v: u64;

        // SAFETY: reads this thread's FPCR register.
        unsafe {
            asm!("mrs {v}, fpcr", v = out(reg) v, options(nostack, preserves_flags));
        }

        v
    }

    pub(super) fn write_control(v: u64) {
        // SAFETY: sets this thread's FPCR rounding/FTZ bits with masked traps.
        unsafe {
            asm!("msr fpcr, {v}", v = in(reg) v, options(nostack, preserves_flags));
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod hw_rounding {
    use core::arch::asm;

    const MASK_ALL: u32 = 0x1F80;

    #[allow(clippy::identity_op)]
    pub(super) const MODES: [(&str, u32); 5] = [
        ("RNE", MASK_ALL | (0 << 13)),
        ("RTN (-inf)", MASK_ALL | (1 << 13)),
        ("RTP (+inf)", MASK_ALL | (2 << 13)),
        ("RTZ (0)", MASK_ALL | (3 << 13)),
        (
            "RTN + FTZ + DAZ",
            MASK_ALL | (1 << 13) | (1 << 15) | (1 << 6),
        ),
    ];

    pub(super) fn read_control() -> u32 {
        let mut v: u32 = 0;

        // SAFETY: reads this thread's MXCSR register.
        unsafe {
            asm!("stmxcsr [{p}]", p = in(reg) &mut v, options(nostack, preserves_flags));
        }

        v
    }

    pub(super) fn write_control(v: u32) {
        // SAFETY: updates this thread's MXCSR control bits.
        unsafe {
            asm!("ldmxcsr [{p}]", p = in(reg) &v, options(nostack, preserves_flags));
        }
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[test]
fn four_rounding_mode_hardware_soundness_and_restoration() {
    struct RestoreGuard {
        #[cfg(target_arch = "aarch64")]
        saved: u64,
        #[cfg(target_arch = "x86_64")]
        saved: u32,
    }

    impl Drop for RestoreGuard {
        fn drop(&mut self) {
            hw_rounding::write_control(self.saved);
        }
    }

    let original = hw_rounding::read_control();
    let _restore = RestoreGuard { saved: original };

    for &(label, mode) in &hw_rounding::MODES {
        hw_rounding::write_control(mode);
        let before = hw_rounding::read_control();

        // 1. Verify all 192 100-digit scalar + transcendental enclosures hold.
        verify_all_oracle_enclosures(label);

        // 2. Verify batch hardware-rounded operations match scalar soundness.
        let a = [pt(1.0), pt(1.0 / 3.0), iv(-1.0, 2.0), pt(1e-200)];
        let b = [pt(1e-16), pt(3.0), iv(2.0, 5.0), pt(1e-110)];
        let mut out_add = [Interval::ZERO; 4];
        let mut out_sub = [Interval::ZERO; 4];
        let mut out_mul = [Interval::ZERO; 4];
        let mut out_div = [Interval::ZERO; 4];

        add_into(&a, &b, &mut out_add).unwrap();
        sub_into(&a, &b, &mut out_sub).unwrap();
        mul_into(&a, &b, &mut out_mul).unwrap();
        checked_div_into(&a, &b, &mut out_div).unwrap();

        for i in 0..4 {
            assert_eq!(
                out_add[i],
                a[i] + b[i],
                "[{label}] batch add mismatch at {i}"
            );
            assert_eq!(
                out_sub[i],
                a[i] - b[i],
                "[{label}] batch sub mismatch at {i}"
            );
            assert_eq!(
                out_mul[i],
                a[i] * b[i],
                "[{label}] batch mul mismatch at {i}"
            );
            assert_eq!(
                out_div[i],
                a[i].checked_div(b[i]).unwrap(),
                "[{label}] batch div mismatch at {i}"
            );
        }

        let s_batch = sum(&a);
        let s_scalar = a.iter().copied().fold(Interval::ZERO, |acc, x| acc + x);
        assert_eq!(s_batch, s_scalar, "[{label}] batch sum mismatch");

        let d_batch = dot(&a, &b).unwrap();
        let d_view =
            broomstick::interval::dot_view(VectorView::from_slice(&a), VectorView::from_slice(&b))
                .unwrap();
        assert_eq!(d_batch, d_view, "[{label}] dot_view mismatch");

        let mut c_mat = [Interval::ZERO; 4];
        let a_view = MatrixView::from_row_major(&a, 2, 2).unwrap();
        let b_view = MatrixView::from_row_major(&b, 2, 2).unwrap();
        let c_view = MatrixViewMut::from_row_major(&mut c_mat, 2, 2).unwrap();
        gemm(a_view, b_view, c_view).unwrap();
        assert_eq!(
            c_mat[0],
            a[0] * b[0] + a[1] * b[2],
            "[{label}] gemm mismatch"
        );

        // 3. Verify decimal parsing/formatting under non-default hardware modes.
        let tenth = Interval::<f64>::parse_bounds("0.1", "0.1").unwrap();
        let (lo_d, hi_d) = tenth.bounds().unwrap();
        assert!(lo_d < 0.1 || (lo_d == 0.1_f64.next_down() && hi_d == 0.1));
        assert!(lo_d <= 0.1 && hi_d >= 0.1);

        let (lo_str, hi_str) = tenth.decimal_bounds(17).unwrap();
        assert!(lo_str.parse::<f64>().unwrap() <= hi_str.parse::<f64>().unwrap());

        // 4. Verify hardware control register was preserved identically.
        #[cfg(target_arch = "aarch64")]
        assert_eq!(
            hw_rounding::read_control(),
            before,
            "[{label}] FPCR mutated by interval operations"
        );
        #[cfg(target_arch = "x86_64")]
        assert_eq!(
            hw_rounding::read_control() & 0xFFC0,
            before & 0xFFC0,
            "[{label}] MXCSR mutated by interval operations"
        );

        // 5. Verify unwind restoration inside `with_nearest` under every mode.
        let unwound = std::panic::catch_unwind(|| {
            broomstick::interval::with_nearest("1.25", "2.5", |_, _| panic!("test unwind"));
        });
        assert!(unwound.is_err());

        #[cfg(target_arch = "aarch64")]
        assert_eq!(
            hw_rounding::read_control(),
            before,
            "[{label}] FPCR not restored after panic unwind"
        );
        #[cfg(target_arch = "x86_64")]
        assert_eq!(
            hw_rounding::read_control() & 0xFFC0,
            before & 0xFFC0,
            "[{label}] MXCSR not restored after panic unwind"
        );
    }

    drop(_restore);
    assert_eq!(hw_rounding::read_control(), original);
}

#[test]
fn taylor_model_encloses_100_digit_oracles_with_exponential_convergence() {
    let mut checked = 0_usize;

    for line in INTERVAL_ORACLE.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let parts: Vec<&str> = line.split('\t').collect();
        let func = parts[0];

        if !matches!(func, "sin" | "cos" | "exp" | "ln" | "sqrt") {
            continue;
        }

        let a = f64::from_bits(u64::from_str_radix(parts[2], 16).unwrap());
        let exact_down = f64::from_bits(u64::from_str_radix(parts[4], 16).unwrap());
        let exact_up = f64::from_bits(u64::from_str_radix(parts[5], 16).unwrap());

        if !a.is_finite() || a.abs() > 20.0 {
            continue;
        }

        // Build a nontrivial domain containing `a` (asymmetric around `a`) staying inside the
        // strictly positive domain for `ln` and `sqrt`.
        let h = if matches!(func, "ln" | "sqrt") {
            if a <= 0.05 {
                continue;
            }
            (0.05 * a).min(0.1)
        } else {
            0.125
        };

        let dom = iv(a - 0.3 * h, a + 0.7 * h);
        let tm = TaylorModel::<f64, 8>::variable(dom).unwrap();

        let res = match func {
            "sin" => tm.sin().unwrap(),
            "cos" => tm.cos().unwrap(),
            "exp" => tm.exp().unwrap(),
            "ln" => tm.ln().unwrap(),
            "sqrt" => tm.sqrt().unwrap(),
            _ => unreachable!(),
        };

        let enc = res.enclosure();
        let (lo, hi) = enc.bounds().unwrap();

        assert!(
            lo <= exact_down && hi >= exact_up,
            "TaylorModel {func} over {dom:?} failed to enclose 100-digit oracle at a={a}: got [{lo:e}, {hi:e}], oracle [{exact_down:e}, {exact_up:e}]"
        );
        checked += 1;
    }

    assert!(
        checked >= 20,
        "expected >= 20 oracle rows checked, got {checked}"
    );

    // Demonstrate exponential tightening with order N = 2 -> 4 -> 8 on sin^2(x) + cos^2(x) over [0.5, 1.5].
    let dom = iv(0.5, 1.5);
    let w2 = {
        let x = TaylorModel::<f64, 2>::variable(dom).unwrap();
        (x.sin().unwrap().square() + x.cos().unwrap().square())
            .enclosure()
            .width()
            .unwrap()
    };
    let w4 = {
        let x = TaylorModel::<f64, 4>::variable(dom).unwrap();
        (x.sin().unwrap().square() + x.cos().unwrap().square())
            .enclosure()
            .width()
            .unwrap()
    };
    let w8 = {
        let x = TaylorModel::<f64, 8>::variable(dom).unwrap();
        (x.sin().unwrap().square() + x.cos().unwrap().square())
            .enclosure()
            .width()
            .unwrap()
    };
    let w_naive = (dom.sin().square() + dom.cos().square()).width().unwrap();

    assert!(
        w8 * 100.0 < w4,
        "expected exponential convergence: w4={w4:e}, w8={w8:e}"
    );
    assert!(
        w4 * 10.0 < w2,
        "expected exponential convergence: w2={w2:e}, w4={w4:e}"
    );
    assert!(w8 * 1_000.0 < w_naive, "w8={w8:e} vs naive={w_naive:e}");
}
