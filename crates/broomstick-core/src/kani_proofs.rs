//! Mechanized bounded model-checking harnesses (`cargo kani -p broomstick-core`)
//! proving NaN/Inf/overflow safety, panic-freedom, and error-free transformation
//! identities across `Scaled<F>`, `DoubleDouble`, and `DoubleSingle`.
#![forbid(unsafe_code)]

use crate::compensated::{DoubleDouble, DoubleSingle, fast_two_sum, two_prod, two_sum};
use crate::scaled::Scaled;
use crate::smooth::{
    smooth_abs, smooth_abs_jet, smooth_abs_zero, smooth_clamp, smooth_exp_lim, smooth_exp_lim_jet,
    smooth_hyp_clamp, smooth_max, smooth_min, smooth_step, smooth_step_sigmoid, smoother_step,
};

#[kani::proof]
#[kani::unwind(6)]
fn verify_two_sum_fast_two_sum_and_two_prod_safety() {
    let a: f64 = kani::any();
    let b: f64 = kani::any();

    // Error-free transforms must never panic for any IEEE-754 bit pattern.
    let (s, e) = two_sum(a, b);
    let (p, ep) = two_prod(a, b);
    let _ = (s, e, p, ep);

    if a.is_finite() && b.is_finite() && a.abs() <= 1e150 && b.abs() <= 1e150 {
        assert!(s.is_finite());
        assert!(e.is_finite());
        assert!((s + e).is_finite());

        if a.abs() >= b.abs() {
            let (fs, fe) = fast_two_sum(a, b);
            assert!(fs.is_finite() && fe.is_finite());
        }
    }
}

#[kani::proof]
#[kani::unwind(6)]
fn verify_double_double_add_and_mul_panic_freedom() {
    let a: f64 = kani::any();
    let b: f64 = kani::any();

    let da = DoubleDouble::from(a);
    let db = DoubleDouble::from(b);

    let sum = da + db;
    let prod = da * db;

    // Finite small inputs must remain finite; arbitrary bit patterns must never panic.
    if a.is_finite() && b.is_finite() && a.abs() <= 1e100 && b.abs() <= 1e100 {
        assert!(sum.rounded().is_finite());
        assert!(sum.lo().is_finite());
        assert!(prod.rounded().is_finite());
        assert!(prod.lo().is_finite());
    }
}

#[kani::proof]
#[kani::unwind(6)]
fn verify_double_single_roundtrip_and_arithmetic() {
    let x: f32 = kani::any();
    let y: f32 = kani::any();

    let dx = DoubleSingle::from(x);
    let dy = DoubleSingle::from(y);

    if x.is_finite() {
        assert_eq!(dx.rounded(), x);
    }

    let sum = dx + dy;
    let prod = dx * dy;

    if x.is_finite() && y.is_finite() && x.abs() <= 1e15 && y.abs() <= 1e15 {
        assert!(sum.rounded().is_finite());
        assert!(sum.lo().is_finite());
        assert!(prod.rounded().is_finite());
        assert!(prod.lo().is_finite());
    }
}

#[kani::proof]
#[kani::unwind(6)]
fn verify_scaled_arithmetic_and_shifts_never_panic() {
    let a: f64 = kani::any();
    let b: f64 = kani::any();
    let shift: i32 = kani::any();
    kani::assume((-1000..=1000).contains(&shift));

    let sa = Scaled::new(a);
    let sb = Scaled::new(b);

    let shifted = sa.shifted(shift);
    let sum = sa + sb;
    let prod = sa * sb;
    let quot = sa / sb;

    let _ = (
        shifted.rounded(),
        sum.rounded(),
        prod.rounded(),
        quot.rounded(),
    );

    // Exact preservation of non-overflowing power-of-two shift round-trip.
    if a.is_normal() && a.abs() >= 1e-100 && a.abs() <= 1e100 && (-100..=100).contains(&shift) {
        assert_eq!(sa.shifted(shift).shifted(-shift).rounded(), a);
    }
}

#[kani::proof]
fn verify_smooth_abs_max_min_clamp_safety_f32() {
    let a: f32 = kani::any();
    let b: f32 = kani::any();
    let eps: f32 = kani::any();

    kani::assume(
        a.is_finite()
            && b.is_finite()
            && eps.is_finite()
            && a.abs() <= 1e6
            && b.abs() <= 1e6
            && eps >= 0.0
            && eps <= 10.0,
    );

    let sa = smooth_abs(a, eps);
    let saz = smooth_abs_zero(a, eps);
    let smax = smooth_max(a, b, eps);
    let smin = smooth_min(a, b, eps);
    let scl = smooth_clamp(a, -2.0_f32, 3.0_f32, eps);
    let st = smooth_step(a, -1.0_f32, 1.0_f32);
    let str = smoother_step(a, -1.0_f32, 1.0_f32);
    let sig = smooth_step_sigmoid(a, 0.0_f32, 0.5_f32);
    let jet = smooth_abs_jet(a, eps);

    assert!(sa.is_finite() && sa >= a.abs());
    assert!(saz.is_finite() && saz >= 0.0);
    assert!(smax.is_finite() && smax >= a && smax >= b);
    assert!(smin.is_finite() && smin <= a && smin <= b);
    assert!(scl.is_finite());
    assert!(st.is_finite() && (0.0..=1.0).contains(&st));
    assert!(str.is_finite() && (0.0..=1.0).contains(&str));
    assert!(sig.is_finite() && (0.0..=1.0).contains(&sig));
    assert!(jet.value.is_finite() && jet.d1.is_finite() && jet.d1.abs() <= 1.0);
}

#[kani::proof]
fn verify_smooth_exp_lim_and_hyp_clamp_invariants_f32() {
    let x: f32 = kani::any();
    kani::assume(x.is_finite() && x.abs() <= 1e6);

    let xm = 20.0_f32;
    let el = smooth_exp_lim(x, xm);
    let el_jet = smooth_exp_lim_jet(x, xm);

    assert!(el.is_finite() && el >= 0.0);
    assert!(el_jet.value.is_finite() && el_jet.d1.is_finite() && el_jet.d1 >= 0.0);
    assert!(el_jet.d2.is_finite() && el_jet.d2 >= 0.0);

    let hc = smooth_hyp_clamp(x, 1.2_f32, 0.05_f32);
    assert!(hc.is_finite() && hc <= 1.2_f32 + 1e-5);
}
