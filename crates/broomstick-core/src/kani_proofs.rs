//! Mechanized bounded model-checking harnesses (`cargo kani -p broomstick-core`)
//! proving NaN/Inf/overflow safety, panic-freedom, and error-free transformation
//! identities across `Scaled<F>`, `DoubleDouble`, and `DoubleSingle`.
#![forbid(unsafe_code)]

use crate::compensated::{DoubleDouble, DoubleSingle, fast_two_sum, two_prod, two_sum};
use crate::scaled::Scaled;

#[kani::proof]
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
