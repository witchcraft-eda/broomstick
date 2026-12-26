//! Mechanized bounded model-checking harnesses (`cargo kani -p broomstick-roots`)
//! proving strict ULP progress of `next_toward` and bracket-shrinking termination
//! invariants for sign-changing root searches.
#![forbid(unsafe_code)]

use broomstick_core::checked::next_toward;

#[kani::proof]
fn verify_next_toward_strict_progress_and_monotonicity_f64() {
    let a: f64 = kani::any();
    let b: f64 = kani::any();
    kani::assume(a.is_finite() && b.is_finite());

    if a < b {
        let step = next_toward(a, b);
        assert!(step.is_finite());
        assert!(step > a);
        assert!(step <= b);
    } else if a > b {
        let step = next_toward(a, b);
        assert!(step.is_finite());
        assert!(step < a);
        assert!(step >= b);
    } else {
        assert_eq!(next_toward(a, b), a);
    }
}

#[kani::proof]
fn verify_midpoint_strictly_inside_nonadjacent_bracket_f32() {
    let a: f32 = kani::any();
    let b: f32 = kani::any();
    kani::assume(a.is_finite() && b.is_finite() && a < b);

    let after_a = next_toward(a, b);

    if after_a < b {
        // Strictly more than 1 ULP apart -> overflow-safe midpoint must lie strictly inside (a, b).
        let mid = a.midpoint(b);
        assert!(mid.is_finite());
        assert!(a < mid && mid < b);
    }
}
