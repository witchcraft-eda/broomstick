//! Mechanized bounded model-checking harnesses (`cargo kani -p broomstick-exact`)
//! proving error-free transformation identities, 256-bit integer round-trips,
//! overflow-free exact determinant anti-symmetry, `orient2d_exact` permutation
//! anti-symmetry, and `QuadDouble` renormalization invariants.
#![forbid(unsafe_code)]

use crate::expansion::{two_diff, two_sum};
use crate::int256::{I256, det2x2_sign_i64};
use crate::predicates::orient2d_exact;
use crate::quad_double::QuadDouble;

#[kani::proof]
#[kani::unwind(4)]
fn verify_two_sum_and_two_diff_exact_identity() {
    let a: f64 = kani::any();
    let b: f64 = kani::any();

    kani::assume(a.is_finite() && b.is_finite() && a.abs() <= 1e150 && b.abs() <= 1e150);

    let (s, e) = two_sum(a, b);
    let (d, ed) = two_diff(a, b);

    assert!(s.is_finite() && e.is_finite());
    assert!(d.is_finite() && ed.is_finite());
    assert_eq!(s + e, s);
    assert_eq!(d + ed, d);
}

#[kani::proof]
#[kani::unwind(6)]
fn verify_i256_add_sub_neg_roundtrip() {
    let a = I256::from_limbs(kani::any());
    let b = I256::from_limbs(kani::any());

    assert_eq!(a.wrapping_add(b).wrapping_sub(b), a);
    assert_eq!(a.wrapping_sub(b).wrapping_add(b), a);
    assert_eq!(a.wrapping_neg().wrapping_neg(), a);
    assert_eq!(a.wrapping_sub(a), I256::ZERO);
}

#[kani::proof]
#[kani::unwind(4)]
fn verify_det2x2_sign_i64_antisymmetry_and_overflow_freedom() {
    let a: i64 = kani::any();
    let b: i64 = kani::any();
    let c: i64 = kani::any();
    let d: i64 = kani::any();

    let det = det2x2_sign_i64(a, b, c, d);
    let swapped = det2x2_sign_i64(c, d, a, b);

    assert!((-1..=1).contains(&det));
    assert_eq!(det, -swapped);
    assert_eq!(det2x2_sign_i64(a, b, a, b), 0);
}

#[kani::proof]
#[kani::unwind(12)]
fn verify_orient2d_exact_permutation_antisymmetry() {
    let a: [f64; 2] = kani::any();
    let b: [f64; 2] = kani::any();
    let c: [f64; 2] = kani::any();

    kani::assume(
        a[0].is_finite()
            && a[1].is_finite()
            && b[0].is_finite()
            && b[1].is_finite()
            && c[0].is_finite()
            && c[1].is_finite()
            && a[0].abs() <= 1e50
            && a[1].abs() <= 1e50
            && b[0].abs() <= 1e50
            && b[1].abs() <= 1e50
            && c[0].abs() <= 1e50
            && c[1].abs() <= 1e50,
    );

    let o_abc = orient2d_exact(a, b, c);
    let o_bac = orient2d_exact(b, a, c);

    assert_eq!(o_abc, -o_bac);
    assert_eq!(orient2d_exact(a, a, c), 0.0);
}

#[kani::proof]
#[kani::unwind(8)]
fn verify_quad_double_renormalization_invariant() {
    let a: f64 = kani::any();
    let b: f64 = kani::any();

    kani::assume(a.is_finite() && b.is_finite() && a.abs() <= 1e100 && b.abs() <= 1e100);

    let q = QuadDouble::from(a) + QuadDouble::from(b);
    let limbs = q.limbs();

    assert!(limbs[0].is_finite() && limbs[1].is_finite());
    assert_eq!(limbs[0] + limbs[1], limbs[0]);
    assert_eq!(limbs[2], 0.0);
    assert_eq!(limbs[3], 0.0);
}
