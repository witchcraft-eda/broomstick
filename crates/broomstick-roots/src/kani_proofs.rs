//! Mechanized bounded model-checking harnesses (`cargo kani -p broomstick-roots`)
//! proving strict ULP progress of `next_toward`, bracket-shrinking termination
//! invariants for sign-changing root searches, and multivariate Krawczyk box
//! contraction / intersection soundness invariants.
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

#[cfg(all(feature = "interval", feature = "alloc"))]
#[kani::proof]
#[kani::unwind(56)]
fn verify_krawczyk_strict_interior_subset_implies_contraction_2d() {
    use broomstick_interval::Interval;

    use crate::interval_newton_nd::{box_intersection, box_max_width, box_strict_interior_subset};

    let xl0: f64 = kani::any();
    let xu0: f64 = kani::any();
    let xl1: f64 = kani::any();
    let xu1: f64 = kani::any();
    let kl0: f64 = kani::any();
    let ku0: f64 = kani::any();
    let kl1: f64 = kani::any();
    let ku1: f64 = kani::any();

    kani::assume(xl0.is_finite() && xu0.is_finite() && xl0 < xu0);
    kani::assume(xl1.is_finite() && xu1.is_finite() && xl1 < xu1);
    kani::assume(kl0.is_finite() && ku0.is_finite() && kl0 <= ku0);
    kani::assume(kl1.is_finite() && ku1.is_finite() && kl1 <= ku1);
    kani::assume((xu0 - xl0).is_finite() && (xu1 - xl1).is_finite());

    let x_box = [
        Interval::from_bounds(xl0, xu0).unwrap(),
        Interval::from_bounds(xl1, xu1).unwrap(),
    ];
    let k_box = [
        Interval::from_bounds(kl0, ku0).unwrap(),
        Interval::from_bounds(kl1, ku1).unwrap(),
    ];

    if box_strict_interior_subset(&k_box, &x_box) {
        let inter = box_intersection(&x_box, &k_box).unwrap();
        assert_eq!(inter, k_box);

        for i in 0..2 {
            assert!(inter[i].is_subset_of(x_box[i]));
            assert!(inter[i].lower().unwrap() > x_box[i].lower().unwrap());
            assert!(inter[i].upper().unwrap() < x_box[i].upper().unwrap());
        }

        if let (Some(w_inter), Some(w_x)) = (box_max_width(&inter), box_max_width(&x_box)) {
            assert!(w_inter <= w_x);
        }
    }
}

#[cfg(all(feature = "interval", feature = "alloc"))]
#[kani::proof]
fn verify_krawczyk_disjoint_coordinate_prunes_box_2d() {
    use broomstick_interval::Interval;

    use crate::interval_newton_nd::box_intersection;

    let xl0: f64 = kani::any();
    let xu0: f64 = kani::any();
    let kl0: f64 = kani::any();
    let ku0: f64 = kani::any();
    let y0: f64 = kani::any();

    kani::assume(xl0.is_finite() && xu0.is_finite() && xl0 <= xu0);
    kani::assume(kl0.is_finite() && ku0.is_finite() && kl0 <= ku0);
    kani::assume(y0.is_finite());
    kani::assume(ku0 < xl0 || xu0 < kl0);

    let x_box = [
        Interval::from_bounds(xl0, xu0).unwrap(),
        Interval::point(y0).unwrap(),
    ];
    let k_box = [
        Interval::from_bounds(kl0, ku0).unwrap(),
        Interval::point(y0).unwrap(),
    ];

    assert!(box_intersection(&x_box, &k_box).is_none());
}
