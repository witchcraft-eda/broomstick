//! Mechanized bounded model-checking harnesses (`cargo kani -p broomstick-interval`)
//! proving outward-rounding containment, NaN/Inf rejection, extended division
//! soundness, and Taylor Model enclosure invariants.
#![forbid(unsafe_code)]

use crate::taylor_model::TaylorModel;
use crate::{Interval, Split};

#[kani::proof]
fn verify_interval_construction_rejects_nan_and_reversed() {
    let lo: f32 = kani::any();
    let hi: f32 = kani::any();

    match Interval::from_bounds(lo, hi) {
        Ok(iv) => {
            assert!(!lo.is_nan() && !hi.is_nan());
            assert!(lo <= hi);

            if lo.is_finite() {
                assert!(iv.contains(lo));
            }

            if hi.is_finite() {
                assert!(iv.contains(hi));
            }
        }
        Err(_) => {
            assert!(
                lo.is_nan()
                    || hi.is_nan()
                    || lo > hi
                    || (lo == f32::INFINITY && hi == f32::INFINITY)
                    || (lo == f32::NEG_INFINITY && hi == f32::NEG_INFINITY)
            );
        }
    }
}

#[kani::proof]
#[kani::unwind(28)]
fn verify_interval_add_sub_mul_containment_f32() {
    let x: f32 = kani::any();
    let y: f32 = kani::any();
    kani::assume(x.is_finite() && y.is_finite());

    let ix = Interval::point(x).unwrap();
    let iy = Interval::point(y).unwrap();

    let sum_iv = ix + iy;
    let diff_iv = ix - iy;
    let prod_iv = ix * iy;
    let sq_iv = ix.square();

    let sum_f = x + y;
    let diff_f = x - y;
    let prod_f = x * y;
    let sq_f = x * x;

    if sum_f.is_finite() {
        assert!(sum_iv.contains(sum_f));
    }

    if diff_f.is_finite() {
        assert!(diff_iv.contains(diff_f));
    }

    if prod_f.is_finite() {
        assert!(prod_iv.contains(prod_f));
    }

    if sq_f.is_finite() {
        assert!(sq_iv.contains(sq_f));
    }

    // Square of any interval must never contain negative values.
    if let Some(lo) = sq_iv.lower() {
        assert!(lo >= 0.0);
    }
}

#[kani::proof]
#[kani::unwind(28)]
fn verify_interval_checked_div_and_div_split_containment_f32() {
    let x: f32 = kani::any();
    let y: f32 = kani::any();
    kani::assume(x.is_finite() && y.is_finite() && y != 0.0);

    let ix = Interval::point(x).unwrap();
    let iy = Interval::point(y).unwrap();

    let q_iv = ix.checked_div(iy).unwrap();
    let q_f = x / y;

    if q_f.is_finite() {
        assert!(q_iv.contains(q_f));
    }

    // Extended division by [-1, 1] splits into two rays containing x / y whenever y in [-1, 1] \ {0}.
    if y.abs() <= 1.0 {
        let unit = Interval::from_bounds(-1.0_f32, 1.0).unwrap();

        match ix.div_split(unit) {
            Split::Empty => assert!(false),
            Split::One(iv) => {
                if q_f.is_finite() {
                    assert!(iv.contains(q_f));
                }
            }
            Split::Two(lo_ray, hi_ray) => {
                if q_f.is_finite() {
                    assert!(lo_ray.contains(q_f) || hi_ray.contains(q_f));
                }
            }
        }
    }
}

#[kani::proof]
#[kani::unwind(28)]
fn verify_taylor_model_dependency_cancellation_and_enclosure_f32() {
    let a: f32 = kani::any();
    let b: f32 = kani::any();
    kani::assume(a.is_finite() && b.is_finite() && a < b && a.abs() <= 16.0 && b.abs() <= 16.0);

    let dom = Interval::from_bounds(a, b).unwrap();
    let x = TaylorModel::<f32, 4>::variable(dom).unwrap();

    // x - x must collapse to exact zero enclosure [0, 0].
    let zero = (x - x).enclosure();
    assert!(zero.contains(0.0));
    assert_eq!(zero, Interval::ZERO);

    // x * x over [a, b] must enclose x0 * x0 for any symbolic point x0 in [a, b].
    let x0: f32 = kani::any();
    kani::assume(a <= x0 && x0 <= b);

    let sq_enc = x.square().enclosure();
    assert!(sq_enc.contains(x0 * x0));
}

#[cfg(feature = "alloc")]
#[kani::proof]
#[kani::unwind(28)]
fn verify_multi_taylor_dependency_and_remainder_soundness_f32() {
    use crate::multi_taylor::MultiTaylorModel;

    let a: f32 = kani::any();
    let b: f32 = kani::any();
    let c: f32 = kani::any();
    let d: f32 = kani::any();
    kani::assume(
        a.is_finite()
            && b.is_finite()
            && c.is_finite()
            && d.is_finite()
            && a < b
            && c < d
            && a.abs() <= 8.0
            && b.abs() <= 8.0
            && c.abs() <= 8.0
            && d.abs() <= 8.0,
    );

    let dx = Interval::from_bounds(a, b).unwrap();
    let dy = Interval::from_bounds(c, d).unwrap();
    let [x, y] = MultiTaylorModel::<f32, 2, 2>::variables([dx, dy]).unwrap();

    // Exact cancellation x - x == [0, 0].
    let zero = (&x - &x).enclosure();
    assert_eq!(zero, Interval::ZERO);

    // (x + y) * (x - y) must enclose x0^2 - y0^2 for any symbolic (x0, y0) in [a, b] × [c, d].
    let x0: f32 = kani::any();
    let y0: f32 = kani::any();
    kani::assume(a <= x0 && x0 <= b && c <= y0 && y0 <= d);

    let prod = (&x + &y) * (&x - &y);
    let enc = prod.enclosure();
    let exact = x0 * x0 - y0 * y0;

    if exact.is_finite() {
        assert!(enc.contains(exact));
    }

    let sq_enc = x.square().enclosure();
    assert!(sq_enc.contains(x0 * x0));
}
