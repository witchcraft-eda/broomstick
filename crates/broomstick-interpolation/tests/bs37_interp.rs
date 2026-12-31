//! BS37 exit-gate verification suite for `broomstick-interpolation`:
//! - `TrigCurve` and `FourierDiff` spectral accuracy (`< 1e-13`) on
//!   bandlimited trigonometric polynomials (even pow2, even non-pow2, and odd
//!   $N$) plus zero warm heap allocations.
//! - `DenseOutputPoly` (`from_monomial`, `from_hermite_cubic`, `from_nordsieck`,
//!   `from_nordsieck_backward`, `from_divided_diffs`) exact value/1st/2nd
//!   derivatives, `locate_crossing`, and `alloc_count == 0`.
//! - Cached-cell `eval_hint` and `eval_with_grad_hint` on
//!   `MonotoneBicubicGrid`, `MonotoneTricubicGrid`, and
//!   `MonotoneQuadricubicGrid`: bit-identical parity against `eval` /
//!   `eval_with_grad` across random + smooth walks and `alloc_count == 0`.

#![cfg(feature = "std")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::f64::consts::TAU;
use std::hint::black_box;

use broomstick_interpolation::{
    Axis, Boundary, CrossingDirection, DenseOutputPoly, Error, FourierDiff, MonotoneBicubicGrid,
    MonotoneQuadricubicGrid, MonotoneTricubicGrid, TrigCurve,
};

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[inline]
fn record_alloc() {
    let _ = TRACKING.try_with(|tracking| {
        if tracking.get() {
            let _ = ALLOC_COUNT.try_with(|count| count.set(count.get() + 1));
        }
    });
}

// SAFETY: Delegates directly to `std::alloc::System` while tracking thread-local allocations.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: Caller upholds `GlobalAlloc::alloc` preconditions.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: Caller upholds `GlobalAlloc::alloc_zeroed` preconditions.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        // SAFETY: Caller upholds `GlobalAlloc::realloc` preconditions.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Caller upholds `GlobalAlloc::dealloc` preconditions.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

struct TrackingGuard;

impl Drop for TrackingGuard {
    fn drop(&mut self) {
        TRACKING.with(|t| t.set(false));
    }
}

fn assert_zero_allocs<R>(label: &str, f: impl FnOnce() -> R) -> R {
    ALLOC_COUNT.with(|c| c.set(0));
    TRACKING.with(|t| t.set(true));
    let guard = TrackingGuard;
    let out = f();
    let count = ALLOC_COUNT.with(Cell::get);
    drop(guard);

    assert_eq!(
        count, 0,
        "warm loop `{label}` performed {count} unexpected heap allocation(s)"
    );

    out
}

// ============================================================================
// 1. TrigCurve & FourierDiff Spectral Accuracy & Zero Warm Allocs
// ============================================================================

#[test]
fn trig_curve_and_fourier_diff_spectral_accuracy_even_and_odd() {
    let period = 2.5_f64;
    let t0 = -0.75_f64;
    let w = TAU / period;

    // Bandlimited trigonometric polynomial up to harmonic k = 4.
    let f = |t: f64| {
        let tau = t - t0;
        0.7 + 1.3 * (w * tau).cos() - 0.8 * (w * tau).sin()
            + 0.4 * (3.0 * w * tau).cos()
            + 0.6 * (4.0 * w * tau).sin()
    };
    let df = |t: f64| {
        let tau = t - t0;
        -1.3 * w * (w * tau).sin()
            - 0.8 * w * (w * tau).cos()
            - 0.4 * (3.0 * w) * (3.0 * w * tau).sin()
            + 0.6 * (4.0 * w) * (4.0 * w * tau).cos()
    };
    let d2f = |t: f64| {
        let tau = t - t0;
        -1.3 * w * w * (w * tau).cos() + 0.8 * w * w * (w * tau).sin()
            - 0.4 * (3.0 * w).powi(2) * (3.0 * w * tau).cos()
            - 0.6 * (4.0 * w).powi(2) * (4.0 * w * tau).sin()
    };
    let d3f = |t: f64| {
        let tau = t - t0;
        1.3 * w.powi(3) * (w * tau).sin()
            + 0.8 * w.powi(3) * (w * tau).cos()
            + 0.4 * (3.0 * w).powi(3) * (3.0 * w * tau).sin()
            - 0.6 * (4.0 * w).powi(3) * (4.0 * w * tau).cos()
    };

    // Test power-of-2 even (16), non-power-of-2 even (18), and odd (17) grid sizes!
    for n in [16_usize, 17, 18] {
        let dt = period / (n as f64);
        let samples: Vec<f64> = (0..n).map(|j| f(t0 + (j as f64) * dt)).collect();

        let curve = TrigCurve::with_origin(t0, period, &samples).unwrap();
        assert_eq!(curve.len(), n);
        assert_eq!(curve.coeffs().len(), n / 2 + 1);
        assert!((curve.coeffs()[0].0 - 0.7).abs() < 1e-13);

        // Verify evaluation, 1st/2nd/3rd derivatives, and periodicity at arbitrary off-grid points.
        for s in -20..=40 {
            let t = t0 + 0.137 * (s as f64);
            let (v, dv) = curve.eval_with_deriv(t);

            assert!(
                (v - f(t)).abs() < 1e-13,
                "N={n} eval err at t={t}: {}",
                (v - f(t)).abs()
            );
            assert!(
                (dv - df(t)).abs() < 1e-12,
                "N={n} deriv err at t={t}: {}",
                (dv - df(t)).abs()
            );
            assert!((curve.deriv(t) - dv).abs() < 1e-14);
            assert!(
                (curve.deriv2(t) - d2f(t)).abs() < 1e-11,
                "N={n} deriv2 err at t={t}: {}",
                (curve.deriv2(t) - d2f(t)).abs()
            );
            assert!(
                (curve.deriv_n(t, 3) - d3f(t)).abs() < 1e-10,
                "N={n} deriv3 err at t={t}: {}",
                (curve.deriv_n(t, 3) - d3f(t)).abs()
            );
        }

        // Verify FourierDiff spectral differentiation operator (1st, 2nd, 3rd order).
        let mut fdiff = FourierDiff::new(n, period).unwrap();
        let mut out1 = vec![0.0_f64; n];
        let mut out2 = vec![0.0_f64; n];
        let mut out3 = vec![0.0_f64; n];

        assert_zero_allocs("TrigCurve + FourierDiff warm loop", || {
            for _ in 0..16 {
                fdiff.diff_into(&samples, &mut out1).unwrap();
                fdiff.diff2_into(&samples, &mut out2).unwrap();
                fdiff.diff_k_into(&samples, 3, &mut out3).unwrap();
                let jet = (curve.eval(0.5), curve.deriv(0.5), curve.deriv2(0.5));
                black_box((&out1, &out2, &out3, jet));
            }
        });

        for j in 0..n {
            let tj = t0 + (j as f64) * dt;
            assert!((out1[j] - df(tj)).abs() < 1e-12, "N={n} diff1 j={j}");
            assert!((out2[j] - d2f(tj)).abs() < 1e-11, "N={n} diff2 j={j}");
            assert!((out3[j] - d3f(tj)).abs() < 1e-10, "N={n} diff3 j={j}");
        }
    }

    // Even-N Nyquist mode rule: cos(N/2 * theta) has 1st diff = 0, 2nd diff = -(N/2*w)^2 * (-1)^j.
    let n_nyq = 8_usize;
    let nyq_samples: Vec<f64> = (0..n_nyq)
        .map(|j| if j % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let mut fd_nyq = FourierDiff::new(n_nyq, period).unwrap();
    let mut d1 = vec![0.0; n_nyq];
    let mut d2 = vec![0.0; n_nyq];
    fd_nyq.diff_into(&nyq_samples, &mut d1).unwrap();
    fd_nyq.diff2_into(&nyq_samples, &mut d2).unwrap();
    let w_nyq = 4.0 * w;

    for j in 0..n_nyq {
        assert!(d1[j].abs() < 1e-13);
        let expected_d2 = -w_nyq * w_nyq * nyq_samples[j];
        assert!((d2[j] - expected_d2).abs() < 1e-11);
    }
}

// ============================================================================
// 2. DenseOutputPoly Constructors, Exact Jets, Crossing Locator & Zero Alloc
// ============================================================================

#[test]
fn dense_output_poly_all_forms_exact_derivatives_and_zero_alloc() {
    // Reference cubic polynomial on [t0, t1] = [1.0, 1.5], h = 0.5:
    // P(t) = 2.0 - 1.5*(t - 1) + 4.0*(t - 1)^2 - 3.2*(t - 1)^3.
    let t0 = 1.0_f64;
    let t1 = 1.5_f64;
    let h = t1 - t0;

    let p = |t: f64| {
        let s = t - t0;
        2.0 - 1.5 * s + 4.0 * s * s - 3.2 * s * s * s
    };
    let dp = |t: f64| {
        let s = t - t0;
        -1.5 + 8.0 * s - 9.6 * s * s
    };
    let d2p = |t: f64| {
        let s = t - t0;
        8.0 - 19.2 * s
    };
    let d3p = -19.2_f64;

    // 1. Monomial in theta = (t - t0) / h.
    let mono = DenseOutputPoly::<8>::from_monomial(
        t0,
        t1,
        &[2.0, -1.5 * h, 4.0 * h * h, -3.2 * h * h * h],
    )
    .unwrap();

    // 2. Hermite cubic from endpoints.
    let herm =
        DenseOutputPoly::<8>::from_hermite_cubic(t0, t1, p(t0), dp(t0), p(t1), dp(t1)).unwrap();

    // 3. Forward Nordsieck history at t0: [y(t0), h*y'(t0), (h^2/2)*y''(t0), (h^3/6)*y'''(t0)].
    let nord_fwd = DenseOutputPoly::<8>::from_nordsieck(
        t0,
        h,
        &[
            p(t0),
            h * dp(t0),
            0.5 * h * h * d2p(t0),
            (h * h * h / 6.0) * d3p,
        ],
    )
    .unwrap();

    // 4. Backward Nordsieck history anchored at t1.
    let nord_bwd = DenseOutputPoly::<8>::from_nordsieck_backward(
        t0,
        t1,
        &[
            p(t1),
            h * dp(t1),
            0.5 * h * h * d2p(t1),
            (h * h * h / 6.0) * d3p,
        ],
    )
    .unwrap();

    // 5. Newton divided differences from 4 non-uniform nodes.
    let nodes = [1.0, 1.12, 1.37, 1.5];
    let vals = [p(nodes[0]), p(nodes[1]), p(nodes[2]), p(nodes[3])];
    let divdiff = DenseOutputPoly::<8>::from_divided_diffs(&nodes, &vals).unwrap();

    for poly in [mono, herm, nord_fwd, nord_bwd, divdiff] {
        for i in 0..=20 {
            let t = t0 + (i as f64 / 20.0) * h;
            let (v, dv, d2v) = poly.eval_jet(t);

            assert!((v - p(t)).abs() < 1e-13);
            assert!((dv - dp(t)).abs() < 1e-12);
            assert!((d2v - d2p(t)).abs() < 1e-11);
            assert!((poly.eval(t) - v).abs() < 1e-15);
            assert!((poly.eval_deriv(t) - dv).abs() < 1e-15);
            assert!((poly.eval_deriv2(t) - d2v).abs() < 1e-15);
        }

        let (et0, et1, ey0, edy0, ey1, edy1) = poly.hermite_endpoints();
        assert_eq!(et0, t0);
        assert_eq!(et1, t1);
        assert!((ey0 - p(t0)).abs() < 1e-13);
        assert!((edy0 - dp(t0)).abs() < 1e-12);
        assert!((ey1 - p(t1)).abs() < 1e-13);
        assert!((edy1 - dp(t1)).abs() < 1e-12);
    }

    // Level crossing locator on a polynomial crossing level 1.95.
    let crossing = mono.locate_crossing(1.95, 1e-13).unwrap().unwrap();
    assert!((t0..=t1).contains(&crossing));
    assert!((p(crossing) - 1.95).abs() < 1e-12);

    // Zero-alloc verification across all constructors and evaluators.
    assert_zero_allocs(
        "DenseOutputPoly constructors + eval_jet + locate_crossing",
        || {
            for _ in 0..64 {
                let a =
                    DenseOutputPoly::<8>::from_hermite_cubic(t0, t1, p(t0), dp(t0), p(t1), dp(t1))
                        .unwrap();
                let b = DenseOutputPoly::<8>::from_nordsieck_backward(
                    t0,
                    t1,
                    &[
                        p(t1),
                        h * dp(t1),
                        0.5 * h * h * d2p(t1),
                        (h * h * h / 6.0) * d3p,
                    ],
                )
                .unwrap();
                let c = DenseOutputPoly::<8>::from_divided_diffs(&nodes, &vals).unwrap();
                let j1 = a.eval_jet(1.23);
                let j2 = b.eval_jet(1.23);
                let j3 = c.eval_jet(1.23);
                let cr = a.locate_crossing(1.95, 1e-13).unwrap();
                black_box((j1, j2, j3, cr));
            }
        },
    );
}

// ============================================================================
// 3. Cached-Cell Lookup on Monotone{Bi,Tri,Quadri}cubicGrid
// ============================================================================

fn lcg_unit(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*state >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
}

#[test]
fn monotone_nd_eval_hint_bit_identical_and_zero_alloc() {
    // 1. MonotoneBicubicGrid (2D)
    let kx = vec![0.0_f64, 0.2, 0.55, 1.0, 1.7, 2.5, 4.0];
    let ky = vec![-1.0_f64, -0.3, 0.0, 0.4, 1.1, 2.2];
    let mut vals2 = Vec::with_capacity(kx.len() * ky.len());

    for &x in &kx {
        for &y in &ky {
            vals2.push(0.5 * x * x + (y + 1.5).ln() + 0.1 * x * y);
        }
    }

    let grid2 = MonotoneBicubicGrid::new(
        [
            Axis::new(kx.clone(), Boundary::Clamp),
            Axis::new(ky.clone(), Boundary::Linear),
        ],
        vals2,
        false,
    )
    .unwrap();

    // 2. MonotoneTricubicGrid (3D)
    let kz = vec![0.0, 0.3, 0.9, 1.8, 3.0];
    let mut vals3 = Vec::with_capacity(kx.len() * ky.len() * kz.len());

    for &x in &kx {
        for &y in &ky {
            for &z in &kz {
                vals3.push(1.0 + 0.3 * x + 0.2 * (y + 2.0) + 0.4 * z * z + 0.05 * x * z);
            }
        }
    }

    let grid3 = MonotoneTricubicGrid::new(
        [
            Axis::new(kx.clone(), Boundary::Clamp),
            Axis::new(ky.clone(), Boundary::Linear),
            Axis::new(kz.clone(), Boundary::Reject),
        ],
        vals3,
        true,
    )
    .unwrap();

    // 3. MonotoneQuadricubicGrid (4D)
    let k0 = vec![0.0, 0.5, 1.2, 2.5];
    let k1 = vec![0.0, 0.4, 1.0, 1.8];
    let k2 = vec![0.0, 0.3, 0.9, 1.5];
    let k3 = vec![-0.5, 0.0, 0.6, 1.2];
    let mut vals4 = Vec::with_capacity(k0.len() * k1.len() * k2.len() * k3.len());

    for &a in &k0 {
        for &b in &k1 {
            for &c in &k2 {
                for &d in &k3 {
                    vals4.push(2.0 + 0.4 * a + 0.3 * b * b + 0.2 * c + 0.1 * (d + 1.0));
                }
            }
        }
    }

    let grid4 = MonotoneQuadricubicGrid::new(
        [
            Axis::new(k0, Boundary::Clamp),
            Axis::new(k1, Boundary::Clamp),
            Axis::new(k2, Boundary::Linear),
            Axis::new(k3, Boundary::Reject),
        ],
        vals4,
        true,
    )
    .unwrap();

    // Build smooth trajectory + random jumps (including out-of-range initial hint!).
    let mut rng = 0xB537_4D00_u64;
    let mut pts2 = Vec::with_capacity(128);
    let mut pts3 = Vec::with_capacity(128);
    let mut pts4 = Vec::with_capacity(128);

    for step in 0..128_usize {
        if step < 64 {
            let t = (step as f64) / 63.0;
            pts2.push([4.0 * t, -1.0 + 3.2 * t]);
            pts3.push([4.0 * t, -1.0 + 3.2 * t, 3.0 * t]);
            pts4.push([2.5 * t, 1.8 * t, 1.5 * t, -0.5 + 1.7 * t]);
        } else {
            pts2.push([
                -0.2 + 4.4 * lcg_unit(&mut rng),
                -1.3 + 3.8 * lcg_unit(&mut rng),
            ]);
            pts3.push([
                -0.1 + 4.2 * lcg_unit(&mut rng),
                -1.2 + 3.6 * lcg_unit(&mut rng),
                3.0 * lcg_unit(&mut rng),
            ]);
            pts4.push([
                2.5 * lcg_unit(&mut rng),
                1.8 * lcg_unit(&mut rng),
                1.5 * lcg_unit(&mut rng),
                -0.5 + 1.7 * lcg_unit(&mut rng),
            ]);
        }
    }

    // Start with deliberately out-of-bounds hints to verify safe fallback.
    let mut hint2 = [999_usize; 2];
    let mut hint3 = [999_usize; 3];
    let mut hint4 = [999_usize; 4];

    assert_zero_allocs(
        "Monotone{Bi,Tri,Quadri}cubicGrid eval_hint + eval_with_grad_hint",
        || {
            for &pt in &pts2 {
                let v_ref = grid2.eval(pt).unwrap();
                let v_hint = grid2.eval_hint(pt, &mut hint2).unwrap();
                assert_eq!(v_hint.to_bits(), v_ref.to_bits());

                let (vg_ref, g_ref) = grid2.eval_with_grad(pt).unwrap();
                let (vg_hint, g_hint) = grid2.eval_with_grad_hint(pt, &mut hint2).unwrap();
                assert_eq!(vg_hint.to_bits(), vg_ref.to_bits());
                assert_eq!(g_hint[0].to_bits(), g_ref[0].to_bits());
                assert_eq!(g_hint[1].to_bits(), g_ref[1].to_bits());
            }

            for &pt in &pts3 {
                let v_ref = grid3.eval(pt).unwrap();
                let v_hint = grid3.eval_hint(pt, &mut hint3).unwrap();
                assert_eq!(v_hint.to_bits(), v_ref.to_bits());

                let (vg_ref, g_ref) = grid3.eval_with_grad(pt).unwrap();
                let (vg_hint, g_hint) = grid3.eval_with_grad_hint(pt, &mut hint3).unwrap();
                assert_eq!(vg_hint.to_bits(), vg_ref.to_bits());

                for d in 0..3 {
                    assert_eq!(g_hint[d].to_bits(), g_ref[d].to_bits());
                }
            }

            for &pt in &pts4 {
                let v_ref = grid4.eval(pt).unwrap();
                let v_hint = grid4.eval_hint(pt, &mut hint4).unwrap();
                assert_eq!(v_hint.to_bits(), v_ref.to_bits());

                let (vg_ref, g_ref) = grid4.eval_with_grad(pt).unwrap();
                let (vg_hint, g_hint) = grid4.eval_with_grad_hint(pt, &mut hint4).unwrap();
                assert_eq!(vg_hint.to_bits(), vg_ref.to_bits());

                for d in 0..4 {
                    assert_eq!(g_hint[d].to_bits(), g_ref[d].to_bits());
                }
            }
        },
    );
}

#[test]
fn dense_output_poly_eval_theta_directional_and_all_crossings_zero_alloc() {
    // Cubic with 3 exact roots in [t0, t1] = [2.0, 4.0] (h = 2.0):
    // P(theta) = (theta - 0.2) * (theta - 0.5) * (theta - 0.8)
    //          = -0.08 + 0.66*theta - 1.5*theta^2 + theta^3
    // Roots: t = 2.4 (Rising), t = 3.0 (Falling), t = 3.6 (Rising).
    let t0 = 2.0_f64;
    let t1 = 4.0_f64;
    let poly = DenseOutputPoly::<8>::from_monomial(t0, t1, &[-0.08, 0.66, -1.5, 1.0]).unwrap();

    // 1. eval_theta and eval_theta_jet exact parity with eval / eval_jet.
    for k in 0..=20 {
        let theta = (k as f64) / 20.0;
        let t = t0 + theta * (t1 - t0);

        assert!((poly.eval_theta(theta) - poly.eval(t)).abs() < 1e-15);

        let j_theta = poly.eval_theta_jet(theta);
        let j_t = poly.eval_jet(t);

        assert!((j_theta.0 - j_t.0).abs() < 1e-15);
        assert!((j_theta.1 - j_t.1).abs() < 1e-15);
        assert!((j_theta.2 - j_t.2).abs() < 1e-15);
    }

    // 2. Directional crossing locator (Rising vs Falling vs Either).
    let first_either = poly
        .locate_crossing_dir(0.0, CrossingDirection::Either, 1e-13)
        .unwrap()
        .unwrap();
    let first_rising = poly
        .locate_crossing_dir(0.0, CrossingDirection::Rising, 1e-13)
        .unwrap()
        .unwrap();
    let first_falling = poly
        .locate_crossing_dir(0.0, CrossingDirection::Falling, 1e-13)
        .unwrap()
        .unwrap();

    assert!((first_either - 2.4).abs() < 1e-12);
    assert!((first_rising - 2.4).abs() < 1e-12);
    assert!((first_falling - 3.0).abs() < 1e-12);

    // 3. locate_all_crossings_into for Either, Rising, Falling + output cap + error check.
    let mut all_buf = [0.0_f64; 8];
    let n_all = poly
        .locate_all_crossings_into(0.0, CrossingDirection::Either, 1e-13, 12, &mut all_buf)
        .unwrap();
    assert_eq!(n_all, 3);
    assert!((all_buf[0] - 2.4).abs() < 1e-12);
    assert!((all_buf[1] - 3.0).abs() < 1e-12);
    assert!((all_buf[2] - 3.6).abs() < 1e-12);

    let n_rise = poly
        .locate_all_crossings_into(0.0, CrossingDirection::Rising, 1e-13, 12, &mut all_buf)
        .unwrap();
    assert_eq!(n_rise, 2);
    assert!((all_buf[0] - 2.4).abs() < 1e-12);
    assert!((all_buf[1] - 3.6).abs() < 1e-12);

    let n_fall = poly
        .locate_all_crossings_into(0.0, CrossingDirection::Falling, 1e-13, 12, &mut all_buf)
        .unwrap();
    assert_eq!(n_fall, 1);
    assert!((all_buf[0] - 3.0).abs() < 1e-12);

    // Small buffer stops cleanly at out.len() without error.
    let mut small_buf = [0.0_f64; 2];
    let n_cap = poly
        .locate_all_crossings_into(0.0, CrossingDirection::Either, 1e-13, 12, &mut small_buf)
        .unwrap();
    assert_eq!(n_cap, 2);
    assert!((small_buf[0] - 2.4).abs() < 1e-12);
    assert!((small_buf[1] - 3.0).abs() < 1e-12);

    assert_eq!(
        poly.locate_all_crossings_into(0.0, CrossingDirection::Either, 1e-13, 0, &mut all_buf),
        Err(Error::Shape)
    );

    // 4. Zero heap allocations across eval_theta_jet, locate_crossing_dir, and locate_all_crossings_into.
    assert_zero_allocs(
        "DenseOutputPoly eval_theta_jet + locate_crossing_dir + locate_all_crossings_into",
        || {
            let mut buf = [0.0_f64; 4];

            for _ in 0..64 {
                let v = poly.eval_theta(0.37);
                let j = poly.eval_theta_jet(0.37);
                let r = poly
                    .locate_crossing_dir(0.0, CrossingDirection::Falling, 1e-13)
                    .unwrap();
                let n = poly
                    .locate_all_crossings_into(0.0, CrossingDirection::Either, 1e-13, 12, &mut buf)
                    .unwrap();
                black_box((v, j, r, n, buf));
            }
        },
    );
}

#[test]
fn trig_curve_update_samples_from_coeffs_eval_shifted_and_eval_jet_zero_alloc() {
    let period = 2.0_f64;
    let t0 = 0.25_f64;
    let w = TAU / period;

    let wave_a = |t: f64| {
        let u = t - t0;
        0.5 + 1.2 * (w * u).cos() - 0.7 * (w * u).sin() + 0.35 * (2.0 * w * u).sin()
    };
    let wave_b = |t: f64| {
        let u = t - t0;
        -0.4 + 0.8 * (w * u).cos() + 1.1 * (2.0 * w * u).cos() - 0.6 * (3.0 * w * u).sin()
    };

    // Test power-of-2 even (16), odd (17), and non-power-of-2 even (18).
    for n in [16_usize, 17, 18] {
        let dt = period / (n as f64);
        let samples_a: Vec<f64> = (0..n).map(|j| wave_a(t0 + (j as f64) * dt)).collect();
        let samples_b: Vec<f64> = (0..n).map(|j| wave_b(t0 + (j as f64) * dt)).collect();

        let mut curve = TrigCurve::with_origin(t0, period, &samples_a).unwrap();
        let ref_b = TrigCurve::with_origin(t0, period, &samples_b).unwrap();

        // 1. update_samples in place performs strictly 0 heap allocations!
        assert_zero_allocs("TrigCurve::update_samples warm HB loop", || {
            for _ in 0..16 {
                curve.update_samples(&samples_b).unwrap();
                curve.update_samples(&samples_a).unwrap();
                curve.update_samples(&samples_b).unwrap();
            }
        });

        for (got, expected) in curve.coeffs().iter().zip(ref_b.coeffs()) {
            assert!((got.0 - expected.0).abs() < 1e-14);
            assert!((got.1 - expected.1).abs() < 1e-14);
        }

        // Failed update_samples leaves existing coefficients intact.
        let prev_coeffs = curve.coeffs().to_vec();
        assert!(matches!(
            curve.update_samples(&samples_b[..n - 1]),
            Err(Error::SampleCount { .. })
        ));
        assert_eq!(curve.coeffs(), prev_coeffs.as_slice());

        // 2. from_coeffs / from_coeffs_with_origin exact round-trip + zero-alloc update_samples.
        let mut raw_coeffs = ref_b.coeffs().to_vec();
        raw_coeffs[0].1 = 42.0; // must be normalized to 0.0
        if n % 2 == 0 {
            raw_coeffs[n / 2].1 = -9.0; // must be normalized to 0.0
        }

        let mut rebuilt = TrigCurve::from_coeffs_with_origin(t0, period, n, raw_coeffs).unwrap();
        assert_eq!(rebuilt, ref_b);

        assert_zero_allocs("TrigCurve::from_coeffs + update_samples", || {
            rebuilt.update_samples(&samples_a).unwrap();
        });

        // 3. eval_shifted exact parity against eval(t + phi / omega0).
        for &phi in &[0.0, 0.5, -1.25, std::f64::consts::FRAC_PI_2, 3.7 * TAU] {
            for s in -5..=10 {
                let t = t0 + 0.19 * (s as f64);
                let shifted = ref_b.eval_shifted(t, phi);
                let direct = ref_b.eval(t + phi / w);

                assert!(
                    (shifted - direct).abs() < 1e-12,
                    "N={n} phi={phi} t={t}: shifted={shifted} direct={direct}"
                );
            }
        }

        assert!(ref_b.eval_shifted(0.5, f64::NAN).is_nan());

        // 4. eval_jet exact parity with (eval, deriv, deriv2) and 0 heap allocations.
        assert_zero_allocs("TrigCurve::eval_jet + eval_shifted", || {
            for s in -5..=15 {
                let t = t0 + 0.13 * (s as f64);
                let (v, dv, d2v) = ref_b.eval_jet(t);

                assert!((v - ref_b.eval(t)).abs() < 1e-13);
                assert!((dv - ref_b.deriv(t)).abs() < 1e-12);
                assert!((d2v - ref_b.deriv2(t)).abs() < 1e-11);
                black_box(ref_b.eval_shifted(t, 0.75));
            }
        });
    }

    // Direct from_coeffs convenience constructor (t0 = 0) + error checks.
    let c0 = TrigCurve::from_coeffs(period, 4, vec![(1.0, 0.0), (0.5, -0.25), (0.1, 0.0)]).unwrap();
    assert_eq!(c0.origin(), 0.0);
    assert!((c0.eval(0.0) - 1.6).abs() < 1e-14);
    assert!(matches!(
        TrigCurve::from_coeffs(period, 4, vec![(1.0, 0.0)]),
        Err(Error::SampleCount { .. })
    ));
}
