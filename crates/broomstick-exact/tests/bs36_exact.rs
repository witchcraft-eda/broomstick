//! Comprehensive Sprint BS36 verification suite for `broomstick-exact`:
//! - Shewchuk adaptive 2D/3D predicate torture tests & integer oracle parity
//! - Van Oosterom–Strackee solid angle (octant, full sphere, exterior, coplanar)
//! - `U256` / `I256` boundary arithmetic, `div_rem` invariants, overflow-free `i64` determinants
//! - `QuadDouble` `<= 1e-60` precision against 65-digit constants & mathematical identities
//! - Counting-allocator `alloc_count == 0` verification across every hot operation

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::cmp::Ordering;
use std::hint::black_box;

use broomstick_core::compensated::DoubleDouble;
use broomstick_core::{Arithmetic, Conjugate, Elementary, Field, Magnitude, Real};
use broomstick_exact::{
    Expansion, I256, Orientation, QuadDouble, U256, cmp_rational_i128, compress, det2x2_sign_i64,
    det3x3_sign_i64, estimate, expansion_sign, expansion_sum, expansion_sum_zeroelim,
    fast_expansion_sum, fast_expansion_sum_zeroelim, fast_two_diff, fast_two_sum, grow_expansion,
    grow_expansion_zeroelim, incircle2d_exact, incircle2d_i64, incircle2d_sign, insphere3d_exact,
    insphere3d_sign, orient2d_exact, orient2d_i64, orient2d_orientation, orient2d_sign,
    orient3d_exact, orient3d_sign, scale_expansion, scale_expansion_zeroelim, triangle_solid_angle,
    try_cmp_rational_i128, two_diff, two_prod, two_sum,
};

// ============================================================================
// Counting Global Allocator (`alloc_count == 0` verification)
// ============================================================================

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[inline]
fn note_alloc() {
    let _ = TRACKING.try_with(|tracking| {
        if tracking.get() {
            let _ = ALLOC_COUNT.try_with(|count| count.set(count.get() + 1));
        }
    });
}

// SAFETY: Delegates directly to `std::alloc::System` while incrementing a thread-local counter.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note_alloc();
        // SAFETY: Preconditions forwarded from `GlobalAlloc::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note_alloc();
        // SAFETY: Preconditions forwarded from `GlobalAlloc::alloc_zeroed`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note_alloc();
        // SAFETY: Preconditions forwarded from `GlobalAlloc::realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Preconditions forwarded from `GlobalAlloc::dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

struct TrackGuard;

impl Drop for TrackGuard {
    fn drop(&mut self) {
        TRACKING.with(|t| t.set(false));
    }
}

fn assert_zero_allocs<R>(label: &str, f: impl FnOnce() -> R) -> R {
    ALLOC_COUNT.with(|c| c.set(0));
    TRACKING.with(|t| t.set(true));
    let guard = TrackGuard;

    let result = f();
    let count = ALLOC_COUNT.with(Cell::get);
    drop(guard);

    assert_eq!(
        count, 0,
        "`{label}` performed {count} unexpected heap allocation(s)"
    );

    result
}

// ============================================================================
// 1. Shewchuk Expansions & Error-Free Transforms
// ============================================================================

#[test]
fn shewchuk_eft_and_stack_expansion_identities() {
    let tiny = 2.0_f64.powi(-54);
    assert_eq!(two_sum(1.0, tiny), (1.0, tiny));
    assert_eq!(two_sum(tiny, 1.0), (1.0, tiny));
    assert_eq!(fast_two_sum(1.0, tiny), (1.0, tiny));
    assert_eq!(two_diff(1.0, -tiny), (1.0, tiny));
    assert_eq!(fast_two_diff(1.0, -tiny), (1.0, tiny));

    let eps = f64::EPSILON;
    assert_eq!(two_prod(1.0 + eps, 1.0 - eps), (1.0, -eps * eps));

    // Exact cancellation across 200 orders of magnitude.
    let mut e = Expansion::<8>::from_f64(1e100);
    e.grow_in_place(1.0).unwrap();
    e.grow_in_place(1e-100).unwrap();
    e.grow_in_place(-1e100).unwrap();
    e.grow_in_place(-1.0).unwrap();

    assert_eq!(e.sign(), 1);
    assert_eq!(e.estimate(), 1e-100);
    assert!(!e.is_zero());

    e.grow_in_place(-1e-100).unwrap();
    assert!(e.is_zero());
    assert_eq!(e.sign(), 0);

    // Slice algorithms agree on sum, scale, and compress.
    let a = [1e-40, 1e-20, 1.0];
    let b = [-1e-40, 2e-20, -1.0];
    let mut h1 = [0.0; 6];
    let mut h2 = [0.0; 6];
    let mut h3 = [0.0; 6];
    let mut h4 = [0.0; 6];

    let l1 = expansion_sum(&a, &b, &mut h1);
    let l2 = expansion_sum_zeroelim(&a, &b, &mut h2);
    let l3 = fast_expansion_sum(&a, &b, &mut h3);
    let l4 = fast_expansion_sum_zeroelim(&a, &b, &mut h4);

    let expected_sum = 1e-20_f64 + 2e-20_f64;
    assert_eq!(l1, 6);
    assert_eq!(l3, 6);
    assert_eq!(estimate(&h1[..l1]), expected_sum);
    assert_eq!(estimate(&h2[..l2]), expected_sum);
    assert_eq!(estimate(&h3[..l3]), expected_sum);
    assert_eq!(estimate(&h4[..l4]), expected_sum);
    assert_eq!(expansion_sign(&h4[..l4]), 1);

    let mut comp = [0.0; 6];
    let clen = compress(&h1[..l1], &mut comp);
    let (sum_hi, sum_lo) = two_sum(1e-20_f64, 2e-20_f64);
    assert_eq!(clen, 2);
    assert_eq!(comp[0], sum_lo);
    assert_eq!(comp[1], sum_hi);

    // Exact dyadic cancellation compresses to a single limb.
    let dyadic_a = [2.0_f64.powi(-120), 2.0_f64.powi(-60), 1.0];
    let dyadic_b = [-2.0_f64.powi(-120), 2.0_f64.powi(-59), -1.0];
    let mut hd = [0.0; 6];
    let ld = expansion_sum(&dyadic_a, &dyadic_b, &mut hd);
    let mut cd = [0.0; 6];
    let cld = compress(&hd[..ld], &mut cd);
    assert_eq!(cld, 1);
    assert_eq!(cd[0], 3.0 * 2.0_f64.powi(-60));

    let mut grown = [0.0; 4];
    let glen = grow_expansion(&a, -1.0, &mut grown);
    assert_eq!(glen, 4);
    assert_eq!(estimate(&grown), 1e-20);

    let mut grown_z = [0.0; 4];
    let gzlen = grow_expansion_zeroelim(&a, -1.0, &mut grown_z);
    assert_eq!(estimate(&grown_z[..gzlen]), 1e-20);

    let mut sc1 = [0.0; 6];
    let mut sc2 = [0.0; 6];
    let sl1 = scale_expansion(&a, 3.0, &mut sc1);
    let sl2 = scale_expansion_zeroelim(&a, 3.0, &mut sc2);
    assert_eq!(sl1, 6);
    assert_eq!(estimate(&sc1[..sl1]), 3.0);
    assert_eq!(estimate(&sc2[..sl2]), 3.0);

    // Expansion<CAP> add, sub, scale, negate.
    let ea = Expansion::<8>::from_slice(&a).unwrap();
    let eb = Expansion::<8>::from_slice(&b).unwrap();
    let sum_ab: Expansion<8> = ea.add(&eb).unwrap();
    assert_eq!(sum_ab.estimate(), expected_sum);

    let diff_aa: Expansion<8> = ea.sub(&ea).unwrap();
    assert!(diff_aa.is_zero());

    let scaled: Expansion<16> = sum_ab.scale(5.0).unwrap();
    assert!((scaled.estimate() - 1.5e-19).abs() < 1e-34);
}

// ============================================================================
// 2. Shewchuk Adaptive 2D/3D Geometric Predicates & Torture Tests
// ============================================================================

#[test]
fn orient2d_torture_ulp_perturbation_and_integer_oracle() {
    // Classic Shewchuk collinear torture: line from (0, 0) through (12, 12) shifted by 1 ULP.
    let u = 2.0_f64.powi(-53);
    let a = [0.5, 0.5];
    let b = [12.0, 12.0];

    assert_eq!(orient2d_exact(a, b, [24.0, 24.0]), 0.0);
    assert_eq!(
        orient2d_orientation(a, b, [24.0, 24.0]),
        Orientation::Collinear
    );

    // Perturb along the diagonal near `(0.5 + 1e-16, ...)` where naive f64 fails completely.
    for k in 1..=64 {
        let shift = (k as f64) * u;
        let p = [0.5 + shift, 0.5 + shift];
        let q = [1.0 + 2.0 * shift, 1.0 + 2.0 * shift];
        let r_on = [1.5 + 3.0 * shift, 1.5 + 3.0 * shift];
        let r_left = [1.5 + 3.0 * shift, (1.5 + 3.0 * shift).next_up()];
        let r_right = [1.5 + 3.0 * shift, (1.5 + 3.0 * shift).next_down()];

        // Check exact sign consistency across all 6 permutations.
        for &(pt, expected_nonneg) in &[(r_left, 1_i8), (r_right, -1_i8)] {
            let s = orient2d_sign(p, q, pt);
            assert_eq!(s, expected_nonneg, "failed at k={k}");
            assert_eq!(orient2d_exact(p, q, pt), -orient2d_exact(q, p, pt));
            assert_eq!(orient2d_sign(q, pt, p), s);
            assert_eq!(orient2d_sign(pt, p, q), s);
            assert_eq!(orient2d_sign(p, pt, q), -s);
            assert_eq!(orient2d_sign(pt, q, p), -s);
        }

        // Exact check against integer oracle after scaling by 2^53.
        let to_i64 = |v: f64| (v * 9_007_199_254_740_992.0) as i64;
        let pi = [to_i64(p[0]), to_i64(p[1])];
        let qi = [to_i64(q[0]), to_i64(q[1])];
        let ri = [to_i64(r_on[0]), to_i64(r_on[1])];
        assert_eq!(orient2d_sign(p, q, r_on), orient2d_i64(pi, qi, ri));
    }

    // Large integer grid oracle test where exact f64 coordinates have 52-bit values
    // whose differences cancel to ±1.
    let base = (1_i64 << 50) + 7;

    for dx in -3_i64..=3 {
        for dy in -3_i64..=3 {
            let pa = [base, base];
            let pb = [base + 1_000_003, base + 1_000_007];
            let pc = [base + 2_000_006 + dx, base + 2_000_014 + dy];

            let expected = orient2d_i64(pa, pb, pc);
            let actual = orient2d_sign(
                [pa[0] as f64, pa[1] as f64],
                [pb[0] as f64, pb[1] as f64],
                [pc[0] as f64, pc[1] as f64],
            );

            assert_eq!(actual, expected, "mismatch at dx={dx}, dy={dy}");
        }
    }
}

#[test]
fn incircle2d_cocircular_ulp_perturbation_and_integer_oracle() {
    // Large integer circle centered at (0, 0) with radius R = 5 * 2^20 = 5_242_880.
    // Exact integer points on circle: (R, 0), (3*2^20, 4*2^20), (-3*2^20, 4*2^20), (0, -R).
    let scale = 1_i64 << 20;
    let a_i = [5 * scale, 0];
    let b_i = [3 * scale, 4 * scale];
    let c_i = [-3 * scale, 4 * scale];

    let a = [a_i[0] as f64, a_i[1] as f64];
    let b = [b_i[0] as f64, b_i[1] as f64];
    let c = [c_i[0] as f64, c_i[1] as f64];
    assert!(orient2d_exact(a, b, c) > 0.0);

    // Exact cocircular points & 1-ULP perturbations inward/outward.
    let cocircular_pts = [
        [0, -5 * scale],
        [4 * scale, -3 * scale],
        [-4 * scale, -3 * scale],
        [-5 * scale, 0],
    ];

    for pt_i in cocircular_pts {
        let pt = [pt_i[0] as f64, pt_i[1] as f64];
        assert_eq!(incircle2d_i64(a_i, b_i, c_i, pt_i), 0);
        assert_eq!(incircle2d_exact(a, b, c, pt), 0.0);

        // Perturb toward origin by 1 ULP -> strictly inside (+1).
        let inward = [
            if pt[0] > 0.0 {
                pt[0].next_down()
            } else if pt[0] < 0.0 {
                pt[0].next_up()
            } else {
                0.0
            },
            if pt[1] > 0.0 {
                pt[1].next_down()
            } else if pt[1] < 0.0 {
                pt[1].next_up()
            } else {
                0.0
            },
        ];
        assert_eq!(incircle2d_sign(a, b, c, inward), 1);

        // Perturb away from origin by 1 ULP -> strictly outside (-1).
        let outward = [
            if pt[0] > 0.0 {
                pt[0].next_up()
            } else if pt[0] < 0.0 {
                pt[0].next_down()
            } else {
                0.0
            },
            if pt[1] > 0.0 {
                pt[1].next_up()
            } else if pt[1] < 0.0 {
                pt[1].next_down()
            } else {
                0.0
            },
        ];
        assert_eq!(incircle2d_sign(a, b, c, outward), -1);
    }

    // Offset near-cocircular integer grid tested against `incircle2d_i64` oracle.
    let off = 1_i64 << 42;
    let oa = [off + 1000, off];
    let ob = [off, off + 1000];
    let oc = [off - 1000, off];

    for dx in -2_i64..=2 {
        for dy in -2_i64..=2 {
            let od = [off + dx, off - 1000 + dy];
            let oracle = incircle2d_i64(oa, ob, oc, od);
            let pred = incircle2d_sign(
                [oa[0] as f64, oa[1] as f64],
                [ob[0] as f64, ob[1] as f64],
                [oc[0] as f64, oc[1] as f64],
                [od[0] as f64, od[1] as f64],
            );

            assert_eq!(pred, oracle, "incircle mismatch at dx={dx}, dy={dy}");
        }
    }

    // Extreme scale invariance (1e120 and 1e-120).
    for &s in &[1e120_f64, 1e-120_f64] {
        let sa = [s, 0.0];
        let sb = [0.0, s];
        let sc = [-s, 0.0];
        assert_eq!(incircle2d_sign(sa, sb, sc, [0.0, -s]), 0);
        assert_eq!(incircle2d_sign(sa, sb, sc, [0.0, (-s).next_up()]), 1);
        assert_eq!(incircle2d_sign(sa, sb, sc, [0.0, (-s).next_down()]), -1);
    }
}

#[test]
fn orient3d_and_insphere3d_coplanar_cospherical_and_oracle() {
    // 3D orientation against exact `det3x3_sign_i64` oracle on nearly coplanar grid.
    let base = 1_i64 << 40;
    let a_i = [base, base, base];
    let b_i = [base + 1024, base + 512, base + 256];
    let c_i = [base + 512, base + 1024, base + 768];

    // Vector u = b - a = (1024, 512, 256), v = c - a = (512, 1024, 768).
    // Point d = a + u + v is strictly coplanar!
    for dz in -3_i64..=3 {
        let d_i = [base + 1024 + 512, base + 512 + 1024, base + 256 + 768 + dz];
        let mat = [
            [a_i[0] - d_i[0], a_i[1] - d_i[1], a_i[2] - d_i[2]],
            [b_i[0] - d_i[0], b_i[1] - d_i[1], b_i[2] - d_i[2]],
            [c_i[0] - d_i[0], c_i[1] - d_i[1], c_i[2] - d_i[2]],
        ];
        let oracle = det3x3_sign_i64(mat);
        let pred = orient3d_sign(
            [a_i[0] as f64, a_i[1] as f64, a_i[2] as f64],
            [b_i[0] as f64, b_i[1] as f64, b_i[2] as f64],
            [c_i[0] as f64, c_i[1] as f64, c_i[2] as f64],
            [d_i[0] as f64, d_i[1] as f64, d_i[2] as f64],
        );

        assert_eq!(pred, oracle, "orient3d mismatch at dz={dz}");
    }

    // Insphere3d on integer sphere x^2 + y^2 + z^2 = 9 (radius 3) shifted by large offset 2^25.
    let off = (1_u64 << 25) as f64;
    let shift = |p: [f64; 3]| [p[0] + off, p[1] + off, p[2] + off];

    // All 4 tetrahedron vertices lie on sphere centered at (off, off, off) with radius 3:
    // (3, 0, 0), (0, 3, 0), (0, 0, 3), (-1, -2, -2) -> 1+4+4 = 9.
    let sa = shift([3.0, 0.0, 0.0]);
    let sb = shift([0.0, 3.0, 0.0]);
    let sc = shift([0.0, 0.0, 3.0]);
    let sd = shift([-1.0, -2.0, -2.0]);
    assert!(orient3d_exact(sa, sb, sc, sd) > 0.0);

    // Points on the sphere: (2, 2, 1), (-2, 1, 2), (1, -2, 2), (-3, 0, 0).
    for on_pt in [
        [2.0, 2.0, 1.0],
        [-2.0, 1.0, 2.0],
        [1.0, -2.0, 2.0],
        [-3.0, 0.0, 0.0],
    ] {
        let pe = shift(on_pt);
        assert_eq!(insphere3d_exact(sa, sb, sc, sd, pe), 0.0);

        // 1 ULP toward sphere center -> strictly inside (+1).
        let mut pe_in = pe;
        let mut pe_out = pe;

        for axis in 0..3 {
            if on_pt[axis] > 0.0 {
                pe_in[axis] = pe[axis].next_down();
                pe_out[axis] = pe[axis].next_up();
            } else if on_pt[axis] < 0.0 {
                pe_in[axis] = pe[axis].next_up();
                pe_out[axis] = pe[axis].next_down();
            }
        }

        assert_eq!(insphere3d_sign(sa, sb, sc, sd, pe_in), 1);
        assert_eq!(insphere3d_sign(sa, sb, sc, sd, pe_out), -1);
    }

    // Extreme scale invariance for insphere3d (1e90 and 1e-90).
    for &k in &[1e90_f64, 1e-90_f64] {
        let a = [k, 0.0, 0.0];
        let b = [0.0, k, 0.0];
        let c = [0.0, 0.0, k];
        let d = [0.0, 0.0, 0.0];
        assert_eq!(insphere3d_sign(a, b, c, d, [k, k, k]), 0);
        assert_eq!(insphere3d_sign(a, b, c, d, [k.next_down(), k, k]), 1);
        assert_eq!(insphere3d_sign(a, b, c, d, [k.next_up(), k, k]), -1);
    }
}

#[test]
fn triangle_solid_angle_octant_full_sphere_and_coplanar() {
    // 1. Positive octant = π/2.
    let octant = triangle_solid_angle(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    );
    assert!((octant - core::f64::consts::FRAC_PI_2).abs() < 1e-15);

    // Reversed winding negates solid angle exactly.
    let octant_rev = triangle_solid_angle(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
    );
    assert!((octant_rev + core::f64::consts::FRAC_PI_2).abs() < 1e-15);

    // 2. Full sphere triangulation (regular octahedron, 8 triangles):
    // Sum from any interior point equals 4π; from any exterior point equals 0.
    let verts = [
        [1.0, 0.0, 0.0],  // 0: +x
        [-1.0, 0.0, 0.0], // 1: -x
        [0.0, 1.0, 0.0],  // 2: +y
        [0.0, -1.0, 0.0], // 3: -y
        [0.0, 0.0, 1.0],  // 4: +z
        [0.0, 0.0, -1.0], // 5: -z
    ];
    let faces = [
        (0, 2, 4),
        (2, 1, 4),
        (1, 3, 4),
        (3, 0, 4),
        (2, 0, 5),
        (1, 2, 5),
        (3, 1, 5),
        (0, 3, 5),
    ];

    for interior in [[0.0, 0.0, 0.0], [0.17, -0.23, 0.31], [-0.4, 0.1, -0.2]] {
        let total: f64 = faces
            .iter()
            .map(|&(i, j, k)| triangle_solid_angle(interior, verts[i], verts[j], verts[k]))
            .sum();

        assert!(
            (total - 2.0 * core::f64::consts::TAU).abs() < 1e-14,
            "interior {interior:?} gave {total}, expected 4π"
        );
    }

    for exterior in [[2.0, 0.0, 0.0], [1.5, 1.5, 1.5], [-3.0, 0.7, -1.2]] {
        let total: f64 = faces
            .iter()
            .map(|&(i, j, k)| triangle_solid_angle(exterior, verts[i], verts[j], verts[k]))
            .sum();

        assert!(
            total.abs() < 1e-14,
            "exterior {exterior:?} gave {total}, expected 0"
        );
    }

    // 3. Flat coplanar configurations return exact 0.0.
    assert_eq!(
        triangle_solid_angle(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [1.0, 2.0, 0.0],
        ),
        0.0
    );
    assert_eq!(
        triangle_solid_angle(
            [0.25, 0.25, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ),
        0.0
    );

    // 4. Near-coplanar point above/below interior of huge triangle approaches ±2π cleanly.
    let above = triangle_solid_angle(
        [0.0, 0.0, -1e-12],
        [10.0, -5.0, 0.0],
        [-5.0, 10.0, 0.0],
        [-5.0, -5.0, 0.0],
    );
    let below = triangle_solid_angle(
        [0.0, 0.0, 1e-12],
        [10.0, -5.0, 0.0],
        [-5.0, 10.0, 0.0],
        [-5.0, -5.0, 0.0],
    );
    assert!((above - core::f64::consts::TAU).abs() < 1e-10);
    assert!((below + core::f64::consts::TAU).abs() < 1e-10);
}

// ============================================================================
// 3. U256 / I256 Boundary Arithmetic & Exact Integer Determinants
// ============================================================================

#[test]
fn u256_and_i256_boundaries_div_rem_and_display() {
    // Exact decimal formatting of 2^256 - 1 and -2^255.
    assert_eq!(
        U256::MAX.to_string(),
        "115792089237316195423570985008687907853269984665640564039457584007913129639935"
    );
    assert_eq!(
        I256::MIN.to_string(),
        "-57896044618658097711785492504343953926634992332820282019728792003956564819968"
    );
    assert_eq!(
        I256::MAX.to_string(),
        "57896044618658097711785492504343953926634992332820282019728792003956564819967"
    );
    assert_eq!(U256::ZERO.to_string(), "0");
    assert_eq!(I256::ZERO.to_string(), "0");

    // Checked overflow boundaries.
    assert_eq!(U256::MAX.checked_add(U256::ONE), None);
    assert_eq!(U256::ZERO.checked_sub(U256::ONE), None);
    assert_eq!(U256::MAX.wrapping_add(U256::ONE), U256::ZERO);
    assert_eq!(I256::MAX.checked_add(I256::ONE), None);
    assert_eq!(I256::MIN.checked_sub(I256::ONE), None);
    assert_eq!(I256::MIN.checked_neg(), None);
    assert_eq!(I256::MIN.checked_div_rem(I256::NEG_ONE), None);
    assert_eq!(I256::ONE.checked_div_rem(I256::ZERO), None);
    assert_eq!(I256::MIN.abs_u256(), U256::ONE << 255);
    assert!(I256::MIN < I256::NEG_ONE);
    assert!(I256::NEG_ONE < I256::ZERO);
    assert!(I256::ZERO < I256::ONE);
    assert!(I256::ONE < I256::MAX);

    // Arithmetic right shift sign extension.
    assert_eq!(
        I256::MIN >> 1,
        I256::from_limbs([0, 0, 0, 0xC000_0000_0000_0000])
    );
    assert_eq!(I256::NEG_ONE >> 100, I256::NEG_ONE);
    assert_eq!(I256::from_i64(-16) >> 2, I256::from_i64(-4));

    // Exact widening multiplications at extreme boundaries.
    let sq_min = I256::mul_wide_i128(i128::MIN, i128::MIN);
    assert_eq!(sq_min, I256::from_u256_wrapping(U256::ONE << 254));
    assert_eq!(sq_min.signum(), 1);

    let prod_minmax = I256::mul_wide_i128(i128::MIN, i128::MAX);
    assert!(prod_minmax.is_negative());
    assert_eq!(
        prod_minmax.div_rem(I256::from_i128(i128::MAX)),
        (I256::from_i128(i128::MIN), I256::ZERO)
    );

    // Pseudo-random `div_rem` invariant check across 64-, 128-, 192-, and 256-bit operands.
    let mut seed = 0xB536_2560_1234_5678_u64;
    let mut next_u64 = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };

    for case in 0..256 {
        let a = U256::from_limbs([next_u64(), next_u64(), next_u64(), next_u64()]);
        let b = match case % 4 {
            0 => U256::from_u64(next_u64() | 1),
            1 => U256::from_limbs([next_u64() | 1, next_u64(), 0, 0]),
            2 => U256::from_limbs([next_u64() | 1, next_u64(), next_u64(), 0]),
            _ => U256::from_limbs([next_u64() | 1, next_u64(), next_u64(), next_u64() >> 3]),
        };

        let (q, r) = a.div_rem(b);
        assert!(r < b);
        assert_eq!(q.wrapping_mul(b).wrapping_add(r), a);
    }

    // Overflow-free exact integer determinants at full `i64::MIN..=i64::MAX`.
    assert_eq!(det2x2_sign_i64(i64::MIN, i64::MAX, i64::MAX, i64::MIN), 1);
    assert_eq!(det2x2_sign_i64(i64::MAX, i64::MIN, i64::MIN, i64::MAX), -1);
    assert_eq!(det2x2_sign_i64(i64::MIN, i64::MIN, i64::MIN, i64::MIN), 0);

    let big_diag = [[i64::MAX, 0, 0], [0, i64::MIN, 0], [0, 0, i64::MIN]];
    assert_eq!(det3x3_sign_i64(big_diag), 1);

    let big_neg = [[i64::MIN, 0, 0], [0, i64::MIN, 0], [0, 0, i64::MIN]];
    assert_eq!(det3x3_sign_i64(big_neg), -1);

    // `orient2d_i64` with full `i64::MAX - i64::MIN` differences.
    assert_eq!(
        orient2d_i64(
            [i64::MAX, i64::MIN],
            [i64::MIN, i64::MAX],
            [i64::MIN, i64::MIN]
        ),
        1
    );
    assert_eq!(
        orient2d_i64([i64::MIN, i64::MIN], [0, 0], [i64::MAX, i64::MAX]),
        0
    );

    // `incircle2d_i64` at full `i64::MIN`/`i64::MAX` range (uses exact 320-bit accumulator!).
    let extreme_a = [i64::MAX, 0];
    let extreme_b = [0, i64::MAX];
    let extreme_c = [-i64::MAX, 0];
    assert_eq!(
        incircle2d_i64(extreme_a, extreme_b, extreme_c, [0, -i64::MAX]),
        0
    );
    assert_eq!(
        incircle2d_i64(extreme_a, extreme_b, extreme_c, [0, -i64::MAX + 1]),
        1
    );
    assert_eq!(
        incircle2d_i64(extreme_a, extreme_b, extreme_c, [0, i64::MIN]),
        -1
    );

    // Exact `cmp_rational_i128` including `i128::MIN` denominators.
    assert_eq!(cmp_rational_i128(1, 3, 2, 6), Ordering::Equal);
    assert_eq!(cmp_rational_i128(-1, 3, 1, -3), Ordering::Equal);
    assert_eq!(
        cmp_rational_i128(i128::MAX - 1, i128::MAX, i128::MAX - 2, i128::MAX - 1),
        Ordering::Greater
    );
    assert_eq!(
        cmp_rational_i128(1, i128::MIN, -1, i128::MAX),
        Ordering::Greater
    );
    assert!(try_cmp_rational_i128(1, 0, 1, 1).is_err());

    // `to_f64_lossy` accuracy check.
    let pow200 = U256::ONE << 200;
    assert_eq!(pow200.to_f64_lossy(), 2.0_f64.powi(200));
    assert_eq!(
        I256::from_u256_wrapping(pow200)
            .wrapping_neg()
            .to_f64_lossy(),
        -(2.0_f64.powi(200))
    );
}

// ============================================================================
// 4. QuadDouble <= 1e-60 Precision & Elementary Function Verification
// ============================================================================

#[test]
fn quad_double_60_digit_accuracy_and_identities() {
    fn generic_check<
        T: Field + Real + Conjugate + Magnitude<Real = f64> + Arithmetic + Elementary,
    >(
        x: T,
    ) -> T {
        (x.conj().sin().powi(2) + x.cos().powi(2)).sqrt()
    }

    // Independent 70-digit Python-certified reference constants (4 limbs each).
    let sin_1_ref = QuadDouble::from_normalized_limbs([
        f64::from_bits(0x3FEA_ED54_8F09_0CEE),
        f64::from_bits(0x3C40_6374_F484_E288),
        f64::from_bits(0xB8E8_79AE_C35D_DD9A),
        f64::from_bits(0xB565_CE96_4209_26B4),
    ]);
    let cos_1_ref = QuadDouble::from_normalized_limbs([
        f64::from_bits(0x3FE1_4A28_0FB5_068C),
        f64::from_bits(0xBC8B_71ED_CC93_44BC),
        f64::from_bits(0xB92C_85AC_BB91_8AED),
        f64::from_bits(0xB5C8_349E_2406_E7FF),
    ]);
    let sinh_1_ref = QuadDouble::from_normalized_limbs([
        f64::from_bits(0x3FF2_CD9F_C44E_B982),
        f64::from_bits(0x3C96_A009_2521_FC19),
        f64::from_bits(0x392F_FAB9_884F_1065),
        f64::from_bits(0xB5CF_2DE7_3722_27F8),
    ]);
    let cosh_1_ref = QuadDouble::from_normalized_limbs([
        f64::from_bits(0x3FF8_B075_51D9_F550),
        f64::from_bits(0x3C93_0AF4_A040_065B),
        f64::from_bits(0xB93B_0995_6140_7223),
        f64::from_bits(0xB5A1_DEAE_7628_566D),
    ]);
    let cbrt_2_ref = QuadDouble::from_normalized_limbs([
        f64::from_bits(0x3FF4_28A2_F98D_728B),
        f64::from_bits(0xBC7D_DC22_548E_A41E),
        f64::from_bits(0x3914_3430_A23C_40A4),
        f64::from_bits(0x35B6_31FB_C061_800D),
    ]);

    let assert_qd_close = |label: &str, actual: QuadDouble, expected: QuadDouble, tol: f64| {
        let err = (actual - expected).abs().to_f64();
        assert!(
            err <= tol,
            "`{label}` error {err:e} exceeded tolerance {tol:e}"
        );
    };

    // 1. Constants & primary transcendental evaluations vs certified 65-digit constants.
    assert_qd_close("exp(1) == E", QuadDouble::ONE.exp(), QuadDouble::E, 1e-61);
    assert_qd_close(
        "ln(2) == LN_2",
        QuadDouble::from(2.0).ln(),
        QuadDouble::LN_2,
        1e-61,
    );
    assert_qd_close(
        "ln(10) == LN_10",
        QuadDouble::from(10.0).ln(),
        QuadDouble::LN_10,
        1e-61,
    );
    assert_qd_close(
        "sqrt(2) == SQRT_2",
        QuadDouble::from(2.0).sqrt(),
        QuadDouble::SQRT_2,
        1e-62,
    );
    assert_qd_close(
        "cbrt(2) == CBRT_2",
        QuadDouble::from(2.0).cbrt(),
        cbrt_2_ref,
        1e-62,
    );
    assert_qd_close("sin(1)", QuadDouble::ONE.sin(), sin_1_ref, 1e-62);
    assert_qd_close("cos(1)", QuadDouble::ONE.cos(), cos_1_ref, 1e-62);
    assert_qd_close("sinh(1)", QuadDouble::ONE.sinh(), sinh_1_ref, 1e-61);
    assert_qd_close("cosh(1)", QuadDouble::ONE.cosh(), cosh_1_ref, 1e-61);

    // 2. Machin's formula & 4*atan(1) == π to <= 1e-62.
    let pi_atan = QuadDouble::ONE.atan() * QuadDouble::from(4.0);
    assert_qd_close("4*atan(1) == PI", pi_atan, QuadDouble::PI, 1e-62);

    let a5 = (QuadDouble::ONE / QuadDouble::from(5.0)).atan();
    let a239 = (QuadDouble::ONE / QuadDouble::from(239.0)).atan();
    let pi_machin = a5 * QuadDouble::from(16.0) - a239 * QuadDouble::from(4.0);
    assert_qd_close("Machin PI", pi_machin, QuadDouble::PI, 1e-62);

    // 3. Trigonometric, inverse trig, hyperbolic, inverse hyperbolic, exp/log identities.
    for &x_f64 in &[0.125, 0.75, 1.3, 5.2, -3.7, 100.5, 1.0e8] {
        let x = QuadDouble::from(x_f64);
        let (s, c) = x.sin_cos();
        assert_qd_close("sin^2 + cos^2 == 1", s * s + c * c, QuadDouble::ONE, 1e-60);
        assert_qd_close("tan == sin/cos", x.tan(), s / c, 1e-60);
    }

    for &x_f64 in &[-0.99, -0.5, 0.2, 0.7, 0.999999] {
        let x = QuadDouble::from(x_f64);
        assert_qd_close("sin(asin(x)) == x", x.asin().sin(), x, 1e-60);
        assert_qd_close("cos(acos(x)) == x", x.acos().cos(), x, 1e-60);
        assert_qd_close(
            "asin(x) + acos(x) == pi/2",
            x.asin() + x.acos(),
            QuadDouble::FRAC_PI_2,
            1e-61,
        );
        assert_qd_close("tanh(atanh(x)) == x", x.atanh().tanh(), x, 1e-60);
    }

    for &x_f64 in &[-10.0, -0.3, 0.01, 0.5, 3.2, 20.0] {
        let x = QuadDouble::from(x_f64);
        let (sh, ch) = x.sinh_cosh();
        assert_qd_close(
            "cosh^2 - sinh^2 == 1",
            ch * ch - sh * sh,
            QuadDouble::ONE,
            1e-56 * ch.to_f64().abs().powi(2).max(1.0),
        );
        assert_qd_close("asinh(sinh(x)) == x", sh.asinh(), x, 1e-60);
        assert_qd_close("acosh(cosh(x)) == |x|", ch.acosh(), x.abs(), 1e-60);
        assert_qd_close("ln(exp(x)) == x", x.exp().ln(), x, 1e-60);
    }

    for &x_f64 in &[1e-10, 0.25, 1.0, 2.75, 12345.6789] {
        let x = QuadDouble::from(x_f64);
        assert_qd_close("exp(ln(x)) == x", x.ln().exp(), x, 1e-60 * x_f64.max(1.0));
        assert_qd_close(
            "sqrt(x)^2 == x",
            x.sqrt() * x.sqrt(),
            x,
            1e-61 * x_f64.max(1.0),
        );
        assert_qd_close(
            "cbrt(x)^3 == x",
            x.cbrt().powi(3),
            x,
            1e-60 * x_f64.max(1.0),
        );
    }

    // Near-zero cancellation-free exp_m1 and ln_1p.
    let tiny = QuadDouble::from(1e-40);
    assert_qd_close(
        "exp_m1(1e-40)",
        tiny.exp_m1(),
        tiny + (tiny * tiny).halved(),
        1e-100,
    );
    assert_qd_close(
        "ln_1p(1e-40)",
        tiny.ln_1p(),
        tiny - (tiny * tiny).halved(),
        1e-100,
    );

    // exp2, log2, log10, powf, powi, floor/ceil/trunc/round.
    assert_qd_close(
        "exp2(3.5) == 8*sqrt(2)",
        QuadDouble::from(3.5).exp2(),
        QuadDouble::SQRT_2 * QuadDouble::from(8.0),
        1e-61,
    );
    assert_eq!(QuadDouble::from(131_072.0).log2(), QuadDouble::from(17.0));
    assert_qd_close(
        "log10(1000) == 3",
        QuadDouble::from(1000.0).log10(),
        QuadDouble::from(3.0),
        1e-61,
    );
    assert_qd_close(
        "powf(2, 0.5) == sqrt(2)",
        QuadDouble::from(2.0).powf(QuadDouble::from(0.5)),
        QuadDouble::SQRT_2,
        1e-61,
    );
    assert_qd_close(
        "3^-5 * 243 == 1",
        QuadDouble::from(3.0).powi(-5) * QuadDouble::from(243.0),
        QuadDouble::ONE,
        1e-62,
    );

    let just_below_one = QuadDouble::ONE - QuadDouble::from(1e-50);
    assert_eq!(just_below_one.floor(), QuadDouble::ZERO);
    assert_eq!(just_below_one.ceil(), QuadDouble::ONE);
    assert_eq!(just_below_one.trunc(), QuadDouble::ZERO);
    assert_eq!(just_below_one.round(), QuadDouble::ONE);

    // Integer conversions exact for i64::MAX / i64::MIN / u64::MAX.
    let q_imax = QuadDouble::from(i64::MAX);
    let q_imin = QuadDouble::from(i64::MIN);
    assert_eq!(q_imax + q_imin, QuadDouble::NEG_ONE);
    assert_eq!(
        QuadDouble::from(u64::MAX) - QuadDouble::from(u64::MAX - 1),
        QuadDouble::ONE
    );

    // DoubleDouble roundtrip conversion.
    let dd = DoubleDouble::from(1.0) + DoubleDouble::from(1e-25);
    let q_dd = QuadDouble::from(dd);
    assert_eq!(q_dd.to_double_double(), dd);

    // 62-digit decimal formatting check of π!
    let pi_str = format!("{:.62}", QuadDouble::PI);
    assert_eq!(
        pi_str,
        "3.1415926535897932384626433832795028841971693993751058209749446"
    );

    // Trait bounds verification: Field, Real, Conjugate, Magnitude, Arithmetic, Elementary.
    let g = generic_check(QuadDouble::from(0.7));
    assert_qd_close("generic Elementary check", g, QuadDouble::ONE, 1e-61);
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trip_for_exact_types() {
    let u = U256::mul_wide_u128(u128::MAX, 123_456_789_u128);
    let u_back: U256 = serde_json::from_str(&serde_json::to_string(&u).unwrap()).unwrap();
    assert_eq!(u_back, u);

    let i = I256::mul_wide_i128(i128::MIN, 987_654_321_i128);
    let i_back: I256 = serde_json::from_str(&serde_json::to_string(&i).unwrap()).unwrap();
    assert_eq!(i_back, i);

    let q = QuadDouble::PI;
    let q_back: QuadDouble = serde_json::from_str(&serde_json::to_string(&q).unwrap()).unwrap();
    assert_eq!(q_back, q);

    let o = Orientation::CounterClockwise;
    let o_back: Orientation = serde_json::from_str(&serde_json::to_string(&o).unwrap()).unwrap();
    assert_eq!(o_back, o);
}

// ============================================================================
// 5. Zero-Allocation Hot-Loop Verification (`alloc_count == 0`)
// ============================================================================

#[test]
fn broomstick_exact_all_ops_perform_zero_heap_allocations() {
    let eps = 2.0_f64.powi(-53);

    assert_zero_allocs("Expansion + slice expansion ops", || {
        let mut exp = Expansion::<16>::from_f64(1e100);
        exp.grow_in_place(1.0).unwrap();
        exp.grow_in_place(-1e100).unwrap();
        exp.grow_in_place(1e-100).unwrap();
        exp.compress();
        black_box(exp.sign());
        black_box(exp.estimate());

        let scaled: Expansion<32> = exp.scale(3.5).unwrap();
        let summed: Expansion<32> = exp.add(&scaled).unwrap();
        black_box(summed.estimate());
    });

    assert_zero_allocs(
        "Shewchuk predicates (fast filter + Stage D exact) + solid angle",
        || {
            // Fast filter hits.
            black_box(orient2d_exact([0.0, 0.0], [1.0, 0.0], [0.0, 1.0]));
            black_box(incircle2d_exact(
                [1.0, 0.0],
                [0.0, 1.0],
                [-1.0, 0.0],
                [0.0, 0.0],
            ));
            black_box(orient3d_exact(
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0],
            ));
            black_box(insphere3d_exact(
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0],
                [0.5, 0.5, 0.5],
            ));

            // Worst-case Stage D exact fallbacks (collinear / cocircular / coplanar / cospherical + 1 ULP).
            black_box(orient2d_exact([0.5, 0.5], [12.0, 12.0], [24.0, 24.0 + eps]));
            black_box(incircle2d_exact(
                [1e6 + 5.0, 1e6],
                [1e6 + 3.0, 1e6 + 4.0],
                [1e6 - 3.0, 1e6 + 4.0],
                [1e6, (1e6 - 5.0_f64).next_up()],
            ));
            black_box(orient3d_exact(
                [1e6, 1e6, 1e6],
                [1e6 + 3.0, 1e6 + 5.0, 1e6 + 7.0],
                [1e6 + 11.0, 1e6 + 13.0, 1e6 + 17.0],
                [1e6 + 14.0, 1e6 + 18.0, (1e6 + 24.0_f64).next_up()],
            ));
            black_box(insphere3d_exact(
                [1e6 + 3.0, 1e6, 1e6],
                [1e6, 1e6 + 3.0, 1e6],
                [1e6, 1e6, 1e6 + 3.0],
                [1e6 - 1.0, 1e6 - 2.0, 1e6 - 2.0],
                [1e6 + 2.0, 1e6 + 2.0, (1e6 + 1.0_f64).next_down()],
            ));

            // Van Oosterom–Strackee solid angle.
            black_box(triangle_solid_angle(
                [0.1, -0.2, 0.05],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ));
        },
    );

    assert_zero_allocs("U256 / I256 + exact i64 geometric determinants", || {
        let a = U256::mul_wide_u128(u128::MAX, u128::MAX - 7);
        let b = U256::from_u128(0xDEAD_BEEF_CAFE_BABE_1234_5678_9ABC_DEF0_u128);
        let _ = black_box(a.div_rem(b));

        let ia = I256::mul_wide_i128(i128::MIN, i128::MAX);
        let ib = I256::from_i128(-987_654_321_012_345_678_i128);
        let _ = black_box(ia.div_rem(ib));

        let _ = black_box(det2x2_sign_i64(i64::MIN, i64::MAX, i64::MAX, i64::MIN));
        let _ = black_box(det3x3_sign_i64([
            [i64::MAX, 1, -2],
            [-3, i64::MIN, 5],
            [7, -11, i64::MAX],
        ]));
        let _ = black_box(orient2d_i64(
            [i64::MAX, i64::MIN],
            [i64::MIN, i64::MAX],
            [0, 0],
        ));
        let _ = black_box(incircle2d_i64(
            [i64::MAX, 0],
            [0, i64::MAX],
            [-i64::MAX, 0],
            [0, i64::MIN],
        ));
        let _ = black_box(cmp_rational_i128(
            i128::MAX,
            i128::MIN,
            i128::MIN,
            i128::MAX,
        ));
    });

    assert_zero_allocs("QuadDouble arithmetic + all elementary functions", || {
        let x = QuadDouble::from(0.73);
        let y = QuadDouble::from(1.29);

        let _ = black_box(x + y);
        let _ = black_box(x - y);
        let _ = black_box(x * y);
        let _ = black_box(x / y);
        let _ = black_box(x.sqrt());
        let _ = black_box(x.cbrt());
        let _ = black_box(x.exp());
        let _ = black_box(x.exp2());
        let _ = black_box(x.exp_m1());
        let _ = black_box(y.ln());
        let _ = black_box(x.ln_1p());
        let _ = black_box(y.log2());
        let _ = black_box(y.log10());
        let _ = black_box(y.powf(x));
        let _ = black_box(x.sin_cos());
        let _ = black_box(x.tan());
        let _ = black_box(x.atan());
        let _ = black_box(x.atan2(y));
        let _ = black_box(x.asin());
        let _ = black_box(x.acos());
        let _ = black_box(x.sinh_cosh());
        let _ = black_box(x.tanh());
        let _ = black_box(x.asinh());
        let _ = black_box(y.acosh());
        let _ = black_box(x.atanh());
    });
}

#[test]
fn quad_double_branchless_real_60_digit_and_zero_alloc() {
    use broomstick_core::{BranchlessReal, DoubleDouble};

    fn compact_branchless_kernel<T: BranchlessReal>(x: T, y: T) -> T {
        let eps = 1.0e-3;
        let c = x.smooth_clamp(x.constant_like(-2.0), x.constant_like(2.0), eps);
        let (sp, sig) = c.softplus_sigmoid();
        let (le, led) = (c * x.constant_like(4.0)).limexp_with_deriv(3.0);
        let (s, co) = (y * x.constant_like(0.5)).sin_cos();

        let blend = T::select(
            x.gt(y),
            sp * sig + le * x.constant_like(1.0e-2),
            led * x.constant_like(1.0e-2),
        );

        blend + s.smooth_max(co, eps) + (x - y).smooth_abs(eps)
    }

    let x = 0.75_f64;
    let y = -0.35_f64;

    let v_dd = compact_branchless_kernel(DoubleDouble::from(x), DoubleDouble::from(y));
    let v_qd = compact_branchless_kernel(QuadDouble::from(x), QuadDouble::from(y));

    let diff_dd_qd = (v_qd - QuadDouble::from(v_dd)).abs().to_f64();
    assert!(
        diff_dd_qd < 1.0e-30,
        "QuadDouble vs DoubleDouble BranchlessReal mismatch: {diff_dd_qd:e}"
    );

    // Verify 60-digit exact identity on QuadDouble softplus_sigmoid:
    // softplus(x) - softplus(-x) == x and sigmoid(x) + sigmoid(-x) == 1.
    let q = QuadDouble::from(1.25);
    let (sp_pos, sig_pos) = q.softplus_sigmoid();
    let (sp_neg, sig_neg) = (-q).softplus_sigmoid();

    assert!(((sp_pos - sp_neg) - q).abs().to_f64() < 1.0e-60);
    assert!(((sig_pos + sig_neg) - QuadDouble::ONE).abs().to_f64() < 1.0e-60);

    // Verify zero heap allocations through the generic BranchlessReal path.
    assert_zero_allocs("QuadDouble generic BranchlessReal kernel", || {
        let _ = black_box(compact_branchless_kernel(
            QuadDouble::from(x),
            QuadDouble::from(y),
        ));
    });
}

#[test]
fn int256_gcd_cmp_mul_rounding_and_vec_predicates() {
    use core::cmp::Ordering;

    use broomstick_exact::{dot_diff_exact, orient3d_vec_exact};

    let a = U256::mul_wide_u128(1_000_000_007, 42);
    let b = U256::mul_wide_u128(1_000_000_007, 98);
    assert_eq!(U256::gcd(a, b), U256::mul_wide_u128(1_000_000_007, 14));
    assert_eq!(U256::gcd(U256::ZERO, U256::ZERO), U256::ZERO);

    // 512-bit exact product comparison near U256::MAX.
    let m = U256::MAX;
    let m1 = m - U256::ONE;
    assert_eq!(U256::cmp_mul(m, m1, m1, m), Ordering::Equal);
    assert_eq!(U256::cmp_mul(m, m, m1, m), Ordering::Greater);

    let big = I256::from_i128(1_i128 << 120);
    assert_eq!(I256::cmp_mul(-big, big, big, -big), Ordering::Equal);
    assert_eq!(I256::cmp_mul(-big, big, big, big), Ordering::Less);

    // Exact floor and half-integer rounding modes.
    let den2 = U256::from_u64(2);
    assert_eq!(
        I256::from_i64(-1).div_floor(I256::from_i64(2)),
        Some(I256::from_i64(-1))
    );
    assert_eq!(I256::from_i64(-1).div_floor_half_up(den2), Some(I256::ZERO));
    assert_eq!(I256::from_i64(1).div_floor_half_up(den2), Some(I256::ONE));
    assert_eq!(
        I256::from_i64(-1).div_round_half_away(den2),
        Some(I256::NEG_ONE)
    );
    assert_eq!(
        I256::from_i64(1).div_round_nearest_even(den2),
        Some(I256::ZERO)
    );
    assert_eq!(
        I256::from_i64(3).div_round_nearest_even(den2),
        Some(I256::from_i64(2))
    );

    // Exact 3D vector orientation & shifted dot product under 1-ULP perturbation.
    let o0 = orient3d_vec_exact(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    );
    assert!(o0 > 0.0);

    let o_coplanar = orient3d_vec_exact(
        [1e6, 1e6, 1e6],
        [1e6 + 1.0, 1e6 + 2.0, 1e6 + 3.0],
        [1e6 + 2.0, 1e6 + 4.0, 1e6 + 6.0],
        [1.0, 1.0, 1.0],
    );
    assert_eq!(o_coplanar, 0.0);

    let eps = f64::EPSILON;
    let d_exact = dot_diff_exact([1.0, 1.0 + eps, 0.0], [0.0, 0.0, 0.0], [1.0, -1.0, 0.0]);
    assert!(d_exact < 0.0);
    assert_eq!(
        dot_diff_exact([1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, -1.0, 0.0]),
        0.0
    );
}

#[test]
fn i256_cmp_const_to_u128_div_u256_and_const_fn_parity() {
    use broomstick_exact::det2x2_sign_i128;

    const BIT_TEST: U256 = U256::ZERO
        .with_bit_set(0)
        .with_bit_set(128)
        .with_bit_set(255);
    const POW2_255: U256 = U256::ZERO.with_bit_set(255);
    const POW2_255_PLUS_1: U256 = POW2_255.wrapping_add(U256::ONE);

    const MUL_CHECK: Option<U256> = U256::from_u64(1_000_000_007).checked_mul(U256::from_u64(42));
    const DIV_CHECK: (U256, U256) = U256::from_u64(100).div_rem(U256::from_u64(7));
    const IMUL_CHECK: Option<I256> = I256::from_i64(-13).checked_mul(I256::from_i64(29));
    const IDIV_CHECK: (I256, I256) = I256::from_i64(-100).div_rem(I256::from_i64(7));
    const IFLOOR_CHECK: Option<I256> = I256::from_i64(-1).div_floor(I256::from_i64(2));
    const IHALF_UP: Option<I256> = I256::from_i64(-1).div_floor_half_up(U256::from_u64(2));
    const IHALF_AWAY: Option<I256> = I256::from_i64(-1).div_round_half_away(U256::from_u64(2));
    const IHALF_EVEN: Option<I256> = I256::from_i64(3).div_round_nearest_even(U256::from_u64(2));
    const DET2_64: i8 = det2x2_sign_i64(3, 2, 1, 5);
    const DET2_128: i8 = det2x2_sign_i128(i128::MAX, i128::MAX - 1, i128::MAX - 2, i128::MAX - 1);
    const DET3_64: i8 = det3x3_sign_i64([[1, 0, 0], [0, 1, 0], [0, 0, 1]]);
    const ORI2_64: i8 = orient2d_i64([0, 0], [1, 0], [0, 1]);
    const INC2_64: i8 = incircle2d_i64([1, 0], [0, 1], [-1, 0], [0, 0]);
    const RAT_CMP: Ordering = cmp_rational_i128(-3, 4, -2, 3);
    const RAT_TRY: Result<Ordering, broomstick_exact::ExactError> =
        try_cmp_rational_i128(1, 0, 1, 2);

    // P0 #1: I256::cmp_const must compare signed limbs[3] properly.
    assert_eq!(I256::NEG_ONE.cmp_const(I256::ONE), Ordering::Less);
    assert_eq!(I256::ONE.cmp_const(I256::NEG_ONE), Ordering::Greater);
    assert_eq!(I256::MIN.cmp_const(I256::MAX), Ordering::Less);
    assert_eq!(I256::MAX.cmp_const(I256::MIN), Ordering::Greater);
    assert_eq!(I256::MIN.cmp_const(I256::NEG_ONE), Ordering::Less);
    assert_eq!(I256::from_i64(-2).cmp_const(I256::NEG_ONE), Ordering::Less);
    assert_eq!(I256::NEG_ONE.cmp_const(I256::ZERO), Ordering::Less);
    assert_eq!(I256::ZERO.cmp_const(I256::NEG_ONE), Ordering::Greater);
    assert_eq!(I256::MIN.cmp_const(I256::MIN), Ordering::Equal);

    // P0 #2: I256::to_u128_saturating and to_u128_checked on negative values.
    assert_eq!(I256::NEG_ONE.to_u128_saturating(), 0);
    assert_eq!(I256::MIN.to_u128_saturating(), 0);
    assert_eq!(I256::NEG_ONE.to_u128_checked(), None);
    assert_eq!(I256::MIN.to_u128_checked(), None);
    assert_eq!(I256::ZERO.to_u128_saturating(), 0);
    assert_eq!(I256::ZERO.to_u128_checked(), Some(0));
    assert_eq!(I256::from_u128(u128::MAX).to_u128_saturating(), u128::MAX);
    assert_eq!(
        I256::from_u128(u128::MAX).to_u128_checked(),
        Some(u128::MAX)
    );
    assert_eq!(I256::MAX.to_u128_saturating(), u128::MAX);
    assert_eq!(I256::MAX.to_u128_checked(), None);

    // U256::with_bit_set & const evaluation across all newly constified APIs.
    assert!(BIT_TEST.bit(0));
    assert!(BIT_TEST.bit(128));
    assert!(BIT_TEST.bit(255));
    assert_eq!(BIT_TEST.with_bit_set(256), BIT_TEST);

    assert_eq!(MUL_CHECK, Some(U256::from_u64(42_000_000_294)));
    assert_eq!(DIV_CHECK, (U256::from_u64(14), U256::from_u64(2)));
    assert_eq!(IMUL_CHECK, Some(I256::from_i64(-377)));
    assert_eq!(IDIV_CHECK, (I256::from_i64(-14), I256::from_i64(-2)));
    assert_eq!(IFLOOR_CHECK, Some(I256::NEG_ONE));
    assert_eq!(IHALF_UP, Some(I256::ZERO));
    assert_eq!(IHALF_AWAY, Some(I256::NEG_ONE));
    assert_eq!(IHALF_EVEN, Some(I256::from_i64(2)));
    assert_eq!(DET2_64, 1);
    assert_eq!(DET2_128, 1);
    assert_eq!(DET3_64, 1);
    assert_eq!(ORI2_64, 1);
    assert_eq!(INC2_64, 1);
    assert_eq!(RAT_CMP, Ordering::Less);
    assert_eq!(RAT_TRY, Err(broomstick_exact::ExactError::DivisionByZero));

    // I256::checked_div_rem_u256 and div_floor_u256 including den >= 2^255.
    assert_eq!(I256::ONE.checked_div_rem_u256(U256::ZERO), None);
    assert_eq!(I256::ONE.div_floor_u256(U256::ZERO), None);

    assert_eq!(
        I256::MIN.checked_div_rem_u256(U256::ONE),
        Some((I256::MIN, I256::ZERO))
    );
    assert_eq!(I256::MIN.div_floor_u256(U256::ONE), Some(I256::MIN));

    assert_eq!(
        I256::MIN.checked_div_rem_u256(POW2_255),
        Some((I256::NEG_ONE, I256::ZERO))
    );
    assert_eq!(I256::MIN.div_floor_u256(POW2_255), Some(I256::NEG_ONE));

    assert_eq!(
        I256::MIN.checked_div_rem_u256(POW2_255_PLUS_1),
        Some((I256::ZERO, I256::MIN))
    );
    assert_eq!(
        I256::MIN.div_floor_u256(POW2_255_PLUS_1),
        Some(I256::NEG_ONE)
    );
    assert_eq!(I256::MIN.div_floor_u256(U256::MAX), Some(I256::NEG_ONE));

    assert_eq!(
        I256::MAX.checked_div_rem_u256(POW2_255),
        Some((I256::ZERO, I256::MAX))
    );
    assert_eq!(I256::MAX.div_floor_u256(POW2_255), Some(I256::ZERO));
    assert_eq!(I256::NEG_ONE.div_floor_u256(U256::MAX), Some(I256::NEG_ONE));
    assert_eq!(I256::ZERO.div_floor_u256(U256::MAX), Some(I256::ZERO));

    // det2x2_sign_i128 fast path (< 2^63) and slow path (>= 2^63, i128::MIN/MAX).
    assert_eq!(det2x2_sign_i128(10, 3, 20, 6), 0);
    assert_eq!(det2x2_sign_i128(10, 3, 20, 7), 1);
    assert_eq!(det2x2_sign_i128(10, 3, 20, 5), -1);
    assert_eq!(
        det2x2_sign_i128(1_i128 << 63, 1_i128 << 63, 1_i128 << 63, 1_i128 << 63),
        0
    );
    assert_eq!(
        det2x2_sign_i128(i128::MIN, i128::MAX, i128::MAX, i128::MIN),
        1
    );
    assert_eq!(
        det2x2_sign_i128(i128::MAX, i128::MIN, i128::MIN, i128::MAX),
        -1
    );

    // cmp_rational_i128 fast path (< 2^63) and slow path with negative denominators.
    assert_eq!(cmp_rational_i128(1, -2, -1, 2), Ordering::Equal);
    assert_eq!(cmp_rational_i128(1, -3, 1, -2), Ordering::Greater);
    assert_eq!(
        cmp_rational_i128(i128::MAX, i128::MIN, i128::MAX - 1, i128::MIN),
        Ordering::Less
    );
}

#[test]
fn solid_angle_and_vec_predicates_handle_extreme_and_mixed_scales() {
    use core::f64::consts::{FRAC_PI_2, TAU};

    use broomstick_exact::{dot_diff_exact, orient3d_vec_exact};

    // P0 solid angle accuracy at extreme scales 1e200 and 1e-200.
    for &scale in &[1e200_f64, 1e-200_f64] {
        let a = [scale, 0.0, 0.0];
        let b = [0.0, scale, 0.0];
        let c = [0.0, 0.0, scale];

        let omega = triangle_solid_angle([0.0, 0.0, 0.0], a, b, c);
        assert!(
            (omega - FRAC_PI_2).abs() < 1e-15,
            "scale={scale:e}: expected FRAC_PI_2, got {omega}"
        );

        let omega_rev = triangle_solid_angle([0.0, 0.0, 0.0], a, c, b);
        assert!(
            (omega_rev + FRAC_PI_2).abs() < 1e-15,
            "scale={scale:e}: expected -FRAC_PI_2, got {omega_rev}"
        );

        // Coplanar observation point must be strictly 0.0.
        assert_eq!(
            triangle_solid_angle([0.5 * scale, 0.5 * scale, 0.0], a, b, c),
            0.0
        );

        // Near-coplanar observation point projecting strictly inside triangle -> ±2π.
        let eps = scale * 1e-12;
        let p_below = [0.25 * scale, 0.25 * scale, 0.5 * scale - eps];
        let p_above = [0.25 * scale, 0.25 * scale, 0.5 * scale + eps];

        let omega_below = triangle_solid_angle(p_below, a, b, c);
        let omega_above = triangle_solid_angle(p_above, a, b, c);

        assert!(
            omega_below > TAU - 1e-9 && omega_below <= TAU,
            "scale={scale:e}: expected near +2pi, got {omega_below}"
        );
        assert!(
            (-TAU..-TAU + 1e-9).contains(&omega_above),
            "scale={scale:e}: expected near -2pi, got {omega_above}"
        );
    }

    // 1-ULP near-coplanar triangle sign parity at unit scale.
    let a = [1.0, 0.0, 0.0];
    let b = [0.0, 1.0, 0.0];
    let c = [0.0, 0.0, 1.0];
    let p_in_above = [0.25, 0.25, 0.5_f64.next_up()];
    let p_in_below = [0.25, 0.25, 0.5_f64.next_down()];

    assert!(triangle_solid_angle(p_in_below, a, b, c) > TAU - 1e-12);
    assert!(triangle_solid_angle(p_in_above, a, b, c) < -TAU + 1e-12);

    // P1 mixed extreme scales (1e-200 vertices with 1e200 dir and vice versa).
    let s_lo = 1e-200_f64;
    let s_hi = 1e200_f64;

    assert!(
        orient3d_vec_exact(
            [0.0, 0.0, 0.0],
            [s_lo, 0.0, 0.0],
            [0.0, s_lo, 0.0],
            [0.0, 0.0, s_hi],
        ) > 0.0
    );
    assert!(
        orient3d_vec_exact(
            [0.0, 0.0, 0.0],
            [s_lo, 0.0, 0.0],
            [0.0, s_lo, 0.0],
            [0.0, 0.0, -s_hi],
        ) < 0.0
    );

    // Adversarial mixed-scale case where naive fast filter drops underflowing `adxbdy`!
    // (b - a) x (c - a) = (-2e-400, 1e-400, 2e-400); dot with (0, 1e200, -1e200) = -1e-200 < 0.
    assert!(
        orient3d_vec_exact(
            [0.0, 0.0, 0.0],
            [s_lo, 0.0, s_lo],
            [s_lo, 2.0 * s_lo, 0.0],
            [0.0, s_hi, -s_hi],
        ) < 0.0
    );

    // Exact coplanarity and 1-ULP perturbation at mixed 1e-200 / 1e200 scales.
    assert_eq!(
        orient3d_vec_exact(
            [0.0, 0.0, 0.0],
            [s_lo, s_lo, 0.0],
            [0.0, s_lo, s_lo],
            [s_hi, 0.0, -s_hi],
        ),
        0.0
    );
    assert!(
        orient3d_vec_exact(
            [0.0, 0.0, 0.0],
            [s_lo, s_lo, 0.0],
            [0.0, s_lo, s_lo],
            [s_hi, 0.0, (-s_hi).next_up()],
        ) > 0.0
    );

    // dot_diff_exact at mixed 1e-200 / 1e200 scales including near-orthogonality.
    assert_eq!(
        dot_diff_exact([s_lo, s_lo, 0.0], [0.0, 0.0, 0.0], [s_hi, -s_hi, 0.0]),
        0.0
    );
    assert!(
        dot_diff_exact(
            [s_lo.next_up(), s_lo, 0.0],
            [0.0, 0.0, 0.0],
            [s_hi, -s_hi, 0.0],
        ) > 0.0
    );
    assert!(
        dot_diff_exact(
            [s_lo, s_lo.next_up(), 0.0],
            [0.0, 0.0, 0.0],
            [s_hi, -s_hi, 0.0],
        ) < 0.0
    );
    assert!(dot_diff_exact([s_hi, 0.0, 0.0], [0.0, 0.0, 0.0], [s_lo, 0.0, 0.0]) > 0.0);

    // Right-handed tetrahedron Jacobian sign convention check on orient3d_exact.
    let tet_a = [0.0, 0.0, 0.0];
    let tet_b = [1.0, 0.0, 0.0];
    let tet_c = [0.0, 1.0, 0.0];
    let tet_d = [0.0, 0.0, 1.0];
    assert!(orient3d_exact(tet_b, tet_c, tet_d, tet_a) > 0.0);
    assert!(orient3d_exact(tet_a, tet_b, tet_c, tet_d) < 0.0);
}
