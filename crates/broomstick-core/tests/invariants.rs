use broomstick_core::compensated::DoubleDouble;
use broomstick_core::poly::{compensated_horner, cubic_roots, quadratic_roots};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        // Uniform in (-1, 1).
        let bits = (self.next_u64() >> 11) as f64 * (1.0 / (1_u64 << 53) as f64);
        2.0 * bits - 1.0
    }
}

fn poly_condition(coeffs: &[f64], x: f64) -> f64 {
    let ax = x.abs();
    let mut acc = 0.0;

    for &c in coeffs.iter().rev() {
        acc = acc * ax + c.abs();
    }

    acc
}

#[test]
fn double_double_field_identities_hold_to_quad_like_precision() {
    let mut rng = Rng(0x1122_3344_5566_7788);

    for _ in 0..200 {
        let a = DoubleDouble::from(rng.unit() * 100.0) + DoubleDouble::from(rng.unit() * 1e-16);
        let b =
            DoubleDouble::from(rng.unit() * 100.0 + 0.5) + DoubleDouble::from(rng.unit() * 1e-16);

        let roundtrip_add = (a + b) - b;
        let add_err = (roundtrip_add - a).abs().rounded();
        let add_scale = (a.abs() + b.abs()).rounded().max(1.0);

        assert!(add_err <= 1e-29 * add_scale, "add_err={add_err:e}");

        let roundtrip_mul = (a * b) / b;
        let mul_err = (roundtrip_mul - a).abs().rounded();

        assert!(
            mul_err <= 1e-29 * a.abs().rounded().max(1.0),
            "mul_err={mul_err:e}"
        );

        let pos = a.abs() + DoubleDouble::from(1e-6);
        let root = pos.sqrt();
        let sq_err = (root * root - pos).abs().rounded();

        assert!(sq_err <= 1e-29 * pos.rounded(), "sq_err={sq_err:e}");
    }
}

#[test]
fn quadratic_and_cubic_roots_are_sorted_and_satisfy_backward_error_bounds() {
    let mut rng = Rng(0xA5A5_5A5A_1234_5678);

    for _ in 0..300 {
        let scale = 10.0_f64.powi((rng.next_u64() % 41) as i32 - 20);
        let a = (rng.unit() * 2.0) * scale;
        let b = (rng.unit() * 2.0) * scale;
        let c = (rng.unit() * 2.0) * scale;
        let d = (rng.unit() * 2.0) * scale;

        if a == 0.0 {
            continue;
        }

        let q_roots: Vec<f64> = quadratic_roots(a, b, c).into_iter().collect();

        for w in q_roots.windows(2) {
            assert!(
                w[0] < w[1],
                "quadratic roots not strictly sorted: {q_roots:?}"
            );
        }

        for r in q_roots {
            assert!(r.is_finite());
            let res = compensated_horner(&[c, b, a], r).abs();
            let cond = poly_condition(&[c, b, a], r);

            assert!(
                res <= 1e-13 * cond.max(f64::MIN_POSITIVE),
                "quadratic residual {res:e} > 1e-13 * {cond:e} for ({a:e}, {b:e}, {c:e}) at {r:e}"
            );
        }

        let c_roots: Vec<f64> = cubic_roots(a, b, c, d).into_iter().collect();

        assert!(
            !c_roots.is_empty(),
            "real cubic must have at least one real root"
        );

        for w in c_roots.windows(2) {
            assert!(w[0] < w[1], "cubic roots not strictly sorted: {c_roots:?}");
        }

        for r in c_roots {
            assert!(r.is_finite());
            let res = compensated_horner(&[d, c, b, a], r).abs();
            let cond = poly_condition(&[d, c, b, a], r);

            assert!(
                res <= 1e-11 * cond.max(f64::MIN_POSITIVE),
                "cubic residual {res:e} > 1e-11 * {cond:e} for ({a:e}, {b:e}, {c:e}, {d:e}) at {r:e}"
            );
        }
    }

    // Planted well-separated real roots across wide scales.
    for exp in [-30_i32, 0, 30] {
        let s = 2.0_f64.powi(exp);
        let expected = [-3.25 * s, 0.5 * s, 4.75 * s];
        let b = -(expected[0] + expected[1] + expected[2]);
        let c = expected[0] * expected[1] + expected[1] * expected[2] + expected[2] * expected[0];
        let d = -(expected[0] * expected[1] * expected[2]);
        let found: Vec<f64> = cubic_roots(1.0, b, c, d).into_iter().collect();

        assert_eq!(found.len(), 3);

        for (got, want) in found.iter().zip(expected.iter()) {
            assert!(
                (got - want).abs() <= 1e-12 * want.abs(),
                "exp={exp}: got {got:e}, expected {want:e}"
            );
        }
    }
}
