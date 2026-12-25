use broomstick_differentiation::{Dual, Jet, jacobian, jacobian_forward};

/// Minimal complex arithmetic for complex-step derivative verification
/// (`f'(x) ≈ Im(f(x + i*h)) / h` with `h = 1e-30`, free of subtractive cancellation).
#[derive(Clone, Copy)]
struct C(f64, f64);

impl C {
    fn add(self, o: Self) -> Self {
        Self(self.0 + o.0, self.1 + o.1)
    }

    fn mul(self, o: Self) -> Self {
        Self(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }

    fn div(self, o: Self) -> Self {
        let d = o.0 * o.0 + o.1 * o.1;
        Self(
            (self.0 * o.0 + self.1 * o.1) / d,
            (self.1 * o.0 - self.0 * o.1) / d,
        )
    }

    fn exp(self) -> Self {
        let e = self.0.exp();
        Self(e * self.1.cos(), e * self.1.sin())
    }

    fn ln(self) -> Self {
        Self(self.0.hypot(self.1).ln(), self.1.atan2(self.0))
    }

    fn sin(self) -> Self {
        Self(self.0.sin() * self.1.cosh(), self.0.cos() * self.1.sinh())
    }

    fn cos(self) -> Self {
        Self(self.0.cos() * self.1.cosh(), -self.0.sin() * self.1.sinh())
    }

    fn sqrt(self) -> Self {
        let r = self.0.hypot(self.1);
        let u = r.midpoint(self.0).sqrt();
        let v = self.1 / (2.0 * u);
        Self(u, v)
    }
}

fn complex_step(f: impl Fn(C) -> C, x: f64) -> (f64, f64) {
    let h = 1e-30;
    let out = f(C(x, h));
    (out.0, out.1 / h)
}

#[test]
fn dual_matches_complex_step_oracle_across_elementary_compositions() {
    let points = [-1.7_f64, -0.45, 0.2, 0.85, 1.6, 2.4];

    for x in points {
        // Composition 1: exp(sin(x)) / sqrt(x^2 + 1) + ln(x^2 + 2) * cos(x).
        let dual_out = {
            let t = Dual::variable(x);
            t.sin().exp() / (t * t + 1.0).sqrt() + (t * t + 2.0).ln() * t.cos()
        };

        let (val, deriv) = complex_step(
            |z| {
                let z2 = z.mul(z);
                let num = z.sin().exp();
                let den = z2.add(C(1.0, 0.0)).sqrt();
                let term2 = z2.add(C(2.0, 0.0)).ln().mul(z.cos());
                num.div(den).add(term2)
            },
            x,
        );

        assert!((dual_out.value() - val).abs() <= 1e-14 * val.abs().max(1.0));
        assert!(
            (dual_out.tangent() - deriv).abs() <= 1e-13 * deriv.abs().max(1.0),
            "x={x}: dual={}, oracle={deriv}",
            dual_out.tangent()
        );
    }
}

#[test]
fn jet_forward_jacobian_matches_central_finite_differences_and_chain_rule() {
    let eval = |x: &[Dual<f64>]| -> [Dual<f64>; 3] {
        let [a, b, c] = [x[0], x[1], x[2]];
        [
            a.hypot(b) + c.tanh(),
            (a * b).exp() * (c.atan() + 2.0),
            a.atan2(b) + c.powi(3) - (a * a + 1.0).ln(),
        ]
    };

    let point = [1.2_f64, -0.7, 0.5];

    let (val_ad, j_ad) = jacobian_forward(
        |[a, b, c]: [Jet<f64, 3>; 3]| {
            [
                a.hypot(b) + c.tanh(),
                (a * b).exp() * (c.atan() + 2.0),
                a.atan2(b) + c.powi(3) - (a * a + 1.0).ln(),
            ]
        },
        point,
    );

    // Compare against 1D Dual directional derivatives along each basis vector.
    for col in 0..point.len() {
        let seeded: Vec<Dual<f64>> = (0..point.len())
            .map(|i| Dual::new(point[i], if i == col { 1.0 } else { 0.0 }))
            .collect();
        let out = eval(&seeded);

        for (row, (ad_val, ad_row)) in val_ad.iter().zip(j_ad.iter()).enumerate() {
            assert!((ad_val - out[row].value()).abs() <= 1e-14);
            assert!(
                (ad_row[col] - out[row].tangent()).abs() <= 1e-13,
                "row={row}, col={col}"
            );
        }
    }

    // Compare against finite-difference Jacobian.
    let j_fd = jacobian(
        |[a, b, c]: [f64; 3]| {
            [
                a.hypot(b) + c.tanh(),
                (a * b).exp() * (c.atan() + 2.0),
                a.atan2(b) + c.powi(3) - (a * a + 1.0).ln(),
            ]
        },
        point,
        [1e-6; 3],
    )
    .unwrap();

    for row in 0..3 {
        for col in 0..3 {
            let got = j_ad[row][col];
            let approx = j_fd[row][col];

            assert!(
                (got - approx).abs() <= 1e-8 * got.abs().max(1.0),
                "row={row}, col={col}: ad={got}, fd={approx}"
            );
        }
    }
}
