//! Barycentric Lagrange interpolation on Chebyshev nodes of the second kind
//! (Chebyshev–Lobatto nodes) with analytic derivatives and exact Clenshaw–Curtis
//! integration.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::poly::{chebyshev_eval_on, chebyshev_eval_with_deriv_on};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _, Magnitude as _};

use super::{Error, finite};

#[inline]
fn neumaier_add(sum: &mut f64, comp: &mut f64, term: f64) {
    let next = *sum + term;

    if next.is_finite() {
        *comp += if sum.abs() >= term.abs() {
            (*sum - next) + term
        } else {
            (term - next) + *sum
        };
    } else {
        *comp = 0.0;
    }

    *sum = next;
}

/// Spectral polynomial interpolant on `N >= 2` Chebyshev–Lobatto nodes over `[a, b]`.
///
/// Nodes are stored in ascending order:
/// $$x_j = \frac{a + b}{2} - \frac{b - a}{2}\cos\!\left(\frac{\pi j}{N - 1}\right), \quad j = 0, \dots, N - 1.$$
///
/// Evaluation uses the numerically stable second-kind barycentric Lagrange
/// formula in $O(N)$ time with zero heap allocation, analytic derivatives use
/// the Schneider–Werner barycentric derivative formula (with compensated
/// Chebyshev Clenshaw fallback near exact nodes), and [`Self::integrate`]
/// computes the exact Clenshaw–Curtis integral of the interpolant.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ChebyshevCurve {
    domain: (f64, f64),
    values: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(skip))]
    nodes_unit: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(skip))]
    coeffs: Vec<f64>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for ChebyshevCurve {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "ChebyshevCurve")]
        struct Wire {
            domain: (f64, f64),
            values: Vec<f64>,
        }

        let wire = Wire::deserialize(deserializer)?;

        Self::from_values(wire.domain.0, wire.domain.1, wire.values)
            .map_err(serde::de::Error::custom)
    }
}

/// Unit Chebyshev–Lobatto node `t_j = -cos(π * j / (n - 1))` in `[-1, 1]`.
#[inline]
fn unit_node(j: usize, n: usize) -> f64 {
    if j == 0 {
        -1.0
    } else if j + 1 == n {
        1.0
    } else {
        -(core::f64::consts::PI * (j as f64) / ((n - 1) as f64)).cos()
    }
}

/// Map `t ∈ [-1, 1]` into `[a, b]` without losing endpoint exactness.
#[inline]
fn map_from_unit(a: f64, b: f64, t: f64) -> f64 {
    let mid = a.midpoint(b);
    let half = 0.5 * (b - a);

    t.mul_add(half, mid).clamp(a, b)
}

/// Compute exact Chebyshev expansion coefficients `[c_0, ..., c_{n-1}]` from
/// values at ascending Chebyshev–Lobatto nodes `t_j = -cos(π * j / (n - 1))`
/// via the Type-I discrete cosine transform (DCT-I).
fn compute_chebyshev_coeffs(values: &[f64]) -> Vec<f64> {
    let n = values.len();
    let m = n - 1;
    let m_f = m as f64;
    let mut coeffs = vec![0.0_f64; n];

    for (k, slot) in coeffs.iter_mut().enumerate() {
        // Because nodes are t_j = -cos(π*j/m), T_k(t_j) = (-1)^k * cos(π*k*j/m).
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;

        for (j, &fj) in values.iter().enumerate() {
            let weight = if j == 0 || j == m { 0.5 } else { 1.0 };
            let angle = core::f64::consts::PI * ((k * j) as f64) / m_f;

            neumaier_add(&mut sum, &mut comp, weight * fj * angle.cos());
        }

        let scale = if k == 0 || k == m {
            1.0 / m_f
        } else {
            2.0 / m_f
        };

        *slot = sign * scale * (sum + comp);
    }

    coeffs
}

impl ChebyshevCurve {
    /// Sample `f` at `count >= 2` ascending Chebyshev–Lobatto nodes on `[a, b]`.
    ///
    /// # Errors
    ///
    /// Rejects `count < 2`, non-finite or non-increasing bounds `[a, b]`,
    /// overflowing spans, or any non-finite sample produced by `f`.
    pub fn from_fn(
        a: f64,
        b: f64,
        count: usize,
        mut f: impl FnMut(f64) -> f64,
    ) -> Result<Self, Error> {
        if count < 2 {
            return Err(Error::TooFewKnots { axis: 0, count });
        }

        validate_domain(a, b)?;

        let mut values = Vec::with_capacity(count);

        for j in 0..count {
            let x = map_from_unit(a, b, unit_node(j, count));
            let y = f(x);

            if !y.is_finite() {
                return Err(Error::NonFiniteSample { index: j });
            }

            values.push(y);
        }

        Self::from_values(a, b, values)
    }

    /// Construct from precomputed values ordered at ascending Chebyshev–Lobatto
    /// nodes $x_j = \frac{a+b}{2} - \frac{b-a}{2}\cos(\frac{\pi j}{N-1})$.
    ///
    /// # Errors
    ///
    /// Rejects fewer than two values, invalid bounds `[a, b]`, or non-finite samples.
    pub fn from_values(a: f64, b: f64, values: Vec<f64>) -> Result<Self, Error> {
        if values.len() < 2 {
            return Err(Error::TooFewKnots {
                axis: 0,
                count: values.len(),
            });
        }

        validate_domain(a, b)?;

        if let Some(index) = values.iter().position(|v| !v.is_finite()) {
            return Err(Error::NonFiniteSample { index });
        }

        let n = values.len();
        let nodes_unit: Vec<f64> = (0..n).map(|j| unit_node(j, n)).collect();
        let coeffs = compute_chebyshev_coeffs(&values);

        Ok(Self {
            domain: (a, b),
            values,
            nodes_unit,
            coeffs,
        })
    }

    /// Inclusive `(a, b)` domain of the interpolant.
    #[inline]
    pub const fn domain(&self) -> (f64, f64) {
        self.domain
    }

    /// Number of Chebyshev–Lobatto nodes (`N >= 2`).
    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Always `false` since a valid `ChebyshevCurve` has at least two nodes.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Borrow the node sample values in ascending coordinate order.
    #[inline]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Borrow the Chebyshev polynomial series coefficients `[c_0, ..., c_{N-1}]`
    /// representing $p(t) = \sum_{k=0}^{N-1} c_k T_k(t)$ on $t \in [-1, 1]$.
    #[inline]
    pub fn coefficients(&self) -> &[f64] {
        &self.coeffs
    }

    /// Compute the ascending Chebyshev–Lobatto abscissae on `[a, b]`.
    pub fn nodes(&self) -> Vec<f64> {
        let (a, b) = self.domain;

        self.nodes_unit
            .iter()
            .map(|&t| map_from_unit(a, b, t))
            .collect()
    }

    /// Evaluate the interpolant at `x ∈ [a, b]` via barycentric Lagrange
    /// interpolation in $O(N)$ time and zero heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] for non-finite coordinates or results, and
    /// [`Error::Outside`] when `x` lies outside `[a, b]`.
    pub fn sample(&self, x: f64) -> Result<f64, Error> {
        let (a, b) = self.domain;

        if !x.is_finite() {
            return Err(Error::NonFinite);
        }

        if x < a || x > b {
            return Err(Error::Outside);
        }

        let t = ((x - a) - (b - x)) / (b - a);
        let n = self.values.len();
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;

        for j in 0..n {
            let diff = t - self.nodes_unit[j];

            if diff == 0.0 {
                return Ok(self.values[j]);
            }

            let mut w = if j % 2 == 0 { 1.0 } else { -1.0 };

            if j == 0 || j + 1 == n {
                w *= 0.5;
            }

            let term = w / diff;

            num += term * self.values[j];
            den += term;
        }

        let val = num / den;

        if val.is_finite() {
            Ok(val)
        } else {
            finite(chebyshev_eval_on(&self.coeffs, a, b, x))
        }
    }

    /// Evaluate the interpolant and its exact analytic derivative `(p(x), p'(x))`
    /// at `x ∈ [a, b]` in $O(N)$ time without heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] for non-finite coordinates or results, and
    /// [`Error::Outside`] when `x` lies outside `[a, b]`.
    pub fn sample_with_slope(&self, x: f64) -> Result<(f64, f64), Error> {
        let (a, b) = self.domain;

        if !x.is_finite() {
            return Err(Error::NonFinite);
        }

        if x < a || x > b {
            return Err(Error::Outside);
        }

        let t = ((x - a) - (b - x)) / (b - a);
        let dt_dx = 2.0 / (b - a);
        let n = self.values.len();

        // Check if `t` coincides with (or lies extremely close to) a node.
        for j in 0..n {
            let diff = t - self.nodes_unit[j];

            if diff.abs() <= 1.0e-7 {
                if diff == 0.0 {
                    let fk = self.values[j];
                    let wk = {
                        let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
                        if j == 0 || j + 1 == n {
                            0.5 * sign
                        } else {
                            sign
                        }
                    };
                    let mut acc = 0.0_f64;

                    for i in 0..n {
                        if i == j {
                            continue;
                        }

                        let mut wi = if i % 2 == 0 { 1.0 } else { -1.0 };

                        if i == 0 || i + 1 == n {
                            wi *= 0.5;
                        }

                        acc += (wi / (self.nodes_unit[j] - self.nodes_unit[i]))
                            * (fk - self.values[i]);
                    }

                    let dp_dt = -acc / wk;

                    return Ok((fk, finite(dp_dt * dt_dx)?));
                }

                // Near-node: compensated Clenshaw avoids (p - f_k) / diff^2 cancellation.
                let (v, d) = chebyshev_eval_with_deriv_on(&self.coeffs, a, b, x);

                return Ok((finite(v)?, finite(d)?));
            }
        }

        let mut num = 0.0_f64;
        let mut den = 0.0_f64;

        for j in 0..n {
            let diff = t - self.nodes_unit[j];
            let mut w = if j % 2 == 0 { 1.0 } else { -1.0 };

            if j == 0 || j + 1 == n {
                w *= 0.5;
            }

            let term = w / diff;

            num += term * self.values[j];
            den += term;
        }

        let p = num / den;
        let mut dnum = 0.0_f64;

        for j in 0..n {
            let diff = t - self.nodes_unit[j];
            let mut w = if j % 2 == 0 { 1.0 } else { -1.0 };

            if j == 0 || j + 1 == n {
                w *= 0.5;
            }

            dnum += (w / (diff * diff)) * (p - self.values[j]);
        }

        let slope = (dnum / den) * dt_dx;

        Ok((finite(p)?, finite(slope)?))
    }

    /// Evaluate a batch of coordinates into `out` without heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SampleCount`] if `xs.len() != out.len()`, or any lookup
    /// error from [`Self::sample`].
    pub fn sample_many_into(&self, xs: &[f64], out: &mut [f64]) -> Result<(), Error> {
        if xs.len() != out.len() {
            return Err(Error::SampleCount {
                expected: xs.len(),
                actual: out.len(),
            });
        }

        for (&x, dst) in xs.iter().zip(out.iter_mut()) {
            *dst = self.sample(x)?;
        }

        Ok(())
    }

    /// Compute the exact Clenshaw–Curtis definite integral $\int_a^b p(x)\,dx$
    /// of the Chebyshev interpolant in $O(N)$ time without heap allocation.
    #[must_use]
    pub fn integrate(&self) -> f64 {
        let (a, b) = self.domain;
        let half_span = 0.5 * (b - a);
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;

        for (k, &ck) in self.coeffs.iter().enumerate().step_by(2) {
            let kf = k as f64;
            let weight = 2.0 / (1.0 - kf * kf);

            neumaier_add(&mut sum, &mut comp, ck * weight);
        }

        half_span * (sum + comp)
    }
}

fn validate_domain(a: f64, b: f64) -> Result<(), Error> {
    if !a.is_finite() {
        return Err(Error::NonFiniteKnot { axis: 0, index: 0 });
    }

    if !b.is_finite() {
        return Err(Error::NonFiniteKnot { axis: 0, index: 1 });
    }

    if b <= a {
        return Err(Error::NonIncreasing { axis: 0, index: 1 });
    }

    if !(b - a).is_finite() {
        return Err(Error::AxisTooWide { axis: 0 });
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chebyshev_curve_reproduces_analytic_values_derivatives_and_integrals() {
        let curve =
            ChebyshevCurve::from_fn(-1.0, 2.0, 25, |x| (1.2 * x).sin() + 0.5 * x.exp()).unwrap();

        assert_eq!(curve.domain(), (-1.0, 2.0));
        assert_eq!(curve.len(), 25);
        assert!(!curve.is_empty());

        for x in [-1.0_f64, -0.5, 0.0, 0.37, 1.25, 2.0] {
            let exact_v = (1.2 * x).sin() + 0.5 * x.exp();
            let exact_d = 1.2 * (1.2 * x).cos() + 0.5 * x.exp();
            let v = curve.sample(x).unwrap();
            let (v2, d) = curve.sample_with_slope(x).unwrap();

            assert!((v - exact_v).abs() <= 1e-13, "x={x}: {v} vs {exact_v}");
            assert!((v2 - exact_v).abs() <= 1e-13, "x={x}: {v2} vs {exact_v}");
            assert!((d - exact_d).abs() <= 1e-11, "x={x}: {d} vs {exact_d}");
        }

        // Exact Clenshaw-Curtis integral of sin(1.2*x) + 0.5*exp(x) on [-1, 2]:
        // [-cos(1.2*x)/1.2 + 0.5*exp(x)]_{-1}^{2}
        let exact_int = (-(2.4_f64).cos() / 1.2 + 0.5 * 2.0_f64.exp())
            - (-(-1.2_f64).cos() / 1.2 + 0.5 * (-1.0_f64).exp());
        let got_int = curve.integrate();

        assert!(
            (got_int - exact_int).abs() <= 1e-13,
            "got {got_int}, exact {exact_int}"
        );

        // Batch evaluation and error checks.
        let mut batch = [0.0; 3];
        curve
            .sample_many_into(&[-1.0, 0.5, 2.0], &mut batch)
            .unwrap();
        assert!((batch[1] - curve.sample(0.5).unwrap()).abs() <= 1e-15);
        assert_eq!(curve.sample(-1.5), Err(Error::Outside));
        assert_eq!(curve.sample(f64::NAN), Err(Error::NonFinite));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn chebyshev_curve_serde_roundtrip() {
        let curve = ChebyshevCurve::from_fn(0.0, 3.0, 11, |x| x * x - 2.0 * x + 1.0).unwrap();
        let json = serde_json::to_string(&curve).unwrap();
        let back: ChebyshevCurve = serde_json::from_str(&json).unwrap();

        assert_eq!(back.domain(), curve.domain());
        assert!((back.sample(1.5).unwrap() - 0.25).abs() <= 1e-14);
        assert!((back.integrate() - 3.0).abs() <= 1e-14);
    }
}
