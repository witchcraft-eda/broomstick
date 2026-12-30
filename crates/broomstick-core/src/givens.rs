//! Numerically stable Givens plane rotations with Bindel–Demmel–Kahan–Marques continuity.
//!
//! Computes orthogonal rotations
//! $$G = \begin{pmatrix} c & s \\ -s & c \end{pmatrix}, \qquad c^2 + s^2 = 1$$
//! satisfying $G \begin{pmatrix} f \\ g \end{pmatrix} = \begin{pmatrix} r \\ 0 \end{pmatrix}$
//! without intermediate overflow or underflow across the full IEEE-754 exponent range,
//! matching the continuity convention of modern LAPACK `lartg` (Bindel, Demmel, Kahan &
//! Marques 2002): $c \ge 0$ everywhere and $(c, s, r) \to (1, 0, f)$ continuously as $g \to 0$.

use crate::scaled::{decompose, scale_pow2};
use crate::{Arithmetic, Float};

/// Real orthogonal Givens rotation parameterized by `(c, s)` with `c^2 + s^2 = 1`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GivensRotation<F> {
    c: F,
    s: F,
}

impl<F: Float> GivensRotation<F> {
    /// Identity rotation `(c = 1, s = 0)`.
    #[inline]
    #[must_use]
    pub fn identity() -> Self {
        Self {
            c: F::ONE,
            s: F::ZERO,
        }
    }

    /// Construct from precomputed cosine and sine components.
    #[inline]
    #[must_use]
    pub const fn from_cos_sin(c: F, s: F) -> Self {
        Self { c, s }
    }

    /// Cosine component `c`.
    #[inline]
    #[must_use]
    pub const fn cos(self) -> F {
        self.c
    }

    /// Sine component `s`.
    #[inline]
    #[must_use]
    pub const fn sin(self) -> F {
        self.s
    }

    /// Transpose (inverse) rotation `(c, -s)`.
    #[inline]
    #[must_use]
    pub fn transpose(self) -> Self {
        Self {
            c: self.c,
            s: -self.s,
        }
    }

    /// Compute the continuous, overflow/underflow-safe Givens rotation `(G, r)`
    /// annihilating `g` in `[f, g]^T`:
    ///
    /// - `c * f + s * g = r`
    /// - `-s * f + c * g = 0`
    /// - `c >= 0` for all finite inputs, with `(c, s, r) = (1, 0, f)` when `g == 0`
    ///   and `(0, sign(g), |g|)` when `f == 0, g != 0`.
    #[inline]
    #[must_use]
    pub fn compute(f: F, g: F) -> (Self, F) {
        if f.is_nan() || g.is_nan() {
            return (
                Self {
                    c: F::NAN,
                    s: F::NAN,
                },
                F::NAN,
            );
        }

        if g == F::ZERO {
            return (Self::identity(), f);
        }

        if f == F::ZERO {
            let s = if g < F::ZERO { -F::ONE } else { F::ONE };
            return (Self { c: F::ZERO, s }, g.abs());
        }

        if !f.is_finite() || !g.is_finite() {
            return Self::compute_nonfinite(f, g);
        }

        // Exact power-of-two scaling in binary64 eliminates overflow and subnormal underflow
        // while introducing zero rounding error into the scaling factors.
        let fd = f.to_f64();
        let gd = g.to_f64();
        let peak = fd.abs().max(gd.abs());
        let (_, exp) = decompose(peak);

        let fs = scale_pow2(fd, -exp);
        let gs = scale_pow2(gd, -exp);
        let d = crate::math::sqrt_f64(Arithmetic::mul_add(fs, fs, gs * gs));

        let c_val = fs.abs() / d;
        let s_val = if fs < 0.0 { -gs / d } else { gs / d };
        let r_signed = if fd < 0.0 { -d } else { d };
        let r_val = scale_pow2(r_signed, exp);

        (
            Self {
                c: F::from_f64(c_val),
                s: F::from_f64(s_val),
            },
            F::from_f64(r_val),
        )
    }

    #[cold]
    fn compute_nonfinite(f: F, g: F) -> (Self, F) {
        if f.is_infinite() && !g.is_infinite() {
            return (Self::identity(), f);
        }

        if g.is_infinite() && !f.is_infinite() {
            let s = if g < F::ZERO { -F::ONE } else { F::ONE };
            return (Self { c: F::ZERO, s }, F::INFINITY);
        }

        // Both infinite: return NaN rotation components with infinite radius.
        (
            Self {
                c: F::NAN,
                s: F::NAN,
            },
            F::NAN,
        )
    }

    /// Apply `G` to a scalar pair `(x, y)`, returning `(c*x + s*y, -s*x + c*y)`.
    #[inline]
    #[must_use]
    pub fn apply(self, x: F, y: F) -> (F, F) {
        let new_x = Arithmetic::mul_add(self.c, x, self.s * y);
        let new_y = Arithmetic::mul_add(self.c, y, -(self.s * x));

        (new_x, new_y)
    }

    /// Apply `G` in place to `(x, y)`.
    #[inline]
    pub fn apply_in_place(self, x: &mut F, y: &mut F) {
        let (nx, ny) = self.apply(*x, *y);
        *x = nx;
        *y = ny;
    }

    /// Apply `G` in place to two equal-length row/column slices.
    ///
    /// Returns `true` if applied, or `false` without modifying either slice if lengths differ.
    #[inline]
    #[must_use]
    pub fn apply_slices(self, x: &mut [F], y: &mut [F]) -> bool {
        if x.len() != y.len() {
            return false;
        }

        for (xi, yi) in x.iter_mut().zip(y.iter_mut()) {
            self.apply_in_place(xi, yi);
        }

        true
    }
}
