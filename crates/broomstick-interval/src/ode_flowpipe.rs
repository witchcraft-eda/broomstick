//! Verified Taylor-Model Initial-Value Problem (IVP) ODE flowpipe integrator
//! (`integrate_flowpipe`) rigorously enclosing continuous trajectories of
//! autonomous nonlinear ODE systems:
//!
//! $$\dot{\mathbf{x}}(t) = \mathbf{f}(\mathbf{x}(t)), \qquad \mathbf{x}(0) \in \mathbf{X}_0 \subset \mathbb{R}^D$$
//!
//! Uses a rigorous two-phase Lohner / Berz–Makino / Nedialkov–Jackson algorithm:
//! 1. **Phase 1 (Picard–Lindelöf Rough Enclosure)**: verifies a compact a-priori
//!    box $\mathbf{B}$ satisfying $\mathbf{X}_k + [0, h]\mathbf{f}(\mathbf{B}) \subseteq \mathbf{B}$,
//!    mathematically proving existence and containment on $[t_k, t_k + h]$.
//! 2. **Phase 2 (High-Order Taylor-Model Propagation + Lagrange Remainder)**:
//!    propagates the spatial flow map $\mathbf{M}_k(\mathbf{z})$ ($\mathbf{z} \in [-1, 1]^D$)
//!    by $K$-order Picard time-series iteration in `MultiTaylorModel` arithmetic
//!    (eliminating the classical interval wrapping effect) and adds the certified
//!    outward-rounded $(K+1)$-th Lagrange remainder $\mathbf{Q}_{K+1}(\mathbf{B}) \, h^{K+1}$.
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use alloc::vec::Vec;
use core::ops::{Add, Mul, Neg, Sub};

#[path = "flowpipe_precond.rs"]
mod precond;

use crate::{EnclosureError, Interval, MultiTaylorModel};

pub use precond::{
    PreconditionedFlowpipeOptions, PreconditioningMode, integrate_flowpipe_preconditioned,
    integrate_flowpipe_qr, shrink_wrap_models,
};

/// Scalar coefficient interface supporting verified Picard time-series jets for
/// both [`Interval<f64>`] (rough enclosures & Lagrange remainders) and
/// [`MultiTaylorModel<f64, D, ORD>`] (spatial flowpipe propagation).
pub trait FlowCoeff: Sized + Clone {
    /// Additive identity `0`.
    fn zero() -> Self;

    /// Whether this coefficient is provably identically zero (optional fast-path
    /// allowing [`FlowJet`] multiplication to skip zero terms).
    #[inline]
    fn is_exact_zero(&self) -> bool {
        false
    }

    /// Exact finite scalar constant.
    ///
    /// # Errors
    ///
    /// Rejects non-finite constants.
    fn from_f64(value: f64) -> Result<Self, EnclosureError>;

    /// Sum `self + rhs`.
    fn add_coeff(&self, rhs: &Self) -> Self;

    /// Difference `self - rhs`.
    fn sub_coeff(&self, rhs: &Self) -> Self;

    /// Product `self * rhs`.
    fn mul_coeff(&self, rhs: &Self) -> Self;

    /// Negation `-self`.
    fn neg_coeff(&self) -> Self;

    /// Multiply by an outward-rounded scalar [`Interval<f64>`].
    fn scale_interval(&self, factor: Interval<f64>) -> Self;

    /// Multiplicative inverse `1 / self`.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::DivisionByZero`] if the enclosure contains zero.
    fn recip_coeff(&self) -> Result<Self, EnclosureError>;

    /// Certified square root `sqrt(self)`.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if any enclosed value is negative.
    fn sqrt_coeff(&self) -> Result<Self, EnclosureError>;

    /// Certified exponential `exp(self)`.
    ///
    /// # Errors
    ///
    /// Propagates enclosure errors.
    #[cfg(feature = "exact")]
    fn exp_coeff(&self) -> Result<Self, EnclosureError>;

    /// Certified natural logarithm `ln(self)`.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if any enclosed value is `<= 0`.
    #[cfg(feature = "exact")]
    fn ln_coeff(&self) -> Result<Self, EnclosureError>;

    /// Certified sine `sin(self)`.
    ///
    /// # Errors
    ///
    /// Propagates enclosure errors.
    #[cfg(feature = "exact")]
    fn sin_coeff(&self) -> Result<Self, EnclosureError>;

    /// Certified cosine `cos(self)`.
    ///
    /// # Errors
    ///
    /// Propagates enclosure errors.
    #[cfg(feature = "exact")]
    fn cos_coeff(&self) -> Result<Self, EnclosureError>;
}

impl FlowCoeff for Interval<f64> {
    #[inline]
    fn zero() -> Self {
        Interval::ZERO
    }

    #[inline]
    fn is_exact_zero(&self) -> bool {
        *self == Interval::ZERO
    }

    #[inline]
    fn from_f64(value: f64) -> Result<Self, EnclosureError> {
        Interval::point(value)
    }

    #[inline]
    fn add_coeff(&self, rhs: &Self) -> Self {
        *self + *rhs
    }

    #[inline]
    fn sub_coeff(&self, rhs: &Self) -> Self {
        *self - *rhs
    }

    #[inline]
    fn mul_coeff(&self, rhs: &Self) -> Self {
        *self * *rhs
    }

    #[inline]
    fn neg_coeff(&self) -> Self {
        -*self
    }

    #[inline]
    fn scale_interval(&self, factor: Interval<f64>) -> Self {
        *self * factor
    }

    #[inline]
    fn recip_coeff(&self) -> Result<Self, EnclosureError> {
        self.recip()
    }

    #[inline]
    fn sqrt_coeff(&self) -> Result<Self, EnclosureError> {
        self.sqrt()
    }

    #[cfg(feature = "exact")]
    #[inline]
    fn exp_coeff(&self) -> Result<Self, EnclosureError> {
        Ok(self.exp())
    }

    #[cfg(feature = "exact")]
    #[inline]
    fn ln_coeff(&self) -> Result<Self, EnclosureError> {
        self.ln()
    }

    #[cfg(feature = "exact")]
    #[inline]
    fn sin_coeff(&self) -> Result<Self, EnclosureError> {
        Ok(self.sin())
    }

    #[cfg(feature = "exact")]
    #[inline]
    fn cos_coeff(&self) -> Result<Self, EnclosureError> {
        Ok(self.cos())
    }
}

impl<const D: usize, const ORD: usize> FlowCoeff for MultiTaylorModel<f64, D, ORD> {
    #[inline]
    fn zero() -> Self {
        Self::from_interval(Interval::ZERO)
    }

    #[inline]
    fn is_exact_zero(&self) -> bool {
        MultiTaylorModel::is_exact_zero(self)
    }

    #[inline]
    fn from_f64(value: f64) -> Result<Self, EnclosureError> {
        Self::constant(value)
    }

    #[inline]
    fn add_coeff(&self, rhs: &Self) -> Self {
        self + rhs
    }

    #[inline]
    fn sub_coeff(&self, rhs: &Self) -> Self {
        self - rhs
    }

    #[inline]
    fn mul_coeff(&self, rhs: &Self) -> Self {
        self * rhs
    }

    #[inline]
    fn neg_coeff(&self) -> Self {
        -self
    }

    #[inline]
    fn scale_interval(&self, factor: Interval<f64>) -> Self {
        self.scale(factor)
    }

    #[inline]
    fn recip_coeff(&self) -> Result<Self, EnclosureError> {
        self.recip()
    }

    #[inline]
    fn sqrt_coeff(&self) -> Result<Self, EnclosureError> {
        self.sqrt()
    }

    #[cfg(feature = "exact")]
    #[inline]
    fn exp_coeff(&self) -> Result<Self, EnclosureError> {
        self.exp()
    }

    #[cfg(feature = "exact")]
    #[inline]
    fn ln_coeff(&self) -> Result<Self, EnclosureError> {
        self.ln()
    }

    #[cfg(feature = "exact")]
    #[inline]
    fn sin_coeff(&self) -> Result<Self, EnclosureError> {
        self.sin()
    }

    #[cfg(feature = "exact")]
    #[inline]
    fn cos_coeff(&self) -> Result<Self, EnclosureError> {
        self.cos()
    }
}

/// Truncated time-series jet $\sum_{m=0}^{K-1} a_m \tau^m$ with coefficients of
/// type `S: FlowCoeff` (either [`Interval<f64>`] or [`MultiTaylorModel`]).
///
/// User ODE right-hand sides implement [`OdeVectorField`] generically over
/// [`FlowJet<S, K>`] so one single vector-field definition powers:
/// - Phase-1 Picard–Lindelöf rough enclosure (`S = Interval<f64>`, `K = 1`),
/// - Phase-2 spatial Taylor-Model Lie-series propagation (`S = MultiTaylorModel`, `K = TIME_ORD`), and
/// - Phase-2 certified $(K+1)$-th Lagrange remainder bounding (`S = Interval<f64>`, `K = TIME_ORD + 1`).
#[derive(Clone, Debug)]
pub struct FlowJet<S: FlowCoeff, const K: usize> {
    coeffs: [S; K],
}

impl<S: FlowCoeff, const K: usize> FlowJet<S, K> {
    /// Construct a constant jet $c + 0 \cdot \tau + \dots$.
    ///
    /// # Errors
    ///
    /// Rejects non-finite constants.
    pub fn constant(value: f64) -> Result<Self, EnclosureError> {
        let mut coeffs = core::array::from_fn(|_| S::zero());

        if K > 0 {
            coeffs[0] = S::from_f64(value)?;
        }

        Ok(Self { coeffs })
    }

    /// Construct a jet from raw coefficient array `[a_0, ..., a_{K-1}]`.
    #[inline]
    #[must_use]
    pub fn from_coeffs(coeffs: [S; K]) -> Self {
        Self { coeffs }
    }

    /// Borrow jet coefficients `[a_0, ..., a_{K-1}]`.
    #[inline]
    #[must_use]
    pub const fn coeffs(&self) -> &[S; K] {
        &self.coeffs
    }

    /// Scale by a finite `f64` constant.
    ///
    /// # Errors
    ///
    /// Rejects non-finite scalars.
    pub fn scale(&self, factor: f64) -> Result<Self, EnclosureError> {
        let iv = Interval::point(factor)?;

        Ok(Self {
            coeffs: core::array::from_fn(|m| self.coeffs[m].scale_interval(iv)),
        })
    }

    /// Squaring `self * self`.
    #[must_use]
    pub fn square(&self) -> Self {
        self * self
    }

    /// Multiplicative inverse `1 / self` via exact truncated series recurrence.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::DivisionByZero`] if `self[0]` contains zero.
    pub fn recip(&self) -> Result<Self, EnclosureError> {
        if K == 0 {
            return Ok(Self {
                coeffs: core::array::from_fn(|_| S::zero()),
            });
        }

        let b0 = self.coeffs[0].recip_coeff()?;
        let mut b = core::array::from_fn(|_| S::zero());
        b[0] = b0.clone();

        for m in 1..K {
            let mut sum = S::zero();

            for j in 1..=m {
                sum = sum.add_coeff(&self.coeffs[j].mul_coeff(&b[m - j]));
            }

            b[m] = b0.mul_coeff(&sum).neg_coeff();
        }

        Ok(Self { coeffs: b })
    }

    /// Checked quotient `self / rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::DivisionByZero`] if `rhs[0]` contains zero.
    pub fn checked_div(&self, rhs: &Self) -> Result<Self, EnclosureError> {
        let inv = rhs.recip()?;

        Ok(self * &inv)
    }

    /// Certified square root `sqrt(self)` via exact truncated series recurrence.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if `self[0]` contains non-positive values.
    pub fn sqrt(&self) -> Result<Self, EnclosureError> {
        if K == 0 {
            return Ok(Self {
                coeffs: core::array::from_fn(|_| S::zero()),
            });
        }

        let s0 = self.coeffs[0].sqrt_coeff()?;
        let two = Interval::point(2.0)?;
        let inv_2s0 = s0.scale_interval(two).recip_coeff()?;
        let mut s = core::array::from_fn(|_| S::zero());
        s[0] = s0;

        for m in 1..K {
            let mut sum = S::zero();

            for j in 1..m {
                sum = sum.add_coeff(&s[j].mul_coeff(&s[m - j]));
            }

            s[m] = self.coeffs[m].sub_coeff(&sum).mul_coeff(&inv_2s0);
        }

        Ok(Self { coeffs: s })
    }

    /// Certified exponential `exp(self)` via $e_m = \frac{1}{m}\sum_{j=1}^m j a_j e_{m-j}$.
    ///
    /// # Errors
    ///
    /// Propagates coefficient enclosure errors.
    #[cfg(feature = "exact")]
    pub fn exp(&self) -> Result<Self, EnclosureError> {
        if K == 0 {
            return Ok(Self {
                coeffs: core::array::from_fn(|_| S::zero()),
            });
        }

        let mut e = core::array::from_fn(|_| S::zero());
        e[0] = self.coeffs[0].exp_coeff()?;

        for m in 1..K {
            let mut sum = S::zero();

            for j in 1..=m {
                let jf = Interval::point(j as f64)?;
                let term = self.coeffs[j].scale_interval(jf).mul_coeff(&e[m - j]);
                sum = sum.add_coeff(&term);
            }

            let inv_m = Interval::ONE.checked_div(Interval::point(m as f64)?)?;
            e[m] = sum.scale_interval(inv_m);
        }

        Ok(Self { coeffs: e })
    }

    /// Certified natural logarithm `ln(self)`.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if `self[0]` contains values `<= 0`.
    #[cfg(feature = "exact")]
    pub fn ln(&self) -> Result<Self, EnclosureError> {
        if K == 0 {
            return Ok(Self {
                coeffs: core::array::from_fn(|_| S::zero()),
            });
        }

        let inv_a0 = self.coeffs[0].recip_coeff()?;
        let mut l = core::array::from_fn(|_| S::zero());
        l[0] = self.coeffs[0].ln_coeff()?;

        for m in 1..K {
            let mut sum = S::zero();

            for j in 1..m {
                let jf = Interval::point(j as f64)?;
                let term = l[j].scale_interval(jf).mul_coeff(&self.coeffs[m - j]);
                sum = sum.add_coeff(&term);
            }

            let inv_m = Interval::ONE.checked_div(Interval::point(m as f64)?)?;
            let rhs = self.coeffs[m].sub_coeff(&sum.scale_interval(inv_m));
            l[m] = rhs.mul_coeff(&inv_a0);
        }

        Ok(Self { coeffs: l })
    }

    /// Simultaneous certified `(sin(self), cos(self))`.
    ///
    /// # Errors
    ///
    /// Propagates coefficient enclosure errors.
    #[cfg(feature = "exact")]
    pub fn sin_cos(&self) -> Result<(Self, Self), EnclosureError> {
        if K == 0 {
            return Ok((
                Self {
                    coeffs: core::array::from_fn(|_| S::zero()),
                },
                Self {
                    coeffs: core::array::from_fn(|_| S::zero()),
                },
            ));
        }

        let mut s = core::array::from_fn(|_| S::zero());
        let mut c = core::array::from_fn(|_| S::zero());
        s[0] = self.coeffs[0].sin_coeff()?;
        c[0] = self.coeffs[0].cos_coeff()?;

        for m in 1..K {
            let mut s_sum = S::zero();
            let mut c_sum = S::zero();

            for j in 1..=m {
                let jf = Interval::point(j as f64)?;
                let jaj = self.coeffs[j].scale_interval(jf);
                s_sum = s_sum.add_coeff(&jaj.mul_coeff(&c[m - j]));
                c_sum = c_sum.add_coeff(&jaj.mul_coeff(&s[m - j]));
            }

            let inv_m = Interval::ONE.checked_div(Interval::point(m as f64)?)?;
            s[m] = s_sum.scale_interval(inv_m);
            c[m] = c_sum.scale_interval(inv_m).neg_coeff();
        }

        Ok((Self { coeffs: s }, Self { coeffs: c }))
    }

    /// Certified sine `sin(self)`.
    ///
    /// # Errors
    ///
    /// Propagates coefficient enclosure errors.
    #[cfg(feature = "exact")]
    pub fn sin(&self) -> Result<Self, EnclosureError> {
        Ok(self.sin_cos()?.0)
    }

    /// Certified cosine `cos(self)`.
    ///
    /// # Errors
    ///
    /// Propagates coefficient enclosure errors.
    #[cfg(feature = "exact")]
    pub fn cos(&self) -> Result<Self, EnclosureError> {
        Ok(self.sin_cos()?.1)
    }
}

impl<S: FlowCoeff, const K: usize> Add for &FlowJet<S, K> {
    type Output = FlowJet<S, K>;

    fn add(self, rhs: Self) -> Self::Output {
        FlowJet {
            coeffs: core::array::from_fn(|m| self.coeffs[m].add_coeff(&rhs.coeffs[m])),
        }
    }
}

impl<S: FlowCoeff, const K: usize> Add for FlowJet<S, K> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        &self + &rhs
    }
}

impl<S: FlowCoeff, const K: usize> Sub for &FlowJet<S, K> {
    type Output = FlowJet<S, K>;

    fn sub(self, rhs: Self) -> Self::Output {
        FlowJet {
            coeffs: core::array::from_fn(|m| self.coeffs[m].sub_coeff(&rhs.coeffs[m])),
        }
    }
}

impl<S: FlowCoeff, const K: usize> Sub for FlowJet<S, K> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        &self - &rhs
    }
}

impl<S: FlowCoeff, const K: usize> Neg for &FlowJet<S, K> {
    type Output = FlowJet<S, K>;

    fn neg(self) -> Self::Output {
        FlowJet {
            coeffs: core::array::from_fn(|m| self.coeffs[m].neg_coeff()),
        }
    }
}

impl<S: FlowCoeff, const K: usize> Neg for FlowJet<S, K> {
    type Output = Self;

    fn neg(self) -> Self::Output {
        -(&self)
    }
}

impl<S: FlowCoeff, const K: usize> Mul for &FlowJet<S, K> {
    type Output = FlowJet<S, K>;

    fn mul(self, rhs: Self) -> Self::Output {
        FlowJet {
            coeffs: core::array::from_fn(|m| {
                let mut acc = S::zero();
                let mut has_term = false;

                for j in 0..=m {
                    let a = &self.coeffs[j];
                    let b = &rhs.coeffs[m - j];

                    if a.is_exact_zero() || b.is_exact_zero() {
                        continue;
                    }

                    let prod = a.mul_coeff(b);
                    acc = if has_term {
                        acc.add_coeff(&prod)
                    } else {
                        has_term = true;
                        prod
                    };
                }

                acc
            }),
        }
    }
}

impl<S: FlowCoeff, const K: usize> Mul for FlowJet<S, K> {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        &self * &rhs
    }
}

/// Autonomous $D$-dimensional ODE vector field $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x})$
/// generic over [`FlowJet<S, K>`].
pub trait OdeVectorField<const D: usize> {
    /// Evaluate $\mathbf{f}(\mathbf{x})$ on a $D$-dimensional state jet.
    ///
    /// # Errors
    ///
    /// Propagates any domain or division-by-zero enclosure error.
    fn eval<S: FlowCoeff, const K: usize>(
        &self,
        state: &[FlowJet<S, K>; D],
    ) -> Result<[FlowJet<S, K>; D], EnclosureError>;
}

/// Configuration for verified Taylor-Model ODE flowpipe integration ([`integrate_flowpipe`]).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FlowpipeOptions {
    /// Target final integration time $T > 0$.
    pub t_end: f64,
    /// Initial step size $h_0 > 0$.
    pub initial_step: f64,
    /// Minimum allowed step size before reporting an integration failure (default `1e-6`).
    pub min_step: f64,
    /// Maximum allowed step size (default `0.25`).
    pub max_step: f64,
    /// Target maximum per-step Lagrange remainder radius triggering step halving (default `1e-5`).
    pub remainder_tol: f64,
    /// Maximum number of integration steps (default `2_000`).
    pub max_steps: usize,
}

impl FlowpipeOptions {
    /// Construct flowpipe options to integrate over `[0, t_end]` with initial step `initial_step`.
    #[must_use]
    pub const fn new(t_end: f64, initial_step: f64) -> Self {
        Self {
            t_end,
            initial_step,
            min_step: 1e-6,
            max_step: 0.25,
            remainder_tol: 1e-5,
            max_steps: 2_000,
        }
    }

    /// Configure step-size bounds `[min_step, max_step]`.
    #[must_use]
    pub const fn with_step_bounds(mut self, min_step: f64, max_step: f64) -> Self {
        self.min_step = min_step;
        self.max_step = max_step;
        self
    }

    /// Configure target per-step Lagrange remainder tolerance and maximum step count.
    #[must_use]
    pub const fn with_remainder_tol(mut self, remainder_tol: f64, max_steps: usize) -> Self {
        self.remainder_tol = remainder_tol;
        self.max_steps = max_steps;
        self
    }

    fn validate(&self) -> Result<(), EnclosureError> {
        if !self.t_end.is_finite()
            || self.t_end <= 0.0
            || !self.initial_step.is_finite()
            || self.initial_step <= 0.0
            || !self.min_step.is_finite()
            || self.min_step <= 0.0
            || !self.max_step.is_finite()
            || self.max_step < self.min_step
            || !self.remainder_tol.is_finite()
            || self.remainder_tol <= 0.0
            || self.max_steps == 0
        {
            return Err(EnclosureError::OutsideDomain);
        }

        Ok(())
    }
}

/// Single verified step $[t_k, t_{k+1}]$ of a certified ODE flowpipe.
#[derive(Clone, Debug, PartialEq)]
pub struct FlowpipeSegment<const D: usize> {
    /// Certified time interval $[t_k, t_{k+1}]$.
    pub t_interval: Interval<f64>,
    /// Certified continuous time-tube enclosure guaranteed to contain
    /// $\mathbf{x}(t)$ for **every** $t \in [t_k, t_{k+1}]$ and **every**
    /// initial state $\mathbf{x}(0) \in \mathbf{X}_0$.
    pub tube_enclosure: [Interval<f64>; D],
    /// Certified state enclosure at the step endpoint $t_{k+1}$.
    pub end_enclosure: [Interval<f64>; D],
}

/// Verified Taylor-Model ODE flowpipe trajectory returned by [`integrate_flowpipe`].
#[derive(Clone, Debug)]
pub struct FlowpipeResult<const D: usize, const ORD: usize> {
    /// Chronological list of certified time-step segments covering `[0, t_reached]`.
    pub segments: Vec<FlowpipeSegment<D>>,
    /// Final certified spatial Taylor Models $\mathbf{M}(T; \mathbf{z})$ over
    /// $\mathbf{z} \in [-1, 1]^D$ preserving initial-state dependencies.
    pub final_models: [MultiTaylorModel<f64, D, ORD>; D],
    /// Final certified state box enclosure $\mathbf{M}(T; [-1, 1]^D)$.
    pub final_enclosure: [Interval<f64>; D],
    /// Exact final time reached (equals `options.t_end` when `reached_t_end` is true).
    pub t_reached: f64,
    /// Whether integration reached `options.t_end` within `options.max_steps`.
    pub reached_t_end: bool,
}

impl<const D: usize, const ORD: usize> FlowpipeResult<D, ORD> {
    /// Look up the certified continuous state enclosure at any time $t \in [0, t_{\text{reached}}]$.
    #[must_use]
    pub fn enclosure_at(&self, t: f64) -> Option<[Interval<f64>; D]> {
        for seg in &self.segments {
            if seg.t_interval.contains(t) {
                return Some(seg.tube_enclosure);
            }
        }

        None
    }
}

/// Phase-1 Picard–Lindelöf rough enclosure verification: find a compact box `B`
/// satisfying `x_box + [0, h] * f(B) ⊆ B`.
fn find_rough_enclosure<const D: usize, F: OdeVectorField<D>>(
    field: &F,
    x_box: &[Interval<f64>; D],
    h_iv: Interval<f64>,
) -> Option<[Interval<f64>; D]> {
    let eval_f_box = |b: &[Interval<f64>; D]| -> Option<[Interval<f64>; D]> {
        let state: [FlowJet<Interval<f64>, 1>; D] =
            core::array::from_fn(|i| FlowJet::from_coeffs([b[i]]));
        let out = field.eval(&state).ok()?;

        Some(core::array::from_fn(|i| out[i].coeffs()[0]))
    };

    let f0 = eval_f_box(x_box)?;
    let zero_to_h = Interval::ZERO.hull(h_iv);
    let mut b: [Interval<f64>; D] = core::array::from_fn(|i| x_box[i] + zero_to_h * f0[i]);

    // Inflate slightly to create headroom for nonlinear curvature on [0, h].
    let inflate_factors = [0.05_f64, 0.15, 0.35, 0.75, 1.5];

    for &eps_rel in &inflate_factors {
        let mut trial = b;

        for iv in &mut trial {
            let w = iv.width().unwrap_or(0.0);
            let pad = (eps_rel * w).max(1e-12);
            let pad_iv = Interval::from_bounds(-pad, pad).ok()?;
            *iv += pad_iv;
        }

        let f_trial = eval_f_box(&trial)?;

        let y: [Interval<f64>; D] = core::array::from_fn(|i| x_box[i] + zero_to_h * f_trial[i]);

        if (0..D).all(|i| y[i].is_subset_of(trial[i]) && y[i].is_bounded()) {
            // One contraction sweep keeps the certified rough enclosure strictly tighter!
            if let Some(f_y) = eval_f_box(&y) {
                let y2: [Interval<f64>; D] =
                    core::array::from_fn(|i| x_box[i] + zero_to_h * f_y[i]);

                if (0..D).all(|i| y2[i].is_subset_of(y[i]) && y2[i].is_bounded()) {
                    return Some(y2);
                }
            }

            return Some(y);
        }

        b = core::array::from_fn(|i| trial[i].hull(y[i]));
    }

    None
}

/// Pure `#![no_std]` nonnegative integer power `base^exp` for finite `f64`.
#[inline]
fn pow_u32_f64(mut base: f64, mut exp: u32) -> f64 {
    let mut acc = 1.0_f64;

    while exp > 0 {
        if exp & 1 == 1 {
            acc *= base;
        }

        exp >>= 1;

        if exp > 0 {
            base *= base;
        }
    }

    acc
}

/// Pure `#![no_std]` principal `k`-th root `x^(1/k)` for positive finite `x` and `k >= 1`,
/// used solely for step-size adaptation (never for certified enclosures).
fn nth_root_f64(x: f64, k: usize) -> f64 {
    if k <= 1 || !x.is_finite() || x <= 0.0 {
        return x;
    }

    let bits = x.to_bits();
    let exp_unbiased = ((bits >> 52) as i32) - 1023;
    let init_exp = if exp_unbiased <= -1022 {
        -1022 / (k as i32)
    } else {
        (exp_unbiased / (k as i32)).clamp(-1020, 1020)
    };
    let mut y = f64::from_bits(((init_exp + 1023) as u64) << 52);

    let kf = k as f64;
    let km1 = (k - 1) as f64;
    let km1_u32 = (k - 1) as u32;

    for _ in 0..16 {
        let y_km1 = pow_u32_f64(y, km1_u32);

        if !y_km1.is_finite() || y_km1 <= 0.0 {
            break;
        }

        let next = (km1 * y + x / y_km1) / kf;

        if !next.is_finite() || next <= 0.0 {
            break;
        }

        let converged = (next - y).abs() <= 1e-14 * next;
        y = next;

        if converged {
            break;
        }
    }

    y
}

/// Evaluate `field` progressively on only the populated prefix `0..=deg` of `coeffs`
/// using jet length `L = deg + 1` (avoiding cloning or multiplying zero higher-order
/// terms) and extract the degree-`deg` derivative coefficient for each axis.
fn eval_field_at_degree<const D: usize, const TIME_ORD: usize, S, F>(
    field: &F,
    coeffs: &[[Option<S>; TIME_ORD]; D],
    deg: usize,
) -> Result<[S; D], EnclosureError>
where
    S: FlowCoeff,
    F: OdeVectorField<D>,
{
    macro_rules! dispatch {
        ($($len:literal),+ $(,)?) => {
            match deg + 1 {
                $(
                    $len => {
                        let jet: [FlowJet<S, $len>; D] = core::array::from_fn(|i| {
                            FlowJet::from_coeffs(core::array::from_fn(|p| {
                                coeffs[i][p].as_ref().cloned().unwrap_or_else(S::zero)
                            }))
                        });
                        let out = field.eval(&jet)?;

                        Ok(out.map(|j| j.coeffs.into_iter().next_back().unwrap()))
                    }
                )+
                _ => {
                    let jet: [FlowJet<S, TIME_ORD>; D] = core::array::from_fn(|i| {
                        FlowJet::from_coeffs(core::array::from_fn(|p| {
                            if p <= deg {
                                coeffs[i][p].as_ref().cloned().unwrap_or_else(S::zero)
                            } else {
                                S::zero()
                            }
                        }))
                    });
                    let out = field.eval(&jet)?;

                    Ok(out.map(|j| j.coeffs.into_iter().nth(deg).unwrap()))
                }
            }
        };
    }

    dispatch!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
}

/// Integrate an autonomous $D$-dimensional ODE $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x})$
/// from initial state box $\mathbf{X}_0$ over $[0, T]$ with spatial Taylor-Model
/// order `ORD` and time Taylor-series order `TIME_ORD` (`TIME_ORD >= 1`, recommended `3..=5`).
///
/// Every trajectory starting at any $\mathbf{x}(0) \in \mathbf{X}_0$ is
/// mathematically guaranteed to stay inside `segment.tube_enclosure` throughout
/// each time interval and inside `result.final_enclosure` at `t_reached`.
///
/// # Errors
///
/// Rejects `D == 0`, `TIME_ORD == 0`, invalid options, empty/unbounded `initial_box`,
/// or step-size collapse below `options.min_step`.
pub fn integrate_flowpipe<const D: usize, const ORD: usize, const TIME_ORD: usize, F>(
    field: &F,
    initial_box: [Interval<f64>; D],
    options: FlowpipeOptions,
) -> Result<FlowpipeResult<D, ORD>, EnclosureError>
where
    F: OdeVectorField<D>,
{
    Ok(integrate_flowpipe_with_stats::<D, ORD, TIME_ORD, F>(field, initial_box, options)?.0)
}

fn integrate_flowpipe_with_stats<const D: usize, const ORD: usize, const TIME_ORD: usize, F>(
    field: &F,
    initial_box: [Interval<f64>; D],
    options: FlowpipeOptions,
) -> Result<(FlowpipeResult<D, ORD>, usize), EnclosureError>
where
    F: OdeVectorField<D>,
{
    if D == 0 || TIME_ORD == 0 {
        return Err(EnclosureError::OutsideDomain);
    }

    options.validate()?;

    for iv in &initial_box {
        if iv.is_empty() {
            return Err(EnclosureError::Empty);
        }

        if !iv.is_bounded() {
            return Err(EnclosureError::OutsideDomain);
        }
    }

    // Precompute certified reciprocals 1 / (p + 1) for p = 0..TIME_ORD once.
    let mut inv_deg = [Interval::ONE; TIME_ORD];

    for (p, slot) in inv_deg.iter_mut().enumerate() {
        *slot = Interval::ONE.checked_div(Interval::point((p + 1) as f64)?)?;
    }

    // Initialize spatial Taylor Models M_0(z) representing X_0 over z in [-1, 1]^D.
    let mut models = MultiTaylorModel::<f64, D, ORD>::variables(initial_box)?;
    let mut cur_enclosure: [Interval<f64>; D] = core::array::from_fn(|i| models[i].enclosure());
    let mut segments = Vec::new();
    let mut scaled_scratch = MultiTaylorModel::<f64, D, ORD>::from_interval(Interval::ZERO);
    let mut sum_scratch = MultiTaylorModel::<f64, D, ORD>::from_interval(Interval::ZERO);

    let mut t = 0.0_f64;
    let mut h = options
        .initial_step
        .clamp(options.min_step, options.max_step)
        .min(options.t_end);
    let mut prev_err_root: Option<f64> = None;
    let mut rejected_steps = 0_usize;

    for _ in 0..options.max_steps {
        if t >= options.t_end {
            break;
        }

        let rem_t = options.t_end - t;

        if h > rem_t {
            h = rem_t;
        }

        // Adaptive step acceptance loop: shrink h using order-K error prediction
        // until Phase-1 rough enclosure succeeds and Phase-2 Lagrange remainder meets tolerance.
        let mut rejected_this_step = false;

        let (next_models, next_enc, tube_enc, max_rem_rad) = loop {
            let mut suggested_shrink: Option<f64> = None;
            let h_iv = Interval::point(h)?;

            if let Some(rough_b) = find_rough_enclosure(field, &cur_enclosure, h_iv) {
                // Phase 2a: Progressive order-by-order Lagrange remainder computation
                // over rough_b, evaluating only the populated prefix 0..=m at each pass.
                let mut q_coeffs: [[Option<Interval<f64>>; TIME_ORD]; D] =
                    core::array::from_fn(|i| {
                        core::array::from_fn(|p| if p == 0 { Some(rough_b[i]) } else { None })
                    });

                let mut rem_ok = true;

                for m in 0..TIME_ORD.saturating_sub(1) {
                    let Ok(dq_m) = eval_field_at_degree(field, &q_coeffs, m) else {
                        rem_ok = false;
                        break;
                    };

                    let inv = inv_deg[m];

                    for i in 0..D {
                        q_coeffs[i][m + 1] = Some(dq_m[i] * inv);
                    }
                }

                let mut lagrange_coeff = [Interval::ZERO; D];

                if rem_ok {
                    if let Ok(dq_last) = eval_field_at_degree(field, &q_coeffs, TIME_ORD - 1) {
                        let inv_k = inv_deg[TIME_ORD - 1];

                        for i in 0..D {
                            lagrange_coeff[i] = dq_last[i] * inv_k;
                        }
                    } else {
                        rem_ok = false;
                    }
                }

                if rem_ok {
                    let h_pow_k = h_iv.powi(TIME_ORD as i32)?;
                    let rem_end: [Interval<f64>; D] =
                        core::array::from_fn(|i| lagrange_coeff[i] * h_pow_k);

                    let max_rem_rad = rem_end
                        .iter()
                        .map(|iv| iv.radius().unwrap_or(f64::INFINITY))
                        .fold(0.0_f64, f64::max);

                    let accept_rem =
                        max_rem_rad <= options.remainder_tol || h <= options.min_step * 1.000_001;

                    if accept_rem && rem_end.iter().all(|iv| iv.is_bounded()) {
                        // Phase 2b: Progressive order-by-order spatial MultiTaylorModel propagation,
                        // computing degree m + 1 strictly from degrees 0..=m without cloning zero terms.
                        let mut p_coeffs: [[Option<MultiTaylorModel<f64, D, ORD>>; TIME_ORD]; D] =
                            core::array::from_fn(|i| {
                                core::array::from_fn(|p| {
                                    if p == 0 {
                                        Some(models[i].clone())
                                    } else {
                                        None
                                    }
                                })
                            });

                        let mut tm_ok = true;

                        for m in 0..TIME_ORD.saturating_sub(1) {
                            let Ok(dp_m) = eval_field_at_degree(field, &p_coeffs, m) else {
                                tm_ok = false;
                                break;
                            };

                            let inv = inv_deg[m];

                            for i in 0..D {
                                p_coeffs[i][m + 1] = Some(dp_m[i].scale(inv));
                            }
                        }

                        if tm_ok {
                            let zero_to_h = Interval::ZERO.hull(h_iv);
                            let mut next_models: [MultiTaylorModel<f64, D, ORD>; D] =
                                core::array::from_fn(|_| {
                                    MultiTaylorModel::from_interval(Interval::ZERO)
                                });
                            let mut tube_enc = rough_b;

                            for i in 0..D {
                                // Evaluate spatial Taylor Model at t + h reusing scratch buffers,
                                // then add exact certified Lagrange remainder rem_end[i].
                                let mut acc = p_coeffs[i][0].clone().unwrap();
                                let mut h_pow = Interval::ONE;

                                for coeff_opt in &p_coeffs[i][1..] {
                                    let coeff = coeff_opt.as_ref().unwrap();
                                    h_pow *= h_iv;
                                    coeff.scale_into(h_pow, &mut scaled_scratch);
                                    acc.add_into(&scaled_scratch, &mut sum_scratch);
                                    core::mem::swap(&mut acc, &mut sum_scratch);
                                }

                                next_models[i] = acc.add_remainder(rem_end[i]);

                                // Continuous time-tube over tau in [0, h], intersected with certified rough_b.
                                let mut tube_i = p_coeffs[i][0].as_ref().unwrap().enclosure();
                                let mut tau_pow = Interval::ONE;

                                for coeff_opt in &p_coeffs[i][1..] {
                                    let coeff = coeff_opt.as_ref().unwrap();
                                    tau_pow *= zero_to_h;
                                    tube_i += coeff.enclosure() * tau_pow;
                                }

                                let rem_tube =
                                    lagrange_coeff[i] * zero_to_h.powi(TIME_ORD as i32)?;
                                tube_i += rem_tube;
                                let tight = tube_i.intersection(rough_b[i]);

                                if !tight.is_empty() {
                                    tube_enc[i] = tight;
                                }
                            }

                            let next_enc: [Interval<f64>; D] =
                                core::array::from_fn(|i| next_models[i].enclosure());

                            if next_enc.iter().all(|iv| iv.is_bounded()) {
                                break (next_models, next_enc, tube_enc, max_rem_rad);
                            }
                        }
                    } else if max_rem_rad.is_finite() && max_rem_rad > options.remainder_tol {
                        // Order-K predictive step reduction:
                        // h_new = 0.85 * h * (tol / max_rem_rad)^(1 / TIME_ORD).
                        let ratio = options.remainder_tol / max_rem_rad;
                        let factor = (0.85 * nth_root_f64(ratio, TIME_ORD)).clamp(0.1, 0.85);
                        suggested_shrink = Some((h * factor).max(options.min_step));
                    }
                }
            }

            if h <= options.min_step {
                return Err(EnclosureError::OutsideDomain);
            }

            rejected_steps += 1;
            rejected_this_step = true;
            prev_err_root = None;
            h = suggested_shrink.unwrap_or_else(|| (0.5 * h).max(options.min_step));
        };

        let t_next = (t + h).min(options.t_end);
        let t_interval = Interval::from_bounds(t, t_next)?;

        segments.push(FlowpipeSegment {
            t_interval,
            tube_enclosure: tube_enc,
            end_enclosure: next_enc,
        });

        models = next_models;
        cur_enclosure = next_enc;
        t = t_next;

        // Order-K PI step-size controller:
        // - First step / after rejection: h_new = 0.85 * h * (tol / max_rem_rad)^(1 / TIME_ORD)
        // - Steady steps: PI-damped factor (0.85 * u_n)^0.7 * (u_n / u_{n-1})^0.3 with the
        //   same fixed point max_rem_rad = 0.85^TIME_ORD * tol, avoiding oscillatory rejections.
        if t < options.t_end {
            if max_rem_rad.is_finite() && max_rem_rad > 0.0 {
                let err_root = nth_root_f64(options.remainder_tol / max_rem_rad, TIME_ORD);
                let raw_factor = if let Some(prev_root) = prev_err_root {
                    let i_term = (0.85 * err_root).clamp(0.2, 4.0);
                    let p_term = (err_root / prev_root).clamp(0.25, 4.0);
                    nth_root_f64(pow_u32_f64(i_term, 7) * pow_u32_f64(p_term, 3), 10)
                } else {
                    0.85 * err_root
                };

                let max_grow = if rejected_this_step { 1.0 } else { 2.0 };
                let factor = raw_factor.clamp(0.5, max_grow);
                h = (h * factor).clamp(options.min_step, options.max_step);
                prev_err_root = Some(err_root);
            } else if max_rem_rad == 0.0 && !rejected_this_step {
                h = (h * 2.0).min(options.max_step);
                prev_err_root = None;
            }
        }
    }

    Ok((
        FlowpipeResult {
            segments,
            final_models: models,
            final_enclosure: cur_enclosure,
            t_reached: t,
            reached_t_end: t >= options.t_end,
        },
        rejected_steps,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct HarmonicOscillator;

    impl OdeVectorField<2> for HarmonicOscillator {
        fn eval<S: FlowCoeff, const K: usize>(
            &self,
            state: &[FlowJet<S, K>; 2],
        ) -> Result<[FlowJet<S, K>; 2], EnclosureError> {
            // x' = y, y' = -x -> exact rotation by angle t!
            Ok([state[1].clone(), -&state[0]])
        }
    }

    struct LogisticOde;

    impl OdeVectorField<1> for LogisticOde {
        fn eval<S: FlowCoeff, const K: usize>(
            &self,
            state: &[FlowJet<S, K>; 1],
        ) -> Result<[FlowJet<S, K>; 1], EnclosureError> {
            // x' = x * (1 - x)
            let one = FlowJet::constant(1.0)?;
            Ok([&state[0] * &(&one - &state[0])])
        }
    }

    struct LotkaVolterra;

    impl OdeVectorField<2> for LotkaVolterra {
        fn eval<S: FlowCoeff, const K: usize>(
            &self,
            state: &[FlowJet<S, K>; 2],
        ) -> Result<[FlowJet<S, K>; 2], EnclosureError> {
            // x' = x * (1.5 - y), y' = y * (x - 1.0)
            let c15 = FlowJet::constant(1.5)?;
            let c10 = FlowJet::constant(1.0)?;

            Ok([
                &state[0] * &(&c15 - &state[1]),
                &state[1] * &(&state[0] - &c10),
            ])
        }
    }

    #[test]
    fn flowpipe_eliminates_wrapping_effect_over_full_period_harmonic_oscillator() {
        // Initial box X_0 = [0.95, 1.05] x [-0.05, 0.05] rotated a FULL period T = 2*pi!
        // Naive interval integration blows up by exp(2*pi) ~ 535x; Taylor Models preserve
        // exact linear dependencies so final width stays ~ 0.1000!
        let x0 = [
            Interval::from_bounds(0.95, 1.05).unwrap(),
            Interval::from_bounds(-0.05, 0.05).unwrap(),
        ];
        let t_end = core::f64::consts::TAU;
        let opts = FlowpipeOptions::new(t_end, 0.08)
            .with_step_bounds(1e-4, 0.1)
            .with_remainder_tol(1e-7, 500);

        let res = integrate_flowpipe::<2, 2, 5, _>(&HarmonicOscillator, x0, opts).unwrap();

        assert!(res.reached_t_end);

        // At t = 2*pi, exact flow returns identically to X_0!
        assert!(x0[0].is_subset_of(res.final_enclosure[0]));
        assert!(x0[1].is_subset_of(res.final_enclosure[1]));

        // Width must stay tightly close to original 0.10 (zero wrapping blow-up!).
        assert!(
            res.final_enclosure[0].width().unwrap() < 0.105,
            "wrapping blowup in x: width = {:?}",
            res.final_enclosure[0].width()
        );
        assert!(
            res.final_enclosure[1].width().unwrap() < 0.105,
            "wrapping blowup in y: width = {:?}",
            res.final_enclosure[1].width()
        );

        // Verify strict containment of exact analytical trajectory at intermediate times!
        for &t_q in &[0.5_f64, 1.5, 3.0, 4.7] {
            let enc = res.enclosure_at(t_q).expect("time inside flowpipe");

            for &ix in &[0.95_f64, 1.0, 1.05] {
                for &iy in &[-0.05_f64, 0.0, 0.05] {
                    let x_exact = ix * t_q.cos() + iy * t_q.sin();
                    let y_exact = -ix * t_q.sin() + iy * t_q.cos();

                    assert!(
                        enc[0].contains(x_exact) && enc[1].contains(y_exact),
                        "flowpipe missed exact point at t={t_q}"
                    );
                }
            }
        }
    }

    #[test]
    fn flowpipe_strictly_encloses_nonlinear_logistic_exact_solution() {
        // x' = x(1 - x), exact solution x(t) = x0 / (x0 + (1 - x0) e^{-t}).
        let x0 = [Interval::from_bounds(0.18, 0.22).unwrap()];
        let t_end = 2.0_f64;
        let opts = FlowpipeOptions::new(t_end, 0.1)
            .with_step_bounds(1e-4, 0.15)
            .with_remainder_tol(1e-7, 400);

        let res = integrate_flowpipe::<1, 3, 5, _>(&LogisticOde, x0, opts).unwrap();

        assert!(res.reached_t_end);

        let exact = |init: f64, t: f64| init / (init + (1.0 - init) * (-t).exp());

        for &init in &[0.18_f64, 0.20, 0.22] {
            let x_t = exact(init, t_end);
            assert!(
                res.final_enclosure[0].contains(x_t),
                "missed logistic exact value {x_t} in {:?}",
                res.final_enclosure[0].bounds()
            );
        }

        // Exact final width is exact(0.22, 2) - exact(0.18, 2) ~ 0.058; enclosure should be tight!
        let exact_w = exact(0.22, t_end) - exact(0.18, t_end);
        let enc_w = res.final_enclosure[0].width().unwrap();

        assert!(
            enc_w < exact_w + 1e-3,
            "logistic flowpipe too loose: enc_w={enc_w} vs exact_w={exact_w}"
        );
    }

    #[test]
    fn flowpipe_strictly_encloses_nonlinear_lotka_volterra_trajectories() {
        let x0 = [
            Interval::from_bounds(0.98, 1.02).unwrap(),
            Interval::from_bounds(0.98, 1.02).unwrap(),
        ];
        let t_end = 1.5_f64;
        let opts = FlowpipeOptions::new(t_end, 0.05)
            .with_step_bounds(1e-4, 0.08)
            .with_remainder_tol(1e-6, 400);

        let res = integrate_flowpipe::<2, 2, 5, _>(&LotkaVolterra, x0, opts).unwrap();

        assert!(res.reached_t_end);

        // Compare against high-accuracy 15,000-step RK4 reference trajectories from all 4 corners + center.
        let rk4_lv = |mut x: f64, mut y: f64, t: f64| -> (f64, f64) {
            let steps = 15_000_usize;
            let dt = t / (steps as f64);

            for _ in 0..steps {
                let k1x = x * (1.5 - y);
                let k1y = y * (x - 1.0);
                let x2 = x + 0.5 * dt * k1x;
                let y2 = y + 0.5 * dt * k1y;
                let k2x = x2 * (1.5 - y2);
                let k2y = y2 * (x2 - 1.0);
                let x3 = x + 0.5 * dt * k2x;
                let y3 = y + 0.5 * dt * k2y;
                let k3x = x3 * (1.5 - y3);
                let k3y = y3 * (x3 - 1.0);
                let x4 = x + dt * k3x;
                let y4 = y + dt * k3y;
                let k4x = x4 * (1.5 - y4);
                let k4y = y4 * (x4 - 1.0);

                x += (dt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
                y += (dt / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y);
            }

            (x, y)
        };

        for &(ix, iy) in &[
            (0.98, 0.98),
            (1.02, 0.98),
            (0.98, 1.02),
            (1.02, 1.02),
            (1.0, 1.0),
        ] {
            let (rx, ry) = rk4_lv(ix, iy, t_end);
            assert!(
                res.final_enclosure[0].contains(rx) && res.final_enclosure[1].contains(ry),
                "Lotka-Volterra flowpipe missed ({rx}, {ry}) in {:?}",
                (
                    res.final_enclosure[0].bounds(),
                    res.final_enclosure[1].bounds()
                )
            );
        }
    }

    #[test]
    fn ode_flowpipe_small_smoke_miri() {
        let x0 = [Interval::from_bounds(0.49, 0.51).unwrap()];
        let opts = FlowpipeOptions::new(0.2, 0.1).with_remainder_tol(1e-5, 20);
        let res = integrate_flowpipe::<1, 2, 4, _>(&LogisticOde, x0, opts).unwrap();

        assert!(res.reached_t_end);
        let exact_mid = 0.5 / (0.5 + 0.5 * (-0.2_f64).exp());
        assert!(res.final_enclosure[0].contains(exact_mid));
    }

    #[test]
    fn flowpipe_pi_step_controller_minimizes_rejections_from_aggressive_initial_step() {
        // Verify pure no_std nth_root_f64 precision across scales.
        for &(x, k) in &[(1e-10_f64, 5_usize), (32.0, 5), (0.0001, 4), (1e6, 6)] {
            let r = nth_root_f64(x, k);
            let back = pow_u32_f64(r, k as u32);
            assert!(
                (back - x).abs() <= 1e-12 * x,
                "nth_root_f64({x}, {k}) = {r}, back = {back}"
            );
        }

        // Start with an intentionally oversized initial step (0.25) and tight tol (1e-8)
        // on Lotka-Volterra over [0, 2.0]: PI order-K control locks onto the optimal step
        // size with very few rejections instead of repeatedly halving and oscillating.
        let x0 = [
            Interval::from_bounds(0.99, 1.01).unwrap(),
            Interval::from_bounds(0.99, 1.01).unwrap(),
        ];
        let opts = FlowpipeOptions::new(2.0, 0.25)
            .with_step_bounds(1e-4, 0.25)
            .with_remainder_tol(1e-8, 600);

        let (res, rejected) =
            integrate_flowpipe_with_stats::<2, 2, 5, _>(&LotkaVolterra, x0, opts).unwrap();

        assert!(res.reached_t_end);
        assert!(
            rejected <= 4,
            "expected order-K PI control to have <= 4 rejected steps, observed {rejected} over {} accepted steps",
            res.segments.len()
        );
    }
}
