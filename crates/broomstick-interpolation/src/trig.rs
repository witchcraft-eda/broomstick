//! Bandlimited periodic trigonometric interpolation ([`TrigCurve`]) and exact
//! spectral differentiation ([`FourierDiff`]) on equispaced periodic grids
//! (supporting both even and odd node counts $N$).
//!
//! Pure `#![no_std]` (`alloc`-backed at construction) with **strictly zero warm
//! heap allocations** during evaluation and spectral differentiation, and
//! `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::TAU;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use super::Error;

/// Bandlimited periodic trigonometric interpolant on $N \ge 1$ equispaced
/// nodes over $[t_0, t_0 + T)$ (supporting both even and odd $N$).
///
/// Represents the unique real trigonometric interpolant:
///
/// $$p(t) = c_0 + \sum_{k=1}^{\lfloor (N-1)/2 \rfloor}
///   \left(c_k \cos(k \omega_0 (t - t_0)) + s_k \sin(k \omega_0 (t - t_0))\right)
///   + \mathbf{1}_{N\text{ even}}\, c_{N/2} \cos\!\left(\frac{N}{2}\omega_0 (t - t_0)\right)$$
///
/// where $\omega_0 = 2\pi / T$. Evaluation, arbitrary-order derivatives, and
/// in-place [`Self::update_samples`] execute with **zero heap allocations**.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TrigCurve {
    t0: f64,
    period: f64,
    omega0: f64,
    n: usize,
    coeffs: Vec<(f64, f64)>,
    #[cfg_attr(feature = "serde", serde(skip))]
    fft_re: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(skip))]
    fft_im: Vec<f64>,
}

impl PartialEq for TrigCurve {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.t0 == other.t0
            && self.period == other.period
            && self.omega0 == other.omega0
            && self.n == other.n
            && self.coeffs == other.coeffs
    }
}

fn compute_coeffs_into(
    samples: &[f64],
    coeffs: &mut [(f64, f64)],
    fft_re: &mut Vec<f64>,
    fft_im: &mut Vec<f64>,
) {
    let n = samples.len();
    let max_k = n / 2;

    if n.is_power_of_two() && n >= 2 {
        if fft_re.len() != n {
            fft_re.resize(n, 0.0);
        }

        if fft_im.len() != n {
            fft_im.resize(n, 0.0);
        }

        fft_re.copy_from_slice(samples);
        fft_im.fill(0.0);
        fft_radix2(fft_re, fft_im, false);

        let inv_n = 1.0 / (n as f64);
        coeffs[0] = (fft_re[0] * inv_n, 0.0);

        for (k, slot) in coeffs.iter_mut().enumerate().take(max_k).skip(1) {
            *slot = (2.0 * inv_n * fft_re[k], -2.0 * inv_n * fft_im[k]);
        }

        coeffs[max_k] = (fft_re[max_k] * inv_n, 0.0);
    } else {
        let inv_n = 1.0 / (n as f64);
        let step = TAU * inv_n;

        let mean: f64 = samples.iter().copied().sum::<f64>() * inv_n;
        coeffs[0] = (mean, 0.0);

        let interior_max = (n - 1) / 2;

        for (k, slot) in coeffs.iter_mut().enumerate().take(interior_max + 1).skip(1) {
            let mut ck = 0.0_f64;
            let mut sk = 0.0_f64;
            let kf = k as f64;

            for (j, &yj) in samples.iter().enumerate() {
                let (sin_v, cos_v) = (step * kf * (j as f64)).sin_cos();
                ck = yj.mul_add(cos_v, ck);
                sk = yj.mul_add(sin_v, sk);
            }

            *slot = (2.0 * inv_n * ck, 2.0 * inv_n * sk);
        }

        if n.is_multiple_of(2) {
            let mut nyq = 0.0_f64;

            for (j, &yj) in samples.iter().enumerate() {
                if j.is_multiple_of(2) {
                    nyq += yj;
                } else {
                    nyq -= yj;
                }
            }

            coeffs[max_k] = (nyq * inv_n, 0.0);
        }
    }
}

impl TrigCurve {
    /// Construct a periodic trigonometric interpolant on `[0, period)` from
    /// equispaced samples $y_j = f(j \cdot \text{period} / N)$, $j = 0, \dots, N - 1$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::TooFewKnots`] if `samples` is empty,
    /// [`Error::NonPositiveKnot`] if `period <= 0` or non-finite, or
    /// [`Error::NonFiniteSample`] if any sample is non-finite.
    pub fn new(period: f64, samples: &[f64]) -> Result<Self, Error> {
        Self::with_origin(0.0, period, samples)
    }

    /// Construct a periodic trigonometric interpolant on `[t0, t0 + period)`
    /// from equispaced samples $y_j = f(t_0 + j \cdot \text{period} / N)$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::TooFewKnots`] if `samples` is empty,
    /// [`Error::NonFinite`] if `t0` is non-finite,
    /// [`Error::NonPositiveKnot`] if `period <= 0` or non-finite, or
    /// [`Error::NonFiniteSample`] if any sample is non-finite.
    pub fn with_origin(t0: f64, period: f64, samples: &[f64]) -> Result<Self, Error> {
        let n = samples.len();

        if n == 0 {
            return Err(Error::TooFewKnots { axis: 0, count: 0 });
        }

        if !t0.is_finite() {
            return Err(Error::NonFinite);
        }

        if !period.is_finite() || period <= 0.0 {
            return Err(Error::NonPositiveKnot);
        }

        if let Some(index) = samples.iter().position(|v| !v.is_finite()) {
            return Err(Error::NonFiniteSample { index });
        }

        let omega0 = TAU / period;

        if !omega0.is_finite() {
            return Err(Error::NonFinite);
        }

        let max_k = n / 2;
        let mut coeffs = vec![(0.0_f64, 0.0_f64); max_k + 1];
        let (mut fft_re, mut fft_im) = if n.is_power_of_two() && n >= 2 {
            (vec![0.0_f64; n], vec![0.0_f64; n])
        } else {
            (Vec::new(), Vec::new())
        };

        compute_coeffs_into(samples, &mut coeffs, &mut fft_re, &mut fft_im);

        Ok(Self {
            t0,
            period,
            omega0,
            n,
            coeffs,
            fft_re,
            fft_im,
        })
    }

    /// Construct directly from spectral Fourier cosine/sine coefficient pairs
    /// `coeffs` (`(c_k, s_k)` for $k = 0, \dots, \lfloor N/2 \rfloor$) over
    /// `[0, period)` without an intermediate time-domain transform (ideal for
    /// Harmonic Balance and Periodic Steady-State solvers).
    ///
    /// Normalizes `s_0 = 0` and (when `n` is even) `s_{N/2} = 0` to uphold
    /// [`Self::coeffs`] invariants.
    ///
    /// # Errors
    ///
    /// Returns [`Error::TooFewKnots`] if `n == 0`, [`Error::NonPositiveKnot`]
    /// if `period <= 0` or non-finite, [`Error::NonFinite`] if `2π / period`
    /// overflows, [`Error::SampleCount`] if `coeffs.len() != n / 2 + 1`, or
    /// [`Error::NonFiniteSample`] if any coefficient is non-finite.
    pub fn from_coeffs(period: f64, n: usize, coeffs: Vec<(f64, f64)>) -> Result<Self, Error> {
        Self::from_coeffs_with_origin(0.0, period, n, coeffs)
    }

    /// Construct directly from spectral Fourier cosine/sine coefficient pairs
    /// `coeffs` over `[t0, t0 + period)`.
    ///
    /// Normalizes `s_0 = 0` and (when `n` is even) `s_{N/2} = 0`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::TooFewKnots`] if `n == 0`, [`Error::NonFinite`] if
    /// `t0` is non-finite or `2π / period` overflows, [`Error::NonPositiveKnot`]
    /// if `period <= 0` or non-finite, [`Error::SampleCount`] if
    /// `coeffs.len() != n / 2 + 1`, or [`Error::NonFiniteSample`] if any
    /// coefficient is non-finite.
    pub fn from_coeffs_with_origin(
        t0: f64,
        period: f64,
        n: usize,
        mut coeffs: Vec<(f64, f64)>,
    ) -> Result<Self, Error> {
        if n == 0 {
            return Err(Error::TooFewKnots { axis: 0, count: 0 });
        }

        if !t0.is_finite() {
            return Err(Error::NonFinite);
        }

        if !period.is_finite() || period <= 0.0 {
            return Err(Error::NonPositiveKnot);
        }

        let omega0 = TAU / period;

        if !omega0.is_finite() {
            return Err(Error::NonFinite);
        }

        let expected = n / 2 + 1;

        if coeffs.len() != expected {
            return Err(Error::SampleCount {
                expected,
                actual: coeffs.len(),
            });
        }

        if let Some(index) = coeffs
            .iter()
            .position(|&(c, s)| !c.is_finite() || !s.is_finite())
        {
            return Err(Error::NonFiniteSample { index });
        }

        coeffs[0].1 = 0.0;

        if n.is_multiple_of(2) {
            coeffs[n / 2].1 = 0.0;
        }

        let (fft_re, fft_im) = if n.is_power_of_two() && n >= 2 {
            (vec![0.0_f64; n], vec![0.0_f64; n])
        } else {
            (Vec::new(), Vec::new())
        };

        Ok(Self {
            t0,
            period,
            omega0,
            n,
            coeffs,
            fft_re,
            fft_im,
        })
    }

    /// Recompute Fourier coefficients in place from a new equispaced sample
    /// vector of identical length `N` at the fixed `(t0, period)` with
    /// **strictly zero heap allocations** (ideal for Harmonic Balance / PSS
    /// Newton iterations).
    ///
    /// Leaves existing coefficients unmodified if validation fails.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SampleCount`] if `samples.len() != self.len()`, or
    /// [`Error::NonFiniteSample`] if any sample is non-finite.
    pub fn update_samples(&mut self, samples: &[f64]) -> Result<(), Error> {
        if samples.len() != self.n {
            return Err(Error::SampleCount {
                expected: self.n,
                actual: samples.len(),
            });
        }

        if let Some(index) = samples.iter().position(|v| !v.is_finite()) {
            return Err(Error::NonFiniteSample { index });
        }

        compute_coeffs_into(
            samples,
            &mut self.coeffs,
            &mut self.fft_re,
            &mut self.fft_im,
        );

        Ok(())
    }

    /// Number of equispaced sample nodes $N$.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.n
    }

    /// Always `false` for a constructed `TrigCurve`.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Periodic origin $t_0$.
    #[inline]
    #[must_use]
    pub const fn origin(&self) -> f64 {
        self.t0
    }

    /// Fundamental period $T > 0$.
    #[inline]
    #[must_use]
    pub const fn period(&self) -> f64 {
        self.period
    }

    /// Spectral Fourier cosine/sine coefficient pairs `(c_k, s_k)` for
    /// $k = 0, \dots, \lfloor N/2 \rfloor$ (`s_0 = 0`, and `s_{N/2} = 0` when $N$ is even).
    #[inline]
    #[must_use]
    pub fn coeffs(&self) -> &[(f64, f64)] {
        &self.coeffs
    }

    /// Evaluate the periodic trigonometric interpolant $p(t)$ with zero heap allocation.
    #[inline]
    #[must_use]
    pub fn eval(&self, t: f64) -> f64 {
        if !t.is_finite() {
            return f64::NAN;
        }

        let theta = self.phase(t);
        self.eval_at_phase(theta)
    }

    /// Evaluate the phase-shifted periodic interpolant
    /// $p\!\left(t + \frac{\phi}{\omega_0}\right)$ by advancing the fundamental
    /// phase by `phase_radians` radians ($\phi$), with zero heap allocation.
    #[inline]
    #[must_use]
    pub fn eval_shifted(&self, t: f64, phase_radians: f64) -> f64 {
        if !t.is_finite() || !phase_radians.is_finite() {
            return f64::NAN;
        }

        let mut theta = (self.phase(t) + phase_radians) % TAU;

        if theta < 0.0 {
            theta += TAU;
        }

        self.eval_at_phase(theta)
    }

    #[inline]
    fn eval_at_phase(&self, theta: f64) -> f64 {
        let mut acc = self.coeffs[0].0;

        for (k, &(ck, sk)) in self.coeffs.iter().enumerate().skip(1) {
            let (s, c) = ((k as f64) * theta).sin_cos();
            acc = ck.mul_add(c, sk.mul_add(s, acc));
        }

        acc
    }

    /// Evaluate `(p(t), p'(t))` simultaneously with zero heap allocation.
    #[inline]
    #[must_use]
    pub fn eval_with_deriv(&self, t: f64) -> (f64, f64) {
        if !t.is_finite() {
            return (f64::NAN, f64::NAN);
        }

        let theta = self.phase(t);
        let mut val = self.coeffs[0].0;
        let mut dval = 0.0_f64;

        for (k, &(ck, sk)) in self.coeffs.iter().enumerate().skip(1) {
            let kf = k as f64;
            let wk = kf * self.omega0;
            let (s, c) = (kf * theta).sin_cos();

            val = ck.mul_add(c, sk.mul_add(s, val));
            dval = wk.mul_add(sk.mul_add(c, -ck * s), dval);
        }

        (val, dval)
    }

    /// Evaluate the 2-jet `(p(t), p'(t), p''(t))` simultaneously in a single
    /// harmonic pass (sharing one `sin_cos` per harmonic) with zero heap
    /// allocation.
    #[inline]
    #[must_use]
    pub fn eval_jet(&self, t: f64) -> (f64, f64, f64) {
        if !t.is_finite() {
            return (f64::NAN, f64::NAN, f64::NAN);
        }

        let theta = self.phase(t);
        let mut val = self.coeffs[0].0;
        let mut dval = 0.0_f64;
        let mut d2val = 0.0_f64;

        for (k, &(ck, sk)) in self.coeffs.iter().enumerate().skip(1) {
            let kf = k as f64;
            let wk = kf * self.omega0;
            let (s, c) = (kf * theta).sin_cos();
            let term = ck.mul_add(c, sk * s);
            let dterm = sk.mul_add(c, -ck * s);

            val += term;
            dval = wk.mul_add(dterm, dval);
            d2val = (-(wk * wk)).mul_add(term, d2val);
        }

        (val, dval, d2val)
    }

    /// Evaluate the exact analytical first derivative $p'(t)$ with zero heap allocation.
    #[inline]
    #[must_use]
    pub fn deriv(&self, t: f64) -> f64 {
        self.deriv_n(t, 1)
    }

    /// Evaluate the exact analytical second derivative $p''(t)$ with zero heap allocation.
    #[inline]
    #[must_use]
    pub fn deriv2(&self, t: f64) -> f64 {
        self.deriv_n(t, 2)
    }

    /// Evaluate the exact analytical `order`-th derivative $p^{(\text{order})}(t)$
    /// with zero heap allocation.
    #[inline]
    #[must_use]
    pub fn deriv_n(&self, t: f64, order: usize) -> f64 {
        if !t.is_finite() {
            return f64::NAN;
        }

        if order == 0 {
            return self.eval(t);
        }

        let theta = self.phase(t);
        let phase_mod = order & 3;
        let order_i32 = order as i32;
        let mut acc = 0.0_f64;

        for (k, &(ck, sk)) in self.coeffs.iter().enumerate().skip(1) {
            let kf = k as f64;
            let wk = kf * self.omega0;
            let scale = wk.powi(order_i32);
            let (s, c) = (kf * theta).sin_cos();

            let term = match phase_mod {
                0 => ck.mul_add(c, sk * s),
                1 => sk.mul_add(c, -ck * s),
                2 => (-ck).mul_add(c, -sk * s),
                _ => (-sk).mul_add(c, ck * s),
            };

            acc = scale.mul_add(term, acc);
        }

        acc
    }

    #[inline]
    fn phase(&self, t: f64) -> f64 {
        let mut rem = (t - self.t0) % self.period;

        if rem < 0.0 {
            rem += self.period;
        }

        rem * self.omega0
    }
}

/// Reusable spectral Fourier differentiation operator applying $d^k / dt^k$
/// to equispaced periodic sample vectors of fixed length $N$ over period $T$.
///
/// Uses an in-place $O(N \log N)$ radix-2 FFT for power-of-two $N$ and a
/// precomputed $O(N)$-memory trig-table DFT for arbitrary even or odd $N$.
/// All differentiation calls ([`Self::diff_into`], [`Self::diff2_into`],
/// [`Self::diff_k_into`]) perform **strictly zero heap allocations**.
#[derive(Clone, Debug)]
pub struct FourierDiff {
    n: usize,
    period: f64,
    omega0: f64,
    is_pow2: bool,
    // Pre-allocated workspace for power-of-two FFT path.
    re: Vec<f64>,
    im: Vec<f64>,
    // Precomputed unit-circle trig table and spectral buffers for general N.
    cos_tab: Vec<f64>,
    sin_tab: Vec<f64>,
    cos_modes: Vec<f64>,
    sin_modes: Vec<f64>,
}

impl FourierDiff {
    /// Construct a reusable spectral differentiation operator for periodic
    /// grids of `n >= 1` equispaced nodes over `period > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::TooFewKnots`] if `n == 0`, [`Error::NonPositiveKnot`]
    /// if `period <= 0` or non-finite, or [`Error::NonFinite`] if `2π / period`
    /// overflows.
    pub fn new(n: usize, period: f64) -> Result<Self, Error> {
        if n == 0 {
            return Err(Error::TooFewKnots { axis: 0, count: 0 });
        }

        if !period.is_finite() || period <= 0.0 {
            return Err(Error::NonPositiveKnot);
        }

        let omega0 = TAU / period;

        if !omega0.is_finite() {
            return Err(Error::NonFinite);
        }

        let is_pow2 = n.is_power_of_two() && n >= 2;
        let max_k = n / 2;

        let (re, im, cos_tab, sin_tab, cos_modes, sin_modes) = if is_pow2 {
            (
                vec![0.0_f64; n],
                vec![0.0_f64; n],
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        } else {
            let mut ct = Vec::with_capacity(n);
            let mut st = Vec::with_capacity(n);
            let step = TAU / (n as f64);

            for m in 0..n {
                let (s, c) = (step * (m as f64)).sin_cos();
                ct.push(c);
                st.push(s);
            }

            (
                Vec::new(),
                Vec::new(),
                ct,
                st,
                vec![0.0_f64; max_k + 1],
                vec![0.0_f64; max_k + 1],
            )
        };

        Ok(Self {
            n,
            period,
            omega0,
            is_pow2,
            re,
            im,
            cos_tab,
            sin_tab,
            cos_modes,
            sin_modes,
        })
    }

    /// Grid length $N$.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.n
    }

    /// Always `false` for a constructed `FourierDiff`.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Fundamental period $T$.
    #[inline]
    #[must_use]
    pub const fn period(&self) -> f64 {
        self.period
    }

    /// Compute the first spectral derivative $df/dt$ of `samples` into `out`
    /// with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SampleCount`] if `samples.len() != N` or `out.len() != N`,
    /// or [`Error::NonFiniteSample`] if any input sample is non-finite.
    #[inline]
    pub fn diff_into(&mut self, samples: &[f64], out: &mut [f64]) -> Result<(), Error> {
        self.diff_k_into(samples, 1, out)
    }

    /// Compute the second spectral derivative $d^2 f / dt^2$ of `samples` into
    /// `out` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SampleCount`] if `samples.len() != N` or `out.len() != N`,
    /// or [`Error::NonFiniteSample`] if any input sample is non-finite.
    #[inline]
    pub fn diff2_into(&mut self, samples: &[f64], out: &mut [f64]) -> Result<(), Error> {
        self.diff_k_into(samples, 2, out)
    }

    /// Compute the `order`-th spectral derivative $d^{\text{order}} f / dt^{\text{order}}$
    /// of `samples` into `out` with zero heap allocations.
    ///
    /// For even $N$, the Nyquist mode is zeroed for odd derivative orders and
    /// retained with $(-1)^{\text{order}/2} (\frac{N}{2}\omega_0)^{\text{order}}$
    /// for even derivative orders (Trefethen spectral rule).
    ///
    /// # Errors
    ///
    /// Returns [`Error::SampleCount`] if `samples.len() != N` or `out.len() != N`,
    /// or [`Error::NonFiniteSample`] if any input sample is non-finite.
    pub fn diff_k_into(
        &mut self,
        samples: &[f64],
        order: usize,
        out: &mut [f64],
    ) -> Result<(), Error> {
        if samples.len() != self.n {
            return Err(Error::SampleCount {
                expected: self.n,
                actual: samples.len(),
            });
        }

        if out.len() != self.n {
            return Err(Error::SampleCount {
                expected: self.n,
                actual: out.len(),
            });
        }

        if let Some(index) = samples.iter().position(|v| !v.is_finite()) {
            return Err(Error::NonFiniteSample { index });
        }

        if order == 0 {
            out.copy_from_slice(samples);
            return Ok(());
        }

        if self.n == 1 {
            out[0] = 0.0;
            return Ok(());
        }

        if self.is_pow2 {
            self.diff_k_fft_into(samples, order, out);
        } else {
            self.diff_k_dft_into(samples, order, out);
        }

        Ok(())
    }

    fn diff_k_fft_into(&mut self, samples: &[f64], order: usize, out: &mut [f64]) {
        let n = self.n;
        let half = n / 2;
        let order_i32 = order as i32;
        let phase_mod = order & 3;

        self.re.copy_from_slice(samples);
        self.im.fill(0.0);
        fft_radix2(&mut self.re, &mut self.im, false);

        // Zero DC mode for any order >= 1.
        self.re[0] = 0.0;
        self.im[0] = 0.0;

        for k in 1..half {
            let wk = (k as f64) * self.omega0;
            let scale = wk.powi(order_i32);

            let (r_pos, i_pos) = mul_i_pow(self.re[k], self.im[k], phase_mod, scale);
            self.re[k] = r_pos;
            self.im[k] = i_pos;

            let conj_idx = n - k;
            let neg_phase = (4 - phase_mod) & 3;
            let (r_neg, i_neg) = mul_i_pow(self.re[conj_idx], self.im[conj_idx], neg_phase, scale);
            self.re[conj_idx] = r_neg;
            self.im[conj_idx] = i_neg;
        }

        // Nyquist mode for even N.
        if order.is_multiple_of(2) {
            let w_nyq = (half as f64) * self.omega0;
            let sign = if (order / 2).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            let scale = sign * w_nyq.powi(order_i32);
            self.re[half] *= scale;
            self.im[half] *= scale;
        } else {
            self.re[half] = 0.0;
            self.im[half] = 0.0;
        }

        fft_radix2(&mut self.re, &mut self.im, true);
        let inv_n = 1.0 / (n as f64);

        for j in 0..n {
            out[j] = self.re[j] * inv_n;
        }
    }

    fn diff_k_dft_into(&mut self, samples: &[f64], order: usize, out: &mut [f64]) {
        let n = self.n;
        let inv_n = 1.0 / (n as f64);
        let max_k = n / 2;
        let interior_max = (n - 1) / 2;
        let order_i32 = order as i32;
        let phase_mod = order & 3;

        self.cos_modes[0] = 0.0;
        self.sin_modes[0] = 0.0;

        for k in 1..=interior_max {
            let mut ck = 0.0_f64;
            let mut sk = 0.0_f64;
            let mut idx = 0_usize;

            for &yj in samples {
                ck = yj.mul_add(self.cos_tab[idx], ck);
                sk = yj.mul_add(self.sin_tab[idx], sk);
                idx += k;

                if idx >= n {
                    idx -= n;
                }
            }

            ck *= 2.0 * inv_n;
            sk *= 2.0 * inv_n;

            let scale = ((k as f64) * self.omega0).powi(order_i32);
            let (dck, dsk) = match phase_mod {
                0 => (scale * ck, scale * sk),
                1 => (scale * sk, -scale * ck),
                2 => (-scale * ck, -scale * sk),
                _ => (-scale * sk, scale * ck),
            };

            self.cos_modes[k] = dck;
            self.sin_modes[k] = dsk;
        }

        let has_even_nyq = n.is_multiple_of(2);

        if has_even_nyq {
            if order.is_multiple_of(2) {
                let mut nyq = 0.0_f64;

                for (j, &yj) in samples.iter().enumerate() {
                    if j.is_multiple_of(2) {
                        nyq += yj;
                    } else {
                        nyq -= yj;
                    }
                }

                let sign = if (order / 2).is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                };
                let scale = sign * ((max_k as f64) * self.omega0).powi(order_i32);
                self.cos_modes[max_k] = scale * nyq * inv_n;
                self.sin_modes[max_k] = 0.0;
            } else {
                self.cos_modes[max_k] = 0.0;
                self.sin_modes[max_k] = 0.0;
            }
        }

        for (j, slot) in out.iter_mut().enumerate() {
            let mut acc = 0.0_f64;

            for k in 1..=interior_max {
                let idx = (k * j) % n;
                acc = self.cos_modes[k].mul_add(
                    self.cos_tab[idx],
                    self.sin_modes[k].mul_add(self.sin_tab[idx], acc),
                );
            }

            if has_even_nyq && order.is_multiple_of(2) {
                let nyq_sign = if j.is_multiple_of(2) { 1.0 } else { -1.0 };
                acc += nyq_sign * self.cos_modes[max_k];
            }

            *slot = acc;
        }
    }
}

#[inline(always)]
fn mul_i_pow(re: f64, im: f64, phase_mod: usize, scale: f64) -> (f64, f64) {
    match phase_mod {
        0 => (scale * re, scale * im),
        1 => (-scale * im, scale * re),
        2 => (-scale * re, -scale * im),
        _ => (scale * im, -scale * re),
    }
}

/// Pure-Rust, zero-allocation in-place iterative Cooley–Tukey radix-2 FFT.
///
/// Forward (`inverse = false`): $X_k = \sum_j x_j e^{-i 2\pi k j / N}$.
/// Inverse (`inverse = true`): unnormalized $\sum_k X_k e^{+i 2\pi k j / N}$.
fn fft_radix2(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    debug_assert!(n.is_power_of_two());

    // Bit-reversal permutation.
    let mut j = 0_usize;

    for i in 1..n {
        let mut bit = n >> 1;

        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }

        j ^= bit;

        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let sign = if inverse { 1.0_f64 } else { -1.0_f64 };
    let mut len = 2_usize;

    while len <= n {
        let half = len >> 1;
        let angle_step = sign * TAU / (len as f64);

        for start in (0..n).step_by(len) {
            for k in 0..half {
                let (w_im, w_re) = (angle_step * (k as f64)).sin_cos();
                let u_idx = start + k;
                let v_idx = u_idx + half;

                let ur = re[u_idx];
                let ui = im[u_idx];
                let vr = re[v_idx];
                let vi = im[v_idx];

                let tr = w_re.mul_add(vr, -w_im * vi);
                let ti = w_re.mul_add(vi, w_im * vr);

                re[u_idx] = ur + tr;
                im[u_idx] = ui + ti;
                re[v_idx] = ur - tr;
                im[v_idx] = ui - ti;
            }
        }

        len <<= 1;
    }
}
