//! Stochastic process bridge interpolation and colored power-law noise
//! generators (`BrownianBridge`, `BrownianBridgeQueue`, `VossMcCartney`,
//! `KasdinFilter`).
//!
//! All core samplers are pure `#![no_std]`, strictly zero-allocation, and
//! `#![forbid(unsafe_code)]`.

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Elementary as _;

use crate::StatsError;
use crate::rng::{RngCore, Ziggurat};

// ============================================================================
// 1. BrownianBridge & Stack-Backed Multi-Level Bridge Queue (pure #![no_std])
// ============================================================================

/// Exact conditional Lévy–Ciesielski Brownian bridge interpolator for SDE
/// adaptive step-rejection refinement and dyadic path subdivision.
#[derive(Clone, Copy, Debug, Default)]
pub struct BrownianBridge;

impl BrownianBridge {
    /// Compute the exact conditional mean and variance $(\mu, \sigma^2)$ of a
    /// standard Brownian motion $W(t)$ given endpoints $(t_0, W_0)$ and
    /// $(t_1, W_1)$ at an interior point $t \in (t_0, t_1)$:
    ///
    /// $$\mu = \frac{(t_1 - t) W_0 + (t - t_0) W_1}{t_1 - t_0}, \qquad
    /// \sigma^2 = \frac{(t - t_0)(t_1 - t)}{t_1 - t_0}.$$
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if any argument is non-finite
    /// or `!(t0 < t && t < t1)`.
    #[inline]
    pub fn conditional_params(
        t0: f64,
        w0: f64,
        t1: f64,
        w1: f64,
        t: f64,
    ) -> Result<(f64, f64), StatsError> {
        if !t0.is_finite()
            || !w0.is_finite()
            || !t1.is_finite()
            || !w1.is_finite()
            || !t.is_finite()
            || !(t0 < t && t < t1)
        {
            return Err(StatsError::InvalidParameter);
        }

        let dt = t1 - t0;
        let dt_l = t - t0;
        let dt_r = t1 - t;
        let alpha = dt_l / dt;
        let mean = w0 + alpha * (w1 - w0);
        let variance = (dt_l * dt_r) / dt;

        Ok((mean, variance))
    }

    /// Sample $W(t) \mid W(t_0) = w_0, W(t_1) = w_1$ at any interior
    /// $t \in (t_0, t_1)$ using exact conditional Gaussian sampling via
    /// [`Ziggurat::sample_normal`].
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if any argument is non-finite
    /// or `!(t0 < t && t < t1)`.
    #[inline]
    pub fn sample_point<R: RngCore + ?Sized>(
        t0: f64,
        w0: f64,
        t1: f64,
        w1: f64,
        t: f64,
        rng: &mut R,
    ) -> Result<f64, StatsError> {
        let (mean, variance) = Self::conditional_params(t0, w0, t1, w1, t)?;
        let z = Ziggurat::sample_normal(rng);

        Ok(mean + variance.sqrt() * z)
    }

    /// Fill `out` (length $2^k + 1$ for some $k \ge 1$) with an exact dyadic
    /// Lévy–Ciesielski Brownian bridge path between $(t_0, w_0)$ and
    /// $(t_1, w_1)$ with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if endpoints are non-finite or
    /// `t1 <= t0`, or [`StatsError::LengthMismatch`] if `out.len() < 3` or
    /// `out.len() - 1` is not a power of two.
    pub fn subdivide_dyadic_into<R: RngCore + ?Sized>(
        t0: f64,
        w0: f64,
        t1: f64,
        w1: f64,
        out: &mut [f64],
        rng: &mut R,
    ) -> Result<(), StatsError> {
        if !t0.is_finite() || !w0.is_finite() || !t1.is_finite() || !w1.is_finite() || t1 <= t0 {
            return Err(StatsError::InvalidParameter);
        }

        let n = out.len();

        if n < 3 || !(n - 1).is_power_of_two() {
            return Err(StatsError::LengthMismatch {
                expected: if n < 3 {
                    3
                } else {
                    (n - 1).next_power_of_two() + 1
                },
                actual: n,
            });
        }

        let intervals = n - 1;
        out[0] = w0;
        out[intervals] = w1;

        let mut stride = intervals;
        let total_dt = t1 - t0;

        while stride >= 2 {
            let half = stride / 2;
            let sigma = (0.25 * total_dt * (stride as f64) / (intervals as f64)).sqrt();
            let mut left = 0_usize;

            while left < intervals {
                let right = left + stride;
                let mid = left + half;
                let mean = f64::midpoint(out[left], out[right]);
                out[mid] = mean + sigma * Ziggurat::sample_normal(rng);
                left = right;
            }

            stride = half;
        }

        Ok(())
    }

    /// Allocate and return an exact dyadic Brownian bridge path of length
    /// $2^{\text{levels}} + 1$ between $(t_0, w_0)$ and $(t_1, w_1)$.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if endpoints are invalid or
    /// `levels == 0` / `levels > 24`.
    #[cfg(feature = "alloc")]
    pub fn subdivide_dyadic<R: RngCore + ?Sized>(
        t0: f64,
        w0: f64,
        t1: f64,
        w1: f64,
        levels: u32,
        rng: &mut R,
    ) -> Result<Vec<f64>, StatsError> {
        if levels == 0 || levels > 24 {
            return Err(StatsError::InvalidParameter);
        }

        let len = (1_usize << levels) + 1;
        let mut out = vec![0.0_f64; len];
        Self::subdivide_dyadic_into(t0, w0, t1, w1, &mut out, rng)?;

        Ok(out)
    }
}

/// Endpoint node `(t, W(t))` saved inside [`BrownianBridgeQueue`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BridgeNode {
    /// Time coordinate $t$.
    pub time: f64,
    /// Brownian state $W(t)$.
    pub value: f64,
}

/// Fixed-capacity, stack-backed multi-level Brownian bridge queue for adaptive
/// SDE time-steppers with arbitrary step rejection and refinement.
///
/// Tracks the current active interval `[current, target]` and saves right-hand
/// future endpoints on a fixed stack of depth `MAX_DEPTH` whenever a step is
/// rejected and subdivided to an interior time $t_{\text{mid}}$, guaranteeing
/// exact Wiener-measure consistency with zero heap allocation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrownianBridgeQueue<const MAX_DEPTH: usize> {
    current: BridgeNode,
    target: BridgeNode,
    has_active: bool,
    future_stack: [BridgeNode; MAX_DEPTH],
    depth: usize,
}

impl<const MAX_DEPTH: usize> BrownianBridgeQueue<MAX_DEPTH> {
    /// Construct an empty bridge queue anchored at `(t0, w0)`.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `t0` or `w0` is non-finite.
    pub fn new(t0: f64, w0: f64) -> Result<Self, StatsError> {
        if !t0.is_finite() || !w0.is_finite() {
            return Err(StatsError::InvalidParameter);
        }

        Ok(Self {
            current: BridgeNode {
                time: t0,
                value: w0,
            },
            target: BridgeNode {
                time: t0,
                value: w0,
            },
            has_active: false,
            future_stack: [BridgeNode {
                time: 0.0,
                value: 0.0,
            }; MAX_DEPTH],
            depth: 0,
        })
    }

    /// Current accepted endpoint `(t, W(t))`.
    #[inline]
    #[must_use]
    pub const fn current(&self) -> BridgeNode {
        self.current
    }

    /// Active target endpoint `(t_next, W(t_next))`, if an interval is open.
    #[inline]
    #[must_use]
    pub const fn target(&self) -> Option<BridgeNode> {
        if self.has_active {
            Some(self.target)
        } else {
            None
        }
    }

    /// Number of future bridge endpoints currently buffered on the stack.
    #[inline]
    #[must_use]
    pub const fn pending_depth(&self) -> usize {
        self.depth
    }

    /// Draw a fresh Wiener increment over `[current.time, current.time + dt]`
    /// and set it as the active target interval when no interval is currently
    /// active.
    ///
    /// Returns the proposed increment $\Delta W = W(t + \Delta t) - W(t)$.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `dt <= 0` / non-finite or if
    /// an active interval is already open.
    pub fn propose_fresh_step<R: RngCore + ?Sized>(
        &mut self,
        dt: f64,
        rng: &mut R,
    ) -> Result<f64, StatsError> {
        if self.has_active || !dt.is_finite() || dt <= 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        let dw = dt.sqrt() * Ziggurat::sample_normal(rng);
        self.target = BridgeNode {
            time: self.current.time + dt,
            value: self.current.value + dw,
        };
        self.has_active = true;

        Ok(dw)
    }

    /// Open an explicit active interval `[current, (t1, w1)]`.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `t1 <= current.time`, values
    /// are non-finite, or an active interval is already open.
    pub fn set_target(&mut self, t1: f64, w1: f64) -> Result<(), StatsError> {
        if self.has_active || !t1.is_finite() || !w1.is_finite() || t1 <= self.current.time {
            return Err(StatsError::InvalidParameter);
        }

        self.target = BridgeNode {
            time: t1,
            value: w1,
        };
        self.has_active = true;

        Ok(())
    }

    /// Reject the active step and refine to an interior time
    /// `t_mid ∈ (current.time, target.time)` by sampling the exact Brownian
    /// bridge and pushing the old right endpoint onto the stack.
    ///
    /// Returns the refined increment $\Delta W_{\text{mid}} = W(t_{\text{mid}}) - W(t_{\text{curr}})$.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if no active interval is open,
    /// `t_mid` is outside `(current.time, target.time)`, or the stack is full
    /// (`depth == MAX_DEPTH`).
    pub fn refine_to<R: RngCore + ?Sized>(
        &mut self,
        t_mid: f64,
        rng: &mut R,
    ) -> Result<f64, StatsError> {
        if !self.has_active || self.depth >= MAX_DEPTH {
            return Err(StatsError::InvalidParameter);
        }

        let w_mid = BrownianBridge::sample_point(
            self.current.time,
            self.current.value,
            self.target.time,
            self.target.value,
            t_mid,
            rng,
        )?;

        self.future_stack[self.depth] = self.target;
        self.depth += 1;
        self.target = BridgeNode {
            time: t_mid,
            value: w_mid,
        };

        Ok(w_mid - self.current.value)
    }

    /// Accept the active step, advancing `current` to `target` and popping the
    /// next buffered future endpoint (if any) as the new active target.
    ///
    /// Returns `Some(next_target)` when a previously deferred bridge segment
    /// becomes active, or `None` when the queue is drained and ready for a
    /// fresh Wiener draw via [`Self::propose_fresh_step`].
    pub fn accept_step(&mut self) -> Option<BridgeNode> {
        if !self.has_active {
            return None;
        }

        self.current = self.target;

        if self.depth > 0 {
            self.depth -= 1;
            self.target = self.future_stack[self.depth];
            self.has_active = true;

            Some(self.target)
        } else {
            self.has_active = false;

            None
        }
    }
}

// ============================================================================
// 2. VossMcCartney<const OCTAVES: usize> (1/f Pink Noise, pure #![no_std])
// ============================================================================

/// Zero-allocation real-time $1/f$ pink noise generator using the
/// Voss–McCartney algorithm with calibrated unit-variance scaling.
///
/// Updates octave row `k = counter.trailing_zeros()` on each tick and adds an
/// independent white-noise row, scaling by $1 / \sqrt{\text{OCTAVES} + 1}$ so
/// every output sample has exact zero mean and unit variance.
#[derive(Clone, Copy, Debug)]
pub struct VossMcCartney<const OCTAVES: usize> {
    rows: [f64; OCTAVES],
    running_sum: f64,
    counter: u64,
    scale: f64,
}

impl<const OCTAVES: usize> VossMcCartney<OCTAVES> {
    /// Construct and prime a `VossMcCartney` pink-noise generator with
    /// `1 <= OCTAVES <= 64` octave rows using [`Ziggurat::sample_normal`].
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidDimension`] if `OCTAVES == 0` or
    /// `OCTAVES > 64`.
    pub fn new<R: RngCore + ?Sized>(rng: &mut R) -> Result<Self, StatsError> {
        if OCTAVES == 0 || OCTAVES > 64 {
            return Err(StatsError::InvalidDimension {
                requested: OCTAVES,
                max: 64,
            });
        }

        let mut rows = [0.0_f64; OCTAVES];
        let mut running_sum = 0.0_f64;

        for slot in &mut rows {
            let z = Ziggurat::sample_normal(rng);
            *slot = z;
            running_sum += z;
        }

        let scale = 1.0 / ((OCTAVES + 1) as f64).sqrt();

        Ok(Self {
            rows,
            running_sum,
            counter: 0,
            scale,
        })
    }

    /// Generate the next unit-variance $1/f$ pink noise sample with zero heap
    /// allocation.
    #[inline]
    pub fn next_sample<R: RngCore + ?Sized>(&mut self, rng: &mut R) -> f64 {
        self.counter = self.counter.wrapping_add(1);
        let k = self.counter.trailing_zeros() as usize;

        if k < OCTAVES {
            let fresh = Ziggurat::sample_normal(rng);
            self.running_sum += fresh - self.rows[k];
            self.rows[k] = fresh;
        }

        let white = Ziggurat::sample_normal(rng);

        (self.running_sum + white) * self.scale
    }

    /// Fill `out` with unit-variance $1/f$ pink noise samples.
    #[inline]
    pub fn fill_samples<R: RngCore + ?Sized>(&mut self, rng: &mut R, out: &mut [f64]) {
        for slot in out.iter_mut() {
            *slot = self.next_sample(rng);
        }
    }
}

// ============================================================================
// 3. KasdinFilter<const ORDER: usize> (1/f^alpha AR/IIR Colored Noise)
// ============================================================================

/// Zero-allocation Kasdin (1995) fractional-integration autoregressive (`AR`)
/// filter generating $1/f^\alpha$ colored noise for arbitrary power-law
/// exponent $\alpha \in (0, 2]$.
///
/// Implements the truncated fractional difference expansion
/// $H(z) = (1 - z^{-1})^{-\alpha / 2} = \left(1 + \sum_{k=1}^{N} a_k z^{-k}\right)^{-1}$
/// with recurrence $a_0 = 1$, $a_k = (k - 1 - \alpha / 2) \frac{a_{k-1}}{k}$:
/// - $\alpha = 1.0$: flicker / pink noise ($1/f$, $-10\text{ dB/decade}$),
/// - $\alpha = 2.0$: exact discrete Brownian / phase-walk noise ($1/f^2$, $-20\text{ dB/decade}$,
///   since $a_1 = -1$ and $a_{k \ge 2} = 0$).
#[derive(Clone, Copy, Debug)]
pub struct KasdinFilter<const ORDER: usize> {
    alpha: f64,
    coeffs: [f64; ORDER],
    history: [f64; ORDER],
    head: usize,
}

impl<const ORDER: usize> KasdinFilter<ORDER> {
    /// Construct a Kasdin $1/f^\alpha$ IIR filter of autoregressive order
    /// `ORDER >= 1` for power-law exponent `alpha` in `(0, 2]`.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidDimension`] if `ORDER == 0`, or
    /// [`StatsError::InvalidParameter`] if `alpha` is non-finite or outside
    /// `(0.0, 2.0]`.
    pub fn new(alpha: f64) -> Result<Self, StatsError> {
        if ORDER == 0 {
            return Err(StatsError::InvalidDimension {
                requested: 0,
                max: usize::MAX,
            });
        }

        if !alpha.is_finite() || alpha <= 0.0 || alpha > 2.0 {
            return Err(StatsError::InvalidParameter);
        }

        let mut coeffs = [0.0_f64; ORDER];
        let mut prev = 1.0_f64;
        let half_alpha = 0.5 * alpha;

        for (idx, slot) in coeffs.iter_mut().enumerate() {
            let k = (idx + 1) as f64;
            let ak = (k - 1.0 - half_alpha) * (prev / k);
            *slot = ak;
            prev = ak;
        }

        Ok(Self {
            alpha,
            coeffs,
            history: [0.0_f64; ORDER],
            head: 0,
        })
    }

    /// Power-law exponent $\alpha \in (0, 2]$.
    #[inline]
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Autoregressive denominator coefficients $a_1, \dots, a_{\text{ORDER}}$.
    #[inline]
    #[must_use]
    pub const fn coefficients(&self) -> &[f64; ORDER] {
        &self.coeffs
    }

    /// Reset internal filter delay-line state to zero.
    #[inline]
    pub fn reset(&mut self) {
        self.history = [0.0_f64; ORDER];
        self.head = 0;
    }

    /// Advance the IIR filter by one sample given an input white-noise draw
    /// `white`, performing zero heap allocations.
    #[inline]
    pub fn step(&mut self, white: f64) -> f64 {
        let mut y = white;
        let mut idx = self.head;

        for &ak in &self.coeffs {
            idx = if idx == 0 { ORDER - 1 } else { idx - 1 };
            y -= ak * self.history[idx];
        }

        self.history[self.head] = y;
        self.head += 1;

        if self.head == ORDER {
            self.head = 0;
        }

        y
    }

    /// Draw a standard normal excitation via [`Ziggurat::sample_normal`] and
    /// advance the filter by one sample.
    #[inline]
    pub fn next_sample<R: RngCore + ?Sized>(&mut self, rng: &mut R) -> f64 {
        let white = Ziggurat::sample_normal(rng);

        self.step(white)
    }

    /// Fill `out` with $1/f^\alpha$ colored noise samples.
    #[inline]
    pub fn fill_samples<R: RngCore + ?Sized>(&mut self, rng: &mut R, out: &mut [f64]) {
        for slot in out.iter_mut() {
            *slot = self.next_sample(rng);
        }
    }
}
