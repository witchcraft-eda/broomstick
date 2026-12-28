use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::math::{exp_f64, ln_f64, pow_f64, sin_cos_f64, sqrt_f64};

use crate::StatsError;
use crate::qmc::splitmix64;

use super::MassMatrix;

pub(super) struct Rng {
    state: u64,
    spare: Option<f64>,
}

impl Rng {
    pub(super) fn new(seed: u64) -> Self {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let _ = splitmix64(&mut s);

        Self {
            state: s,
            spare: None,
        }
    }

    #[inline]
    pub(super) fn next_u64(&mut self) -> u64 {
        splitmix64(&mut self.state)
    }

    #[inline]
    pub(super) fn uniform01(&mut self) -> f64 {
        let mant = self.next_u64() >> 11;
        ((mant as f64) + 0.5) * (1.0 / ((1_u64 << 53) as f64))
    }

    #[inline]
    pub(super) fn std_normal(&mut self) -> f64 {
        if let Some(z) = self.spare.take() {
            return z;
        }

        // `uniform01()` lies strictly in (0, 1), so `u1.ln()` is strictly negative and finite.
        let u1 = self.uniform01();
        let u2 = self.uniform01();
        let r = sqrt_f64(-2.0 * ln_f64(u1));
        let (s, c) = sin_cos_f64(core::f64::consts::TAU * u2);

        self.spare = Some(r * s);

        r * c
    }
}

pub(super) fn cholesky_lower_spd(a: &[f64], n: usize) -> Result<Vec<f64>, StatsError> {
    let mut l = vec![0.0_f64; n * n];

    for i in 0..n {
        for j in 0..=i {
            let aij = f64::midpoint(a[i * n + j], a[j * n + i]);

            if !aij.is_finite() {
                return Err(StatsError::InvalidParameter);
            }

            let mut sum = aij;

            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }

            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(StatsError::InvalidParameter);
                }

                l[i * n + j] = sqrt_f64(sum);
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }

    Ok(l)
}

/// Prepared Euclidean metric holding $M^{-1}$ and the factorization needed to
/// sample $p \sim \mathcal{N}(0, M)$ in $O(d)$ (diagonal) or $O(d^2)$ (dense).
pub(super) enum PreparedMetric {
    Identity {
        dim: usize,
    },
    Diagonal {
        inv_mass: Vec<f64>,
        sqrt_mass: Vec<f64>,
    },
    Dense {
        dim: usize,
        inv_mass: Vec<f64>,
        /// Lower Cholesky factor `L` of `inv_mass` ($M^{-1} = L L^\top$):
        /// solving $L^\top p = z$ for $z \sim \mathcal{N}(0, I)$ yields $p \sim \mathcal{N}(0, M)$.
        chol_inv_mass: Vec<f64>,
    },
}

impl PreparedMetric {
    pub(super) fn from_mass_matrix(mm: &MassMatrix, dim: usize) -> Result<Self, StatsError> {
        match mm {
            MassMatrix::Identity => Ok(Self::Identity { dim }),
            MassMatrix::Diagonal(inv_diag) => {
                if inv_diag.len() != dim {
                    return Err(StatsError::LengthMismatch {
                        expected: dim,
                        actual: inv_diag.len(),
                    });
                }

                if !inv_diag.iter().all(|&v| v.is_finite() && v > 0.0) {
                    return Err(StatsError::InvalidParameter);
                }

                let sqrt_mass = inv_diag.iter().map(|&v| sqrt_f64(1.0 / v)).collect();

                Ok(Self::Diagonal {
                    inv_mass: inv_diag.clone(),
                    sqrt_mass,
                })
            }
            MassMatrix::Dense(inv_cov) => {
                let expected = dim.checked_mul(dim).ok_or(StatsError::InvalidSampleCount)?;

                if inv_cov.len() != expected {
                    return Err(StatsError::LengthMismatch {
                        expected,
                        actual: inv_cov.len(),
                    });
                }

                let chol_inv_mass = cholesky_lower_spd(inv_cov, dim)?;

                Ok(Self::Dense {
                    dim,
                    inv_mass: inv_cov.clone(),
                    chol_inv_mass,
                })
            }
        }
    }

    pub(super) fn to_mass_matrix(&self) -> MassMatrix {
        match self {
            Self::Identity { .. } => MassMatrix::Identity,
            Self::Diagonal { inv_mass, .. } => MassMatrix::Diagonal(inv_mass.clone()),
            Self::Dense { inv_mass, .. } => MassMatrix::Dense(inv_mass.clone()),
        }
    }

    /// Sample $p \sim \mathcal{N}(0, M)$ into `out`.
    pub(super) fn sample_momentum(&self, rng: &mut Rng, out: &mut [f64]) {
        match self {
            Self::Identity { dim } => {
                for slot in out.iter_mut().take(*dim) {
                    *slot = rng.std_normal();
                }
            }
            Self::Diagonal { sqrt_mass, .. } => {
                for (slot, &sm) in out.iter_mut().zip(sqrt_mass.iter()) {
                    *slot = sm * rng.std_normal();
                }
            }
            Self::Dense {
                dim, chol_inv_mass, ..
            } => {
                let n = *dim;

                for slot in out.iter_mut().take(n) {
                    *slot = rng.std_normal();
                }

                // Backward solve L^T p = z in place (p has covariance L^{-T} L^{-1} = (L L^T)^{-1} = M).
                for i in (0..n).rev() {
                    let mut sum = out[i];

                    for k in (i + 1)..n {
                        sum -= chol_inv_mass[k * n + i] * out[k];
                    }

                    out[i] = sum / chol_inv_mass[i * n + i];
                }
            }
        }
    }

    /// Compute velocity $v = M^{-1} p$ into `vel`.
    pub(super) fn velocity(&self, p: &[f64], vel: &mut [f64]) {
        match self {
            Self::Identity { .. } => {
                vel.copy_from_slice(p);
            }
            Self::Diagonal { inv_mass, .. } => {
                for ((v, &pi), &im) in vel.iter_mut().zip(p.iter()).zip(inv_mass.iter()) {
                    *v = im * pi;
                }
            }
            Self::Dense { dim, inv_mass, .. } => {
                let n = *dim;

                for i in 0..n {
                    let row = &inv_mass[i * n..(i + 1) * n];
                    let mut acc = 0.0_f64;

                    for j in 0..n {
                        acc += row[j] * p[j];
                    }

                    vel[i] = acc;
                }
            }
        }
    }

    /// Kinetic energy $K(p) = \frac{1}{2} p^\top M^{-1} p$.
    pub(super) fn kinetic_energy(&self, p: &[f64]) -> f64 {
        match self {
            Self::Identity { .. } => 0.5 * p.iter().map(|&v| v * v).sum::<f64>(),
            Self::Diagonal { inv_mass, .. } => {
                0.5 * p
                    .iter()
                    .zip(inv_mass.iter())
                    .map(|(&pi, &im)| pi * pi * im)
                    .sum::<f64>()
            }
            Self::Dense { dim, inv_mass, .. } => {
                let n = *dim;
                let mut acc = 0.0_f64;

                for i in 0..n {
                    let row = &inv_mass[i * n..(i + 1) * n];
                    let mut row_dot = 0.0_f64;

                    for j in 0..n {
                        row_dot += row[j] * p[j];
                    }

                    acc += p[i] * row_dot;
                }

                0.5 * acc
            }
        }
    }
}

/// Nesterov dual averaging for leapfrog step size $\epsilon$ (Hoffman & Gelman 2014, Alg. 5).
pub(super) struct DualAveraging {
    mu: f64,
    log_eps_bar: f64,
    h_bar: f64,
    gamma: f64,
    t0: f64,
    kappa: f64,
    target_accept: f64,
    step: usize,
}

impl DualAveraging {
    pub(super) fn new(initial_eps: f64, target_accept: f64) -> Self {
        Self {
            mu: ln_f64(10.0 * initial_eps),
            log_eps_bar: 0.0,
            h_bar: 0.0,
            gamma: 0.05,
            t0: 10.0,
            kappa: 0.75,
            target_accept,
            step: 0,
        }
    }

    pub(super) fn reset(&mut self, eps: f64) {
        self.mu = ln_f64(10.0 * eps);
        self.log_eps_bar = 0.0;
        self.h_bar = 0.0;
        self.step = 0;
    }

    pub(super) fn update(&mut self, accept_stat: f64) -> f64 {
        self.step += 1;
        let m = self.step as f64;
        let eta = 1.0 / (m + self.t0);
        let stat = accept_stat.clamp(0.0, 1.0);

        self.h_bar = (1.0 - eta) * self.h_bar + eta * (self.target_accept - stat);

        let log_eps = (self.mu - (sqrt_f64(m) / self.gamma) * self.h_bar).clamp(-16.0, 6.0);
        let weight = pow_f64(m, -self.kappa);

        self.log_eps_bar = weight * log_eps + (1.0 - weight) * self.log_eps_bar;

        exp_f64(log_eps)
    }

    pub(super) fn final_step_size(&self, fallback: f64) -> f64 {
        if self.step == 0 {
            fallback
        } else {
            exp_f64(self.log_eps_bar.clamp(-16.0, 6.0))
        }
    }
}

/// Online Welford mean / variance / covariance accumulator with Stan-style
/// sample-size shrinkage for strict positive-definiteness.
pub(super) struct WelfordCovariance {
    dim: usize,
    dense: bool,
    count: usize,
    mean: Vec<f64>,
    m2_diag: Vec<f64>,
    m2_dense: Vec<f64>,
    delta: Vec<f64>,
}

impl WelfordCovariance {
    pub(super) fn new(dim: usize, dense: bool) -> Self {
        Self {
            dim,
            dense,
            count: 0,
            mean: vec![0.0_f64; dim],
            m2_diag: vec![0.0_f64; dim],
            m2_dense: if dense {
                vec![0.0_f64; dim * dim]
            } else {
                Vec::new()
            },
            delta: vec![0.0_f64; dim],
        }
    }

    pub(super) fn reset(&mut self) {
        self.count = 0;
        self.mean.fill(0.0);
        self.m2_diag.fill(0.0);
        self.m2_dense.fill(0.0);
    }

    pub(super) fn push(&mut self, x: &[f64]) {
        self.count += 1;
        let n = self.count as f64;

        for i in 0..self.dim {
            let d1 = x[i] - self.mean[i];
            self.mean[i] += d1 / n;
            let d2 = x[i] - self.mean[i];
            self.delta[i] = d1;
            self.m2_diag[i] += d1 * d2;
        }

        if self.dense {
            let d = self.dim;

            for i in 0..d {
                let di = self.delta[i];

                for j in i..d {
                    let d2j = x[j] - self.mean[j];
                    self.m2_dense[i * d + j] += di * d2j;
                }
            }
        }
    }

    pub(super) fn build_metric(&self) -> Option<PreparedMetric> {
        if self.count < 4 {
            return None;
        }

        let n = self.count as f64;
        let shrink_sample = n / (n + 5.0);
        let shrink_prior = (5.0 / (n + 5.0)) * 1e-3;

        if self.dense {
            let d = self.dim;
            let mut cov = vec![0.0_f64; d * d];
            let inv_nm1 = 1.0 / (n - 1.0);

            for i in 0..d {
                for j in i..d {
                    let s_ij = self.m2_dense[i * d + j] * inv_nm1;
                    let mut val = shrink_sample * s_ij;

                    if i == j {
                        val = (val + shrink_prior).max(1e-8);
                    }

                    cov[i * d + j] = val;
                    cov[j * d + i] = val;
                }
            }

            PreparedMetric::from_mass_matrix(&MassMatrix::Dense(cov), d).ok()
        } else {
            let inv_nm1 = 1.0 / (n - 1.0);
            let inv_diag: Vec<f64> = self
                .m2_diag
                .iter()
                .map(|&m2| (shrink_sample * (m2 * inv_nm1) + shrink_prior).max(1e-8))
                .collect();

            PreparedMetric::from_mass_matrix(&MassMatrix::Diagonal(inv_diag), self.dim).ok()
        }
    }
}

/// Compute Stan-style slow warmup window end iterations (`0`-indexed exclusive).
pub(super) fn warmup_window_boundaries(
    num_warmup: usize,
    adapt_metric: bool,
) -> (usize, Vec<usize>) {
    if !adapt_metric || num_warmup < 40 {
        return (num_warmup, Vec::new());
    }

    let init_fast = (num_warmup / 7).clamp(15, 75);
    let term_fast = (num_warmup / 10).clamp(15, 50);

    if init_fast + term_fast + 20 >= num_warmup {
        return (num_warmup, Vec::new());
    }

    let slow_end = num_warmup - term_fast;
    let mut ends = Vec::new();
    let mut cur = init_fast;
    let mut width = 25_usize;

    while cur < slow_end {
        let next = cur + width;

        if next + 2 * width > slow_end {
            ends.push(slow_end);
            break;
        }

        ends.push(next);
        cur = next;
        width *= 2;
    }

    (init_fast, ends)
}

/// Mutable phase-space state updated in place by [`leapfrog_step`].
pub(super) struct LeapfrogState<'a> {
    pub(super) q: &'a mut [f64],
    pub(super) p: &'a mut [f64],
    pub(super) grad: &'a mut [f64],
    pub(super) vel: &'a mut [f64],
    pub(super) log_prob: &'a mut f64,
}

/// Single symplectic Störmer–Verlet leapfrog step in phase space $(q, p)$.
///
/// Updates `(q, p, grad, log_prob)` in place. Returns `false` if the target
/// log-density or gradient becomes non-finite.
pub(super) fn leapfrog_step<F>(
    state: &mut LeapfrogState<'_>,
    step_size: f64,
    metric: &PreparedMetric,
    log_prob_and_grad: &mut F,
) -> bool
where
    F: FnMut(&[f64], &mut [f64]) -> f64,
{
    let half_eps = 0.5 * step_size;
    let d = state.q.len();

    // Half momentum step: p_{1/2} = p + (eps/2) grad log pi(q).
    for i in 0..d {
        state.p[i] += half_eps * state.grad[i];
    }

    // Full position step: q' = q + eps M^{-1} p_{1/2}.
    metric.velocity(state.p, state.vel);

    for i in 0..d {
        state.q[i] += step_size * state.vel[i];

        if !state.q[i].is_finite() {
            return false;
        }
    }

    let lp_new = log_prob_and_grad(state.q, state.grad);

    if !lp_new.is_finite() || !state.grad.iter().all(|g| g.is_finite()) {
        *state.log_prob = f64::NEG_INFINITY;
        return false;
    }

    // Second half momentum step: p' = p_{1/2} + (eps/2) grad log pi(q').
    for i in 0..d {
        state.p[i] += half_eps * state.grad[i];

        if !state.p[i].is_finite() {
            return false;
        }
    }

    *state.log_prob = lp_new;

    true
}

/// Heuristic step-size initializer (Hoffman & Gelman 2014, Alg. 4).
pub(super) fn find_reasonable_step_size<F>(
    q0: &[f64],
    lp0: f64,
    grad0: &[f64],
    initial_eps: f64,
    metric: &PreparedMetric,
    rng: &mut Rng,
    log_prob_and_grad: &mut F,
) -> f64
where
    F: FnMut(&[f64], &mut [f64]) -> f64,
{
    let d = q0.len();
    let mut p0 = vec![0.0_f64; d];
    metric.sample_momentum(rng, &mut p0);

    let h0 = -lp0 + metric.kinetic_energy(&p0);
    let mut eps = initial_eps.clamp(1e-6, 10.0);

    let mut q = q0.to_vec();
    let mut p = p0.clone();
    let mut grad = grad0.to_vec();
    let mut vel = vec![0.0_f64; d];
    let mut lp = lp0;

    let ok = leapfrog_step(
        &mut LeapfrogState {
            q: &mut q,
            p: &mut p,
            grad: &mut grad,
            vel: &mut vel,
            log_prob: &mut lp,
        },
        eps,
        metric,
        log_prob_and_grad,
    );
    let log_ratio = if ok {
        h0 - (-lp + metric.kinetic_energy(&p))
    } else {
        f64::NEG_INFINITY
    };

    let direction = if log_ratio > -core::f64::consts::LN_2 {
        1.0
    } else {
        -1.0
    };

    for _ in 0..20 {
        let next_eps = if direction > 0.0 {
            eps * 2.0
        } else {
            eps * 0.5
        };

        if !(1e-6..=10.0).contains(&next_eps) {
            break;
        }

        q.copy_from_slice(q0);
        p.copy_from_slice(&p0);
        grad.copy_from_slice(grad0);
        lp = lp0;

        let ok = leapfrog_step(
            &mut LeapfrogState {
                q: &mut q,
                p: &mut p,
                grad: &mut grad,
                vel: &mut vel,
                log_prob: &mut lp,
            },
            next_eps,
            metric,
            log_prob_and_grad,
        );
        let lr = if ok {
            h0 - (-lp + metric.kinetic_energy(&p))
        } else {
            f64::NEG_INFINITY
        };

        eps = next_eps;

        if direction * lr <= direction * core::f64::consts::LN_2 {
            break;
        }
    }

    eps.clamp(1e-6, 10.0)
}

#[inline]
pub(super) fn log_sum_exp_pair(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }

    if b == f64::NEG_INFINITY {
        return a;
    }

    let m = a.max(b);
    m + ln_f64(exp_f64(a - m) + exp_f64(b - m))
}

/// Coordinate-invariant and time-reversible U-turn criterion between two endpoints
/// `(q_minus, p_minus)` and `(q_plus, p_plus)`.
#[inline]
pub(super) fn is_uturn(q_minus: &[f64], p_minus: &[f64], q_plus: &[f64], p_plus: &[f64]) -> bool {
    let mut dot_minus = 0.0_f64;
    let mut dot_plus = 0.0_f64;

    for i in 0..q_minus.len() {
        let dq = q_plus[i] - q_minus[i];
        dot_minus += dq * p_minus[i];
        dot_plus += dq * p_plus[i];
    }

    dot_minus <= 0.0 || dot_plus <= 0.0
}
