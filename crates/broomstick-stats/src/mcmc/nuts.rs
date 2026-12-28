use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::math::exp_f64;

#[cfg(feature = "differentiation")]
use broomstick_differentiation::{RevVar, ReverseTape};

use crate::StatsError;

use super::warmup::{
    DualAveraging, LeapfrogState, PreparedMetric, Rng, WelfordCovariance,
    find_reasonable_step_size, is_uturn, leapfrog_step, log_sum_exp_pair, warmup_window_boundaries,
};
use super::{MassMatrix, MassMatrixAdaptation, McmcSampleReport, NutsConfig};

#[derive(Clone, Copy)]
struct SubtreeParams {
    direction: f64,
    depth: usize,
    lp_frontier: f64,
    step_size: f64,
    h0: f64,
    max_energy_error: f64,
}

/// Transition diagnostics returned by a single zero-allocation NUTS step
/// ([`nuts_step_with_workspace`] / [`NutsWorkspace::step`]).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NutsStepInfo {
    /// Updated unnormalized log posterior density $\log \pi(\mathbf{q}')$.
    pub log_prob: f64,
    /// Mean Metropolis acceptance statistic across all leapfrog steps in the trajectory.
    pub accept_prob: f64,
    /// Final binary trajectory tree depth reached (`1..=max_tree_depth`).
    pub tree_depth: usize,
    /// Number of leapfrog gradient evaluations performed in this transition.
    pub n_leapfrog: usize,
    /// Whether a numerical Hamiltonian divergence occurred during the trajectory.
    pub divergent: bool,
}

struct SubtreeSummary {
    lp_end: f64,
    lp_prop: f64,
    log_sum_weight: f64,
    valid: bool,
    divergent: bool,
    accept_sum: f64,
    n_leapfrog: usize,
}

/// Pre-allocated flat iterative checkpoint workspace for zero-allocation NUTS
/// transitions ([`nuts_step_with_workspace`]).
///
/// Allocates all trajectory endpoints (`q_minus`/`p_minus`/`grad_minus`,
/// `q_plus`/`p_plus`/`grad_plus`), proposal/leapfrog scratch buffers, and the
/// depth-indexed U-turn checkpoint stack of size `(max_tree_depth + 1) * dim`
/// once at construction so every subsequent NUTS draw performs **0 heap
/// allocations**.
pub struct NutsWorkspace {
    dim: usize,
    max_tree_depth: usize,
    metric: PreparedMetric,
    rng: Rng,
    q_minus: Vec<f64>,
    p_minus: Vec<f64>,
    grad_minus: Vec<f64>,
    q_plus: Vec<f64>,
    p_plus: Vec<f64>,
    grad_plus: Vec<f64>,
    q_cur: Vec<f64>,
    p_cur: Vec<f64>,
    grad_cur: Vec<f64>,
    q_start: Vec<f64>,
    p_start: Vec<f64>,
    q_prop: Vec<f64>,
    grad_prop: Vec<f64>,
    vel_scratch: Vec<f64>,
    ckpt_start_q: Vec<f64>,
    ckpt_start_p: Vec<f64>,
    ckpt_end_q: Vec<f64>,
    ckpt_end_p: Vec<f64>,
}

impl NutsWorkspace {
    /// Allocate a flat iterative NUTS workspace with an identity inverse mass
    /// matrix for `dim >= 1` and `1 <= max_tree_depth <= 16`.
    ///
    /// # Errors
    ///
    /// Rejects `dim == 0` or `max_tree_depth` outside `1..=16`.
    pub fn new(dim: usize, max_tree_depth: usize, seed: u64) -> Result<Self, StatsError> {
        Self::from_prepared(dim, max_tree_depth, PreparedMetric::Identity { dim }, seed)
    }

    /// Allocate a flat iterative NUTS workspace with a pre-factorized inverse
    /// mass matrix `mass_matrix` for `dim >= 1` and `1 <= max_tree_depth <= 16`.
    ///
    /// # Errors
    ///
    /// Rejects invalid `dim`, `max_tree_depth`, or an incompatible / non-SPD `mass_matrix`.
    pub fn with_mass_matrix(
        dim: usize,
        max_tree_depth: usize,
        mass_matrix: &MassMatrix,
        seed: u64,
    ) -> Result<Self, StatsError> {
        if dim == 0 {
            return Err(StatsError::InvalidDimension {
                requested: 0,
                max: usize::MAX,
            });
        }

        let metric = PreparedMetric::from_mass_matrix(mass_matrix, dim)?;

        Self::from_prepared(dim, max_tree_depth, metric, seed)
    }

    fn from_prepared(
        dim: usize,
        max_tree_depth: usize,
        metric: PreparedMetric,
        seed: u64,
    ) -> Result<Self, StatsError> {
        if dim == 0 {
            return Err(StatsError::InvalidDimension {
                requested: 0,
                max: usize::MAX,
            });
        }

        if max_tree_depth == 0 || max_tree_depth > 16 {
            return Err(StatsError::InvalidSampleCount);
        }

        let ckpt_len = (max_tree_depth + 1)
            .checked_mul(dim)
            .ok_or(StatsError::InvalidSampleCount)?;

        Ok(Self {
            dim,
            max_tree_depth,
            metric,
            rng: Rng::new(seed),
            q_minus: vec![0.0_f64; dim],
            p_minus: vec![0.0_f64; dim],
            grad_minus: vec![0.0_f64; dim],
            q_plus: vec![0.0_f64; dim],
            p_plus: vec![0.0_f64; dim],
            grad_plus: vec![0.0_f64; dim],
            q_cur: vec![0.0_f64; dim],
            p_cur: vec![0.0_f64; dim],
            grad_cur: vec![0.0_f64; dim],
            q_start: vec![0.0_f64; dim],
            p_start: vec![0.0_f64; dim],
            q_prop: vec![0.0_f64; dim],
            grad_prop: vec![0.0_f64; dim],
            vel_scratch: vec![0.0_f64; dim],
            ckpt_start_q: vec![0.0_f64; ckpt_len],
            ckpt_start_p: vec![0.0_f64; ckpt_len],
            ckpt_end_q: vec![0.0_f64; ckpt_len],
            ckpt_end_p: vec![0.0_f64; ckpt_len],
        })
    }

    /// Parameter-space dimensionality `dim`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Maximum binary trajectory tree depth supported by this workspace.
    #[inline]
    #[must_use]
    pub const fn max_tree_depth(&self) -> usize {
        self.max_tree_depth
    }

    /// Replace and pre-factorize the inverse mass matrix used by subsequent
    /// [`Self::step`] calls.
    ///
    /// # Errors
    ///
    /// Rejects incompatible dimensions or non-SPD dense matrices.
    pub fn set_mass_matrix(&mut self, mass_matrix: &MassMatrix) -> Result<(), StatsError> {
        self.metric = PreparedMetric::from_mass_matrix(mass_matrix, self.dim)?;

        Ok(())
    }

    /// Execute a single multinomial NUTS transition in place with **zero heap
    /// allocations**.
    ///
    /// `q`, `grad`, and `log_prob` must contain the current Markov chain state
    /// and its valid unnormalized log-density and gradient. On return, `q` and
    /// `grad` hold the next state and [`NutsStepInfo`] reports the updated
    /// `log_prob` and transition diagnostics.
    ///
    /// # Errors
    ///
    /// Rejects mismatched `q`/`grad` lengths relative to `self.dim()`, or
    /// non-finite / non-positive `step_size` or `max_energy_error`.
    pub fn step<F>(
        &mut self,
        q: &mut [f64],
        grad: &mut [f64],
        log_prob: f64,
        step_size: f64,
        max_energy_error: f64,
        mut log_prob_and_grad: F,
    ) -> Result<NutsStepInfo, StatsError>
    where
        F: FnMut(&[f64], &mut [f64]) -> f64,
    {
        if q.len() != self.dim {
            return Err(StatsError::LengthMismatch {
                expected: self.dim,
                actual: q.len(),
            });
        }

        if grad.len() != self.dim {
            return Err(StatsError::LengthMismatch {
                expected: self.dim,
                actual: grad.len(),
            });
        }

        if !log_prob.is_finite()
            || !step_size.is_finite()
            || step_size <= 0.0
            || !max_energy_error.is_finite()
            || max_energy_error <= 0.0
        {
            return Err(StatsError::InvalidParameter);
        }

        Ok(self.step_unchecked(
            q,
            grad,
            log_prob,
            step_size,
            max_energy_error,
            &mut log_prob_and_grad,
        ))
    }

    /// Flat iterative depth-`depth` binary subtree builder using the pre-allocated
    /// checkpoint stack (`ckpt_start_*`, `ckpt_end_*`) and online multinomial
    /// proposal sampling — performs strictly 0 heap allocations.
    fn build_subtree_iterative<F>(
        &mut self,
        params: SubtreeParams,
        log_prob_and_grad: &mut F,
    ) -> SubtreeSummary
    where
        F: FnMut(&[f64], &mut [f64]) -> f64,
    {
        let SubtreeParams {
            direction,
            depth,
            lp_frontier,
            step_size,
            h0,
            max_energy_error,
        } = params;
        let dim = self.dim;

        if direction < 0.0 {
            self.q_cur.copy_from_slice(&self.q_minus);
            self.p_cur.copy_from_slice(&self.p_minus);
            self.grad_cur.copy_from_slice(&self.grad_minus);
        } else {
            self.q_cur.copy_from_slice(&self.q_plus);
            self.p_cur.copy_from_slice(&self.p_plus);
            self.grad_cur.copy_from_slice(&self.grad_plus);
        }

        let num_leaves = 1_usize << depth;
        let mut lp_cur = lp_frontier;
        let mut sub_log_w = f64::NEG_INFINITY;
        let mut lp_prop = f64::NEG_INFINITY;
        let mut accept_sum = 0.0_f64;
        let mut n_leapfrog = 0_usize;
        let mut divergent = false;
        let mut valid = true;

        for leaf_idx in 0..num_leaves {
            let ok = leapfrog_step(
                &mut LeapfrogState {
                    q: &mut self.q_cur,
                    p: &mut self.p_cur,
                    grad: &mut self.grad_cur,
                    vel: &mut self.vel_scratch,
                    log_prob: &mut lp_cur,
                },
                direction * step_size,
                &self.metric,
                log_prob_and_grad,
            );
            n_leapfrog += 1;

            let (log_w, accept_stat, leaf_div) = if ok {
                let h1 = -lp_cur + self.metric.kinetic_energy(&self.p_cur);
                let delta_h = h1 - h0;

                if !delta_h.is_finite() || delta_h > max_energy_error {
                    (f64::NEG_INFINITY, 0.0, true)
                } else {
                    (-delta_h, exp_f64((-delta_h).min(0.0)), false)
                }
            } else {
                (f64::NEG_INFINITY, 0.0, true)
            };

            accept_sum += accept_stat;

            if leaf_div {
                divergent = true;
                valid = false;
                break;
            }

            // Online multinomial within-subtree sampling proportional to Boltzmann weights
            // (exact distribution match to recursive binary subtree merges).
            if sub_log_w == f64::NEG_INFINITY {
                sub_log_w = log_w;
                self.q_prop.copy_from_slice(&self.q_cur);
                self.grad_prop.copy_from_slice(&self.grad_cur);
                lp_prop = lp_cur;
            } else {
                let new_log_w = log_sum_exp_pair(sub_log_w, log_w);
                let p_accept = exp_f64(log_w - new_log_w);

                if self.rng.uniform01() < p_accept {
                    self.q_prop.copy_from_slice(&self.q_cur);
                    self.grad_prop.copy_from_slice(&self.grad_cur);
                    lp_prop = lp_cur;
                }

                sub_log_w = new_log_w;
            }

            // Current merging subtree starts at leaf `leaf_idx` and ends at `q_cur`/`p_cur`.
            self.q_start.copy_from_slice(&self.q_cur);
            self.p_start.copy_from_slice(&self.p_cur);

            let merges = (leaf_idx + 1).trailing_zeros() as usize;
            let mut turned = false;

            for level in 0..merges {
                let off = level * dim;
                let f_start_q = &self.ckpt_start_q[off..off + dim];
                let f_start_p = &self.ckpt_start_p[off..off + dim];
                let f_end_q = &self.ckpt_end_q[off..off + dim];
                let f_end_p = &self.ckpt_end_p[off..off + dim];

                let s_start_q = &self.q_start;
                let s_start_p = &self.p_start;
                let s_end_q = &self.q_cur;
                let s_end_p = &self.p_cur;

                // Time-reversible full-subtree AND symmetric inner-boundary U-turn checks.
                let turning = if direction > 0.0 {
                    if level == 0 {
                        is_uturn(f_start_q, f_start_p, s_end_q, s_end_p)
                    } else {
                        is_uturn(f_start_q, f_start_p, s_end_q, s_end_p)
                            || is_uturn(f_start_q, f_start_p, s_start_q, s_start_p)
                            || is_uturn(f_end_q, f_end_p, s_end_q, s_end_p)
                    }
                } else if level == 0 {
                    is_uturn(s_end_q, s_end_p, f_start_q, f_start_p)
                } else {
                    is_uturn(s_end_q, s_end_p, f_start_q, f_start_p)
                        || is_uturn(s_end_q, s_end_p, f_end_q, f_end_p)
                        || is_uturn(s_start_q, s_start_p, f_start_q, f_start_p)
                };

                if turning {
                    turned = true;
                    break;
                }

                // Merged subtree starts at `first.start` and still ends at `q_cur`/`p_cur`.
                self.q_start.copy_from_slice(f_start_q);
                self.p_start.copy_from_slice(f_start_p);
            }

            if turned {
                valid = false;
                break;
            }

            if merges < depth {
                let off = merges * dim;
                self.ckpt_start_q[off..off + dim].copy_from_slice(&self.q_start);
                self.ckpt_start_p[off..off + dim].copy_from_slice(&self.p_start);
                self.ckpt_end_q[off..off + dim].copy_from_slice(&self.q_cur);
                self.ckpt_end_p[off..off + dim].copy_from_slice(&self.p_cur);
            }
        }

        SubtreeSummary {
            lp_end: lp_cur,
            lp_prop,
            log_sum_weight: sub_log_w,
            valid,
            divergent,
            accept_sum,
            n_leapfrog,
        }
    }

    fn step_unchecked<F>(
        &mut self,
        q: &mut [f64],
        grad: &mut [f64],
        mut lp: f64,
        step_size: f64,
        max_energy_error: f64,
        log_prob_and_grad: &mut F,
    ) -> NutsStepInfo
    where
        F: FnMut(&[f64], &mut [f64]) -> f64,
    {
        self.metric
            .sample_momentum(&mut self.rng, &mut self.p_minus);
        let h0 = -lp + self.metric.kinetic_energy(&self.p_minus);

        self.q_minus.copy_from_slice(q);
        self.grad_minus.copy_from_slice(grad);
        let mut lp_minus = lp;

        self.q_plus.copy_from_slice(q);
        self.p_plus.copy_from_slice(&self.p_minus);
        self.grad_plus.copy_from_slice(grad);
        let mut lp_plus = lp;

        let mut log_w_tree = 0.0_f64;
        let mut tree_depth = 0_usize;
        let mut iter_accept_sum = 0.0_f64;
        let mut iter_n_leapfrog = 0_usize;
        let mut iter_divergent = false;

        for depth in 0..self.max_tree_depth {
            let direction = if (self.rng.next_u64() & 1) == 0 {
                -1.0
            } else {
                1.0
            };
            let lp_frontier = if direction < 0.0 { lp_minus } else { lp_plus };

            let sub = self.build_subtree_iterative(
                SubtreeParams {
                    direction,
                    depth,
                    lp_frontier,
                    step_size,
                    h0,
                    max_energy_error,
                },
                log_prob_and_grad,
            );

            iter_accept_sum += sub.accept_sum;
            iter_n_leapfrog += sub.n_leapfrog;
            iter_divergent |= sub.divergent;
            tree_depth = depth + 1;

            if !sub.valid {
                break;
            }

            // Biased progressive sampling (Betancourt 2017, Prop. A.1):
            // accept valid subtree proposal with prob min(1, w_sub / w_tree).
            let accept_sub = exp_f64((sub.log_sum_weight - log_w_tree).min(0.0));

            if self.rng.uniform01() < accept_sub {
                q.copy_from_slice(&self.q_prop);
                grad.copy_from_slice(&self.grad_prop);
                lp = sub.lp_prop;
            }

            let turning = if direction < 0.0 {
                // `sub.minus` is `q_cur`/`p_cur`; `sub.plus` is `q_start`/`p_start`.
                let inner_turn = is_uturn(&self.q_cur, &self.p_cur, &self.q_minus, &self.p_minus)
                    || is_uturn(&self.q_start, &self.p_start, &self.q_plus, &self.p_plus);

                self.q_minus.copy_from_slice(&self.q_cur);
                self.p_minus.copy_from_slice(&self.p_cur);
                self.grad_minus.copy_from_slice(&self.grad_cur);
                lp_minus = sub.lp_end;

                inner_turn || is_uturn(&self.q_minus, &self.p_minus, &self.q_plus, &self.p_plus)
            } else {
                // `sub.minus` is `q_start`/`p_start`; `sub.plus` is `q_cur`/`p_cur`.
                let inner_turn =
                    is_uturn(&self.q_minus, &self.p_minus, &self.q_start, &self.p_start)
                        || is_uturn(&self.q_plus, &self.p_plus, &self.q_cur, &self.p_cur);

                self.q_plus.copy_from_slice(&self.q_cur);
                self.p_plus.copy_from_slice(&self.p_cur);
                self.grad_plus.copy_from_slice(&self.grad_cur);
                lp_plus = sub.lp_end;

                inner_turn || is_uturn(&self.q_minus, &self.p_minus, &self.q_plus, &self.p_plus)
            };

            log_w_tree = log_sum_exp_pair(log_w_tree, sub.log_sum_weight);

            if turning {
                break;
            }
        }

        let accept_prob = if iter_n_leapfrog > 0 {
            iter_accept_sum / (iter_n_leapfrog as f64)
        } else {
            0.0
        };

        NutsStepInfo {
            log_prob: lp,
            accept_prob,
            tree_depth,
            n_leapfrog: iter_n_leapfrog,
            divergent: iter_divergent,
        }
    }
}

/// Execute a single multinomial NUTS transition in place using a pre-allocated
/// [`NutsWorkspace`] with **zero heap allocations**.
///
/// `q`, `grad`, and `log_prob` must hold the current state and its valid
/// unnormalized log-density and gradient. On return, `q` and `grad` are updated
/// in place to the next Markov chain state and [`NutsStepInfo`] reports the
/// updated `log_prob` and transition diagnostics.
///
/// # Errors
///
/// Rejects mismatched `q`/`grad` lengths relative to `workspace.dim()`, or
/// non-finite / non-positive `step_size` or `max_energy_error`.
pub fn nuts_step_with_workspace<F>(
    q: &mut [f64],
    grad: &mut [f64],
    log_prob: f64,
    step_size: f64,
    max_energy_error: f64,
    workspace: &mut NutsWorkspace,
    log_prob_and_grad: F,
) -> Result<NutsStepInfo, StatsError>
where
    F: FnMut(&[f64], &mut [f64]) -> f64,
{
    workspace.step(
        q,
        grad,
        log_prob,
        step_size,
        max_energy_error,
        log_prob_and_grad,
    )
}

/// Draw posterior samples using the multinomial No-U-Turn Sampler (NUTS) with
/// Nesterov dual-averaging step-size tuning and Stan-style windowed diagonal or
/// dense mass-matrix warmup.
///
/// Internally uses a flat iterative [`NutsWorkspace`] so all post-warmup draws
/// perform zero per-step heap allocations.
///
/// `log_prob_and_grad(q, grad_out)` writes $\nabla_{\mathbf{q}} \log \pi(\mathbf{q})$
/// into `grad_out` and returns the unnormalized log posterior density $\log \pi(\mathbf{q})$.
///
/// # Errors
///
/// Rejects empty `initial`, non-finite initial state or density/gradient, or
/// invalid configuration parameters.
pub fn nuts_sample<F>(
    initial: &[f64],
    config: &NutsConfig,
    mut log_prob_and_grad: F,
) -> Result<McmcSampleReport, StatsError>
where
    F: FnMut(&[f64], &mut [f64]) -> f64,
{
    let dim = initial.len();

    if dim == 0 {
        return Err(StatsError::InvalidDimension {
            requested: 0,
            max: usize::MAX,
        });
    }

    if config.num_samples == 0 || config.max_tree_depth == 0 || config.max_tree_depth > 16 {
        return Err(StatsError::InvalidSampleCount);
    }

    if !initial.iter().all(|v| v.is_finite())
        || !config.initial_step_size.is_finite()
        || config.initial_step_size <= 0.0
        || !config.target_accept.is_finite()
        || !(0.05..0.999).contains(&config.target_accept)
        || !config.max_energy_error.is_finite()
        || config.max_energy_error <= 0.0
    {
        return Err(StatsError::InvalidParameter);
    }

    let initial_metric = match &config.initial_mass_matrix {
        Some(mm) => PreparedMetric::from_mass_matrix(mm, dim)?,
        None => PreparedMetric::Identity { dim },
    };

    let mut ws =
        NutsWorkspace::from_prepared(dim, config.max_tree_depth, initial_metric, config.seed)?;
    let mut q = initial.to_vec();
    let mut grad = vec![0.0_f64; dim];
    let mut lp = log_prob_and_grad(&q, &mut grad);

    if !lp.is_finite() || !grad.iter().all(|g| g.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    let mut eps = if config.adapt_step_size && config.num_warmup > 0 {
        find_reasonable_step_size(
            &q,
            lp,
            &grad,
            config.initial_step_size,
            &ws.metric,
            &mut ws.rng,
            &mut log_prob_and_grad,
        )
    } else {
        config.initial_step_size
    };

    let mut dual_avg = DualAveraging::new(eps, config.target_accept);
    let adapt_metric = config.mass_matrix_adaptation != MassMatrixAdaptation::None;
    let (slow_start, window_ends) = warmup_window_boundaries(config.num_warmup, adapt_metric);
    let mut window_idx = 0_usize;
    let mut welford = WelfordCovariance::new(
        dim,
        config.mass_matrix_adaptation == MassMatrixAdaptation::Dense,
    );

    let mut samples = Vec::with_capacity(config.num_samples * dim);
    let mut log_probs = Vec::with_capacity(config.num_samples);
    let mut accept_sum_total = 0.0_f64;
    let mut depth_sum_total = 0_usize;
    let mut divergences = 0_usize;
    let mut total_leapfrog_steps = 0_usize;

    let total_iters = config.num_warmup + config.num_samples;

    for iter in 0..total_iters {
        let in_warmup = iter < config.num_warmup;

        let info = ws.step_unchecked(
            &mut q,
            &mut grad,
            lp,
            eps,
            config.max_energy_error,
            &mut log_prob_and_grad,
        );
        lp = info.log_prob;

        if in_warmup {
            if config.adapt_step_size {
                eps = dual_avg.update(info.accept_prob);
            }

            if adapt_metric && iter >= slow_start && window_idx < window_ends.len() {
                welford.push(&q);

                if iter + 1 == window_ends[window_idx] {
                    if let Some(new_metric) = welford.build_metric() {
                        ws.metric = new_metric;
                    }

                    welford.reset();
                    window_idx += 1;

                    if config.adapt_step_size {
                        eps = find_reasonable_step_size(
                            &q,
                            lp,
                            &grad,
                            eps,
                            &ws.metric,
                            &mut ws.rng,
                            &mut log_prob_and_grad,
                        );
                        dual_avg.reset(eps);
                    }
                }
            }

            if iter + 1 == config.num_warmup && config.adapt_step_size {
                eps = dual_avg.final_step_size(eps);
            }
        } else {
            samples.extend_from_slice(&q);
            log_probs.push(lp);
            accept_sum_total += info.accept_prob;
            depth_sum_total += info.tree_depth;
            total_leapfrog_steps += info.n_leapfrog;

            if info.divergent {
                divergences += 1;
            }
        }
    }

    Ok(McmcSampleReport {
        dim,
        num_samples: config.num_samples,
        samples,
        log_probs,
        final_step_size: eps,
        final_mass_matrix: ws.metric.to_mass_matrix(),
        mean_accept_prob: accept_sum_total / (config.num_samples as f64),
        divergences,
        mean_tree_depth: (depth_sum_total as f64) / (config.num_samples as f64),
        total_leapfrog_steps,
    })
}

/// Run multinomial NUTS ([`nuts_sample`]) with exact gradients computed
/// automatically via a reusable zero-warm-allocation [`ReverseTape`].
///
/// # Errors
///
/// Propagates configuration or initial-evaluation errors from [`nuts_sample`].
#[cfg(feature = "differentiation")]
pub fn nuts_sample_tape<F>(
    initial: &[f64],
    config: &NutsConfig,
    mut log_prob_fn: F,
) -> Result<McmcSampleReport, StatsError>
where
    F: for<'t> FnMut(
        &'t ReverseTape<'static, f64>,
        &[RevVar<'t, 'static, f64>],
    ) -> RevVar<'t, 'static, f64>,
{
    let dim = initial.len();
    let tape = ReverseTape::<f64>::with_capacity(64 * dim.max(1));
    let mut adjoint_scratch = Vec::with_capacity(64 * dim.max(1));
    let mut vars_buf: Vec<RevVar<'_, 'static, f64>> = Vec::with_capacity(dim);

    nuts_sample(initial, config, |q, grad| {
        tape.reset();
        vars_buf.clear();

        for &qi in q {
            vars_buf.push(tape.var(qi));
        }

        let out = log_prob_fn(&tape, &vars_buf);
        let lp = out.value();

        if !lp.is_finite()
            || tape
                .gradient_into(&vars_buf, out, &mut adjoint_scratch, grad)
                .is_err()
        {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }

        lp
    })
}
