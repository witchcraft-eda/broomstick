use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

#[cfg(feature = "differentiation")]
use broomstick_differentiation::{RevVar, ReverseTape};

use crate::StatsError;

use super::warmup::{
    DualAveraging, PreparedMetric, Rng, WelfordCovariance, find_reasonable_step_size, is_uturn,
    leapfrog_step, log_sum_exp_pair, warmup_window_boundaries,
};
use super::{MassMatrixAdaptation, McmcSampleReport, NutsConfig};

struct Subtree {
    q_minus: Vec<f64>,
    p_minus: Vec<f64>,
    grad_minus: Vec<f64>,
    lp_minus: f64,
    q_plus: Vec<f64>,
    p_plus: Vec<f64>,
    grad_plus: Vec<f64>,
    lp_plus: f64,
    q_prop: Vec<f64>,
    grad_prop: Vec<f64>,
    lp_prop: f64,
    log_sum_weight: f64,
    valid: bool,
    divergent: bool,
    accept_sum: f64,
    n_leapfrog: usize,
}

#[allow(clippy::too_many_arguments)]
fn build_nuts_tree<F>(
    q: &[f64],
    p: &[f64],
    grad: &[f64],
    lp: f64,
    direction: f64,
    depth: usize,
    step_size: f64,
    h0: f64,
    max_energy_error: f64,
    metric: &PreparedMetric,
    rng: &mut Rng,
    vel_scratch: &mut [f64],
    log_prob_and_grad: &mut F,
) -> Subtree
where
    F: FnMut(&[f64], &mut [f64]) -> f64,
{
    if depth == 0 {
        let mut q1 = q.to_vec();
        let mut p1 = p.to_vec();
        let mut grad1 = grad.to_vec();
        let mut lp1 = lp;

        let ok = leapfrog_step(
            &mut q1,
            &mut p1,
            &mut grad1,
            vel_scratch,
            &mut lp1,
            direction * step_size,
            metric,
            log_prob_and_grad,
        );

        let (log_w, accept_stat, divergent) = if ok {
            let h1 = -lp1 + metric.kinetic_energy(&p1);
            let delta_h = h1 - h0;

            if !delta_h.is_finite() || delta_h > max_energy_error {
                (f64::NEG_INFINITY, 0.0, true)
            } else {
                (-delta_h, (-delta_h).min(0.0).exp(), false)
            }
        } else {
            (f64::NEG_INFINITY, 0.0, true)
        };

        return Subtree {
            q_minus: q1.clone(),
            p_minus: p1.clone(),
            grad_minus: grad1.clone(),
            lp_minus: lp1,
            q_plus: q1.clone(),
            p_plus: p1,
            grad_plus: grad1.clone(),
            lp_plus: lp1,
            q_prop: q1,
            grad_prop: grad1,
            lp_prop: lp1,
            log_sum_weight: log_w,
            valid: !divergent,
            divergent,
            accept_sum: accept_stat,
            n_leapfrog: 1,
        };
    }

    let first = build_nuts_tree(
        q,
        p,
        grad,
        lp,
        direction,
        depth - 1,
        step_size,
        h0,
        max_energy_error,
        metric,
        rng,
        vel_scratch,
        log_prob_and_grad,
    );

    if !first.valid {
        return first;
    }

    let second = if direction < 0.0 {
        build_nuts_tree(
            &first.q_minus,
            &first.p_minus,
            &first.grad_minus,
            first.lp_minus,
            direction,
            depth - 1,
            step_size,
            h0,
            max_energy_error,
            metric,
            rng,
            vel_scratch,
            log_prob_and_grad,
        )
    } else {
        build_nuts_tree(
            &first.q_plus,
            &first.p_plus,
            &first.grad_plus,
            first.lp_plus,
            direction,
            depth - 1,
            step_size,
            h0,
            max_energy_error,
            metric,
            rng,
            vel_scratch,
            log_prob_and_grad,
        )
    };

    let (left, right) = if direction < 0.0 {
        (second, first)
    } else {
        (first, second)
    };

    let log_sum_weight = log_sum_exp_pair(left.log_sum_weight, right.log_sum_weight);
    let accept_sum = left.accept_sum + right.accept_sum;
    let n_leapfrog = left.n_leapfrog + right.n_leapfrog;
    let divergent = left.divergent || right.divergent;

    // Multinomial within-subtree proposal selection proportional to Boltzmann weights.
    let choose_right = if !left.valid {
        true
    } else if !right.valid || log_sum_weight == f64::NEG_INFINITY {
        false
    } else {
        let p_right = (right.log_sum_weight - log_sum_weight).exp();
        rng.uniform01() < p_right
    };

    let (q_prop, grad_prop, lp_prop) = if choose_right {
        (right.q_prop, right.grad_prop, right.lp_prop)
    } else {
        (left.q_prop, left.grad_prop, left.lp_prop)
    };

    // Time-reversible full-tree AND symmetric inner-boundary U-turn criteria.
    let turning = is_uturn(&left.q_minus, &left.p_minus, &right.q_plus, &right.p_plus)
        || is_uturn(&left.q_minus, &left.p_minus, &right.q_minus, &right.p_minus)
        || is_uturn(&left.q_plus, &left.p_plus, &right.q_plus, &right.p_plus);

    let valid = left.valid && right.valid && !turning;

    Subtree {
        q_minus: left.q_minus,
        p_minus: left.p_minus,
        grad_minus: left.grad_minus,
        lp_minus: left.lp_minus,
        q_plus: right.q_plus,
        p_plus: right.p_plus,
        grad_plus: right.grad_plus,
        lp_plus: right.lp_plus,
        q_prop,
        grad_prop,
        lp_prop,
        log_sum_weight,
        valid,
        divergent,
        accept_sum,
        n_leapfrog,
    }
}

/// Draw posterior samples using the multinomial No-U-Turn Sampler (NUTS) with
/// Nesterov dual-averaging step-size tuning and Stan-style windowed diagonal or
/// dense mass-matrix warmup.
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

    let mut metric = match &config.initial_mass_matrix {
        Some(mm) => PreparedMetric::from_mass_matrix(mm, dim)?,
        None => PreparedMetric::Identity { dim },
    };

    let mut rng = Rng::new(config.seed);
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
            &metric,
            &mut rng,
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

    let mut p0 = vec![0.0_f64; dim];
    let mut vel_scratch = vec![0.0_f64; dim];

    let mut samples = Vec::with_capacity(config.num_samples * dim);
    let mut log_probs = Vec::with_capacity(config.num_samples);
    let mut accept_sum_total = 0.0_f64;
    let mut depth_sum_total = 0_usize;
    let mut divergences = 0_usize;
    let mut total_leapfrog_steps = 0_usize;

    let total_iters = config.num_warmup + config.num_samples;

    for iter in 0..total_iters {
        let in_warmup = iter < config.num_warmup;

        metric.sample_momentum(&mut rng, &mut p0);
        let h0 = -lp + metric.kinetic_energy(&p0);

        let mut q_minus = q.clone();
        let mut p_minus = p0.clone();
        let mut grad_minus = grad.clone();
        let mut lp_minus = lp;

        let mut q_plus = q.clone();
        let mut p_plus = p0.clone();
        let mut grad_plus = grad.clone();
        let mut lp_plus = lp;

        let mut log_w_tree = 0.0_f64; // exp(-(H0 - H0)) = 1
        let mut tree_depth = 0_usize;
        let mut iter_accept_sum = 0.0_f64;
        let mut iter_n_leapfrog = 0_usize;
        let mut iter_divergent = false;

        for depth in 0..config.max_tree_depth {
            let direction = if (rng.next_u64() & 1) == 0 { -1.0 } else { 1.0 };

            let sub = if direction < 0.0 {
                build_nuts_tree(
                    &q_minus,
                    &p_minus,
                    &grad_minus,
                    lp_minus,
                    direction,
                    depth,
                    eps,
                    h0,
                    config.max_energy_error,
                    &metric,
                    &mut rng,
                    &mut vel_scratch,
                    &mut log_prob_and_grad,
                )
            } else {
                build_nuts_tree(
                    &q_plus,
                    &p_plus,
                    &grad_plus,
                    lp_plus,
                    direction,
                    depth,
                    eps,
                    h0,
                    config.max_energy_error,
                    &metric,
                    &mut rng,
                    &mut vel_scratch,
                    &mut log_prob_and_grad,
                )
            };

            iter_accept_sum += sub.accept_sum;
            iter_n_leapfrog += sub.n_leapfrog;
            iter_divergent |= sub.divergent;
            tree_depth = depth + 1;

            // Biased progressive sampling (Betancourt 2017, Prop. A.1):
            // accept valid subtree proposal with prob min(1, w_sub / w_tree).
            if sub.valid {
                let accept_sub = (sub.log_sum_weight - log_w_tree).min(0.0).exp();

                if rng.uniform01() < accept_sub {
                    q.copy_from_slice(&sub.q_prop);
                    grad.copy_from_slice(&sub.grad_prop);
                    lp = sub.lp_prop;
                }
            }

            let turning = if direction < 0.0 {
                let inner_turn = is_uturn(&sub.q_minus, &sub.p_minus, &q_minus, &p_minus)
                    || is_uturn(&sub.q_plus, &sub.p_plus, &q_plus, &p_plus);

                q_minus = sub.q_minus;
                p_minus = sub.p_minus;
                grad_minus = sub.grad_minus;
                lp_minus = sub.lp_minus;

                inner_turn || is_uturn(&q_minus, &p_minus, &q_plus, &p_plus)
            } else {
                let inner_turn = is_uturn(&q_minus, &p_minus, &sub.q_minus, &sub.p_minus)
                    || is_uturn(&q_plus, &p_plus, &sub.q_plus, &sub.p_plus);

                q_plus = sub.q_plus;
                p_plus = sub.p_plus;
                grad_plus = sub.grad_plus;
                lp_plus = sub.lp_plus;

                inner_turn || is_uturn(&q_minus, &p_minus, &q_plus, &p_plus)
            };

            log_w_tree = log_sum_exp_pair(log_w_tree, sub.log_sum_weight);

            if !sub.valid || turning {
                break;
            }
        }

        let mean_accept_iter = if iter_n_leapfrog > 0 {
            iter_accept_sum / (iter_n_leapfrog as f64)
        } else {
            0.0
        };

        if in_warmup {
            if config.adapt_step_size {
                eps = dual_avg.update(mean_accept_iter);
            }

            if adapt_metric && iter >= slow_start && window_idx < window_ends.len() {
                welford.push(&q);

                if iter + 1 == window_ends[window_idx] {
                    if let Some(new_metric) = welford.build_metric() {
                        metric = new_metric;
                    }

                    welford.reset();
                    window_idx += 1;

                    if config.adapt_step_size {
                        eps = find_reasonable_step_size(
                            &q,
                            lp,
                            &grad,
                            eps,
                            &metric,
                            &mut rng,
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
            accept_sum_total += mean_accept_iter;
            depth_sum_total += tree_depth;
            total_leapfrog_steps += iter_n_leapfrog;

            if iter_divergent {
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
        final_mass_matrix: metric.to_mass_matrix(),
        mean_accept_prob: accept_sum_total / (config.num_samples as f64),
        divergences,
        mean_tree_depth: (depth_sum_total as f64) / (config.num_samples as f64),
        total_leapfrog_steps,
    })
}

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
