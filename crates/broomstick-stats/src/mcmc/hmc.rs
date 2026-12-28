use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::math::exp_f64;

#[cfg(feature = "differentiation")]
use broomstick_differentiation::{RevVar, ReverseTape};

use crate::StatsError;

use super::warmup::{
    DualAveraging, LeapfrogState, PreparedMetric, Rng, WelfordCovariance,
    find_reasonable_step_size, leapfrog_step, warmup_window_boundaries,
};
use super::{HmcConfig, MassMatrixAdaptation, McmcSampleReport};

/// Draw posterior samples using fixed-trajectory Hamiltonian Monte Carlo (HMC)
/// with optional dual-averaging step-size adaptation and windowed mass-matrix
/// warmup.
///
/// `log_prob_and_grad(q, grad_out)` writes $\nabla_{\mathbf{q}} \log \pi(\mathbf{q})$
/// into `grad_out` and returns the unnormalized log posterior density $\log \pi(\mathbf{q})$.
///
/// # Errors
///
/// Rejects empty `initial`, non-finite initial state or density/gradient, or
/// invalid configuration parameters.
pub fn hmc_sample<F>(
    initial: &[f64],
    config: &HmcConfig,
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

    if config.num_samples == 0 || config.num_leapfrog_steps == 0 {
        return Err(StatsError::InvalidSampleCount);
    }

    if !initial.iter().all(|v| v.is_finite())
        || !config.step_size.is_finite()
        || config.step_size <= 0.0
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
            config.step_size,
            &metric,
            &mut rng,
            &mut log_prob_and_grad,
        )
    } else {
        config.step_size
    };

    let mut dual_avg = DualAveraging::new(eps, config.target_accept);
    let adapt_metric = config.mass_matrix_adaptation != MassMatrixAdaptation::None;
    let (slow_start, window_ends) = warmup_window_boundaries(config.num_warmup, adapt_metric);
    let mut window_idx = 0_usize;
    let mut welford = WelfordCovariance::new(
        dim,
        config.mass_matrix_adaptation == MassMatrixAdaptation::Dense,
    );

    let mut p_init = vec![0.0_f64; dim];
    let mut q_prop = vec![0.0_f64; dim];
    let mut p_prop = vec![0.0_f64; dim];
    let mut grad_prop = vec![0.0_f64; dim];
    let mut vel = vec![0.0_f64; dim];

    let mut samples = Vec::with_capacity(config.num_samples * dim);
    let mut log_probs = Vec::with_capacity(config.num_samples);
    let mut accept_sum = 0.0_f64;
    let mut divergences = 0_usize;
    let mut total_leapfrog_steps = 0_usize;

    let total_iters = config.num_warmup + config.num_samples;

    for iter in 0..total_iters {
        let in_warmup = iter < config.num_warmup;

        metric.sample_momentum(&mut rng, &mut p_init);
        let h_init = -lp + metric.kinetic_energy(&p_init);

        q_prop.copy_from_slice(&q);
        p_prop.copy_from_slice(&p_init);
        grad_prop.copy_from_slice(&grad);
        let mut lp_prop = lp;
        let mut ok = true;

        for _ in 0..config.num_leapfrog_steps {
            if !in_warmup {
                total_leapfrog_steps += 1;
            }

            if !leapfrog_step(
                &mut LeapfrogState {
                    q: &mut q_prop,
                    p: &mut p_prop,
                    grad: &mut grad_prop,
                    vel: &mut vel,
                    log_prob: &mut lp_prop,
                },
                eps,
                &metric,
                &mut log_prob_and_grad,
            ) {
                ok = false;
                break;
            }
        }

        let (accept_prob, divergent) = if ok {
            let h_prop = -lp_prop + metric.kinetic_energy(&p_prop);
            let energy_err = h_prop - h_init;

            if !energy_err.is_finite() || energy_err > config.max_energy_error {
                (0.0, true)
            } else {
                (exp_f64((-energy_err).min(0.0)), false)
            }
        } else {
            (0.0, true)
        };

        if !divergent && rng.uniform01() < accept_prob {
            q.copy_from_slice(&q_prop);
            grad.copy_from_slice(&grad_prop);
            lp = lp_prop;
        }

        if in_warmup {
            if config.adapt_step_size {
                eps = dual_avg.update(accept_prob);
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
            accept_sum += accept_prob;

            if divergent {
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
        mean_accept_prob: accept_sum / (config.num_samples as f64),
        divergences,
        mean_tree_depth: 0.0,
        total_leapfrog_steps,
    })
}

/// Run fixed-step HMC ([`hmc_sample`]) with exact gradients computed
/// automatically via a reusable zero-warm-allocation [`ReverseTape`].
///
/// # Errors
///
/// Propagates configuration or initial-evaluation errors from [`hmc_sample`].
#[cfg(feature = "differentiation")]
pub fn hmc_sample_tape<F>(
    initial: &[f64],
    config: &HmcConfig,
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

    hmc_sample(initial, config, |q, grad| {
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
