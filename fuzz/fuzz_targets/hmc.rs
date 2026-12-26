#![no_main]

use broomstick::stats::mcmc::{
    HmcConfig, MassMatrixAdaptation, NutsConfig, effective_sample_size, hmc_sample, nuts_sample,
    split_rhat,
};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() < 24 {
        return;
    }

    let read_f64 = |off: usize| -> f64 {
        let v = f64::from_le_bytes(data[off..off + 8].try_into().unwrap());
        if v.is_finite() {
            v.clamp(-5.0, 5.0)
        } else {
            0.0
        }
    };

    let mu0 = read_f64(0);
    let mu1 = read_f64(8);
    let seed = u64::from_le_bytes(data[16..24].try_into().unwrap());

    let log_prob = |q: &[f64], grad: &mut [f64]| -> f64 {
        let d0 = q[0] - mu0;
        let d1 = q[1] - mu1;
        grad[0] = -d0;
        grad[1] = -2.0 * d1;
        -0.5 * d0 * d0 - d1 * d1
    };

    let nuts_cfg = NutsConfig {
        num_samples: 12,
        num_warmup: 12,
        initial_step_size: 0.25,
        max_tree_depth: 4,
        target_accept: 0.8,
        adapt_step_size: true,
        mass_matrix_adaptation: MassMatrixAdaptation::Diagonal,
        initial_mass_matrix: None,
        max_energy_error: 1_000.0,
        seed,
    };

    if let Ok(rep) = nuts_sample(&[0.0, 0.0], &nuts_cfg, log_prob) {
        assert_eq!(rep.num_samples, 12);
        assert!(rep.samples.iter().all(|v| v.is_finite()));
        let t0 = rep.parameter_trace(0);
        let _ = split_rhat(&[&t0]);
        let _ = effective_sample_size(&[&t0]);
    }

    let hmc_cfg = HmcConfig {
        num_samples: 8,
        num_warmup: 8,
        step_size: 0.2,
        num_leapfrog_steps: 4,
        target_accept: 0.65,
        adapt_step_size: true,
        mass_matrix_adaptation: MassMatrixAdaptation::None,
        initial_mass_matrix: None,
        max_energy_error: 1_000.0,
        seed: seed.wrapping_add(1),
    };

    if let Ok(rep) = hmc_sample(&[0.0, 0.0], &hmc_cfg, log_prob) {
        assert_eq!(rep.num_samples, 8);
        assert!(rep.samples.iter().all(|v| v.is_finite()));
    }
});
