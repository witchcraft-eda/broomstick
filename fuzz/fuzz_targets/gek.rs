#![no_main]

use broomstick::interpolation::gp::{
    GaussianProcess, GpFitOptions, GpKernel, GradientEnhancedGp,
};
use libfuzzer_sys::fuzz_target;

fn read_f64s(data: &[u8], limit: usize) -> Vec<f64> {
    data.chunks_exact(8)
        .take(limit)
        .map(|chunk| {
            let v = f64::from_le_bytes(chunk.try_into().unwrap());
            if v.is_finite() {
                v.clamp(-10.0, 10.0)
            } else {
                0.0
            }
        })
        .collect()
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 64 {
        return;
    }

    let kernel_sel = data[0] % 3;
    let vals = read_f64s(&data[1..], 48);

    if vals.len() < 16 {
        return;
    }

    // Build 4 points in 2D with distinct deterministic offsets + fuzzed values/gradients.
    let pts_owned: [[f64; 2]; 4] = [
        [-1.0 + 0.1 * vals[0], -1.0 + 0.1 * vals[1]],
        [1.0 + 0.1 * vals[2], -1.0 + 0.1 * vals[3]],
        [-1.0 + 0.1 * vals[4], 1.0 + 0.1 * vals[5]],
        [1.0 + 0.1 * vals[6], 1.0 + 0.1 * vals[7]],
    ];
    let pts: [&[f64]; 4] = [&pts_owned[0], &pts_owned[1], &pts_owned[2], &pts_owned[3]];
    let ys = [vals[8], vals[9], vals[10], vals[11]];
    let gs_owned: [[f64; 2]; 4] = [
        [vals[12], vals[13]],
        [vals[14], vals[15]],
        [vals[0] * 0.5, vals[1] * 0.5],
        [vals[2] * 0.5, vals[3] * 0.5],
    ];
    let gs: [&[f64]; 4] = [&gs_owned[0], &gs_owned[1], &gs_owned[2], &gs_owned[3]];

    let kernel = match kernel_sel {
        0 => GpKernel::ArdSquaredExponential {
            length_scales: vec![0.8, 1.3],
            variance: 1.0,
        },
        1 => GpKernel::ArdMatern32 {
            length_scales: vec![0.8, 1.3],
            variance: 1.0,
        },
        _ => GpKernel::ArdMatern52 {
            length_scales: vec![0.8, 1.3],
            variance: 1.0,
        },
    };

    let query = [vals[4] * 0.25, vals[5] * 0.25];

    if let Ok(gp) = GaussianProcess::fit(&pts, &ys, kernel.clone(), 1e-4) {
        if let Ok(pred) = gp.predict_with_gradient(&query) {
            assert!(pred.mean.is_finite());
            assert!(pred.variance >= 0.0 && pred.variance.is_finite());
        }

        let g = gp.log_marginal_likelihood_gradient();
        assert!(g.d_log_variance.is_finite());
    }

    if let Ok(gek) = GradientEnhancedGp::fit(&pts, &ys, &gs, kernel.clone(), 1e-4, 1e-4) {
        if let Ok(pred) = gek.predict_with_gradient(&query) {
            assert!(pred.mean.is_finite());
            assert!(pred.variance >= 0.0 && pred.variance.is_finite());
        }

        let g = gek.log_marginal_likelihood_gradient();
        assert!(g.d_log_variance.is_finite());
    }

    let opts = GpFitOptions::default().with_max_iters(6);
    let _ = GradientEnhancedGp::fit_mle(&pts, &ys, &gs, kernel, 1e-3, 1e-3, opts);
});
