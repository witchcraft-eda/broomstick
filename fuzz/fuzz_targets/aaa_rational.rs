#![no_main]

use broomstick::Complex64;
use broomstick::interpolation::{
    AaaApproximant, AaaOptions, ComplexAaaApproximant, PassivityMode, StabilityPolicy,
    VectorAaaApproximant,
};
use libfuzzer_sys::fuzz_target;

fn read_f64_chunks(data: &[u8], limit: usize) -> Vec<f64> {
    data.chunks_exact(8)
        .take(limit)
        .map(|chunk| {
            let v = f64::from_le_bytes(chunk.try_into().unwrap());
            if v.is_finite() {
                v.clamp(-1e4, 1e4)
            } else {
                0.0
            }
        })
        .collect()
}

fuzz_target!(|data: &[u8]| {
    let vals = read_f64_chunks(data, 48);

    if vals.len() < 8 {
        return;
    }

    // Real AAA fuzzing: distinct sorted x nodes + arbitrary y samples.
    let n = (vals.len() / 2).min(24);
    let xs: Vec<f64> = (0..n).map(|i| -1.0 + 2.0 * (i as f64) / ((n - 1) as f64)).collect();
    let ys: Vec<f64> = vals[..n].to_vec();
    let opts = AaaOptions::default()
        .with_max_degree(8)
        .with_tol(1e-8)
        .with_lawson_iters(2);

    if let Ok(aaa) = AaaApproximant::fit(&xs, &ys, opts) {
        assert!(aaa.max_error().is_finite());
        let _ = aaa.eval(0.123);
        let _ = aaa.poles_residues();
        let _ = aaa.to_stable_pole_residue_model(&xs, &ys, StabilityPolicy::MirrorToLhp);
    }

    // Complex AAA + 2x2 Vector AAA fuzzing.
    let m = (vals.len() / 4).clamp(4, 12);
    let zs: Vec<Complex64> = (0..m)
        .map(|i| Complex64::new(0.0, -3.0 + 6.0 * (i as f64) / ((m - 1) as f64)))
        .collect();
    let fs: Vec<Complex64> = (0..m)
        .map(|i| Complex64::new(vals[2 * i], vals[2 * i + 1]))
        .collect();

    if let Ok(caaa) = ComplexAaaApproximant::fit(&zs, &fs, opts) {
        assert!(caaa.max_error().is_finite());
        let _ = caaa.poles_residues();
    }

    let mut hs = Vec::with_capacity(m * 4);

    for i in 0..m {
        let a = fs[i];
        let b = fs[(i + 1) % m] * 0.25;
        hs.extend_from_slice(&[a, b, b, a]);
    }

    if let Ok(vaaa) = VectorAaaApproximant::fit(2, 2, &zs, &hs, opts) {
        assert!(vaaa.max_error().is_finite());
        let _ = vaaa.eval(Complex64::new(0.0, 0.5));

        if let Ok(mut model) =
            vaaa.to_matrix_pole_residue_model(&zs, &hs, StabilityPolicy::MirrorToLhp)
        {
            assert!(model.is_stable());
            let _ = model.check_passivity(&[-1.0, 0.0, 1.0], PassivityMode::Scattering);
            let _ = model.enforce_passivity(&zs, &[-1.0, 0.0, 1.0], PassivityMode::Scattering, 5);
        }
    }
});
