#![no_main]

use broomstick::stats::ContinuousDistribution;
use broomstick::stats::extreme::{Gev, Gpd, fit_pot_mle, fit_pot_pwm};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() < 32 {
        return;
    }

    let mut vals: Vec<f64> = data
        .chunks_exact(8)
        .take(64)
        .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()))
        .collect();

    if vals.len() < 4 {
        return;
    }

    let threshold = vals.remove(0);

    if let Ok(fit) = fit_pot_pwm(&vals, threshold) {
        let q = fit.gpd.sf_quantile(0.25).unwrap_or(0.0);
        assert!(q.is_finite() || q.is_infinite());
    }

    if let Ok(fit) = fit_pot_mle(&vals, threshold) {
        let c0 = fit.gpd.cdf(threshold);
        let c1 = fit.gpd.cdf(threshold + fit.gpd.scale());
        assert!(c0 <= c1 + 1e-12);
    }

    if let Ok(gpd) = Gpd::new(vals[0], vals[1], vals[2]) {
        let _ = gpd.cdf(vals[0] + 1.0);
        let _ = gpd.sf(vals[0] + 1.0);
    }

    if let Ok(gev) = Gev::new(vals[0], vals[1], vals[2]) {
        let _ = gev.cdf(vals[0]);
        let _ = gev.sf(vals[0]);
    }
});
