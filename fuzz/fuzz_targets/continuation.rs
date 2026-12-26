#![no_main]

use broomstick::roots::{ContinuationOptions, ContinuationStepper};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() < 24 {
        return;
    }

    let a = f64::from_le_bytes(data[0..8].try_into().unwrap());
    let b = f64::from_le_bytes(data[8..16].try_into().unwrap());
    let ds = f64::from_le_bytes(data[16..24].try_into().unwrap());

    if !a.is_finite() || !b.is_finite() || !ds.is_finite() {
        return;
    }

    let a = a.clamp(-5.0, 5.0);
    let b = b.clamp(-5.0, 5.0);
    let ds = ds.abs().clamp(1e-3, 0.5);

    // Parameterized fold curve: F(x, lambda) = x^2 - lambda + a*x + b = 0,
    // starting at exact solution (x0 = 0, lambda0 = b).
    let opts = ContinuationOptions::default()
        .with_initial_step(ds)
        .with_step_bounds(1e-5, 1.0)
        .with_tol(1e-10);

    let eval_f = |x: &[f64], lam: f64, out: &mut [f64]| {
        out[0] = x[0] * x[0] - lam + a * x[0] + b;
    };
    let eval_j = |x: &[f64], _lam: f64, fx: &mut [f64], fl: &mut [f64]| {
        fx[0] = 2.0 * x[0] + a;
        fl[0] = -1.0;
    };

    if let Ok(mut stepper) = ContinuationStepper::new(&[0.0], b, 1.0, opts, eval_j) {
        for _ in 0..8 {
            if let Ok(rep) = stepper.step(eval_f, eval_j) {
                assert!(rep.residual_norm.is_finite());
                assert!(stepper.lambda().is_finite());
                assert!(stepper.state()[0].is_finite());
            } else {
                break;
            }
        }
    }
});
