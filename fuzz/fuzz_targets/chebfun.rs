#![no_main]

use broomstick::interpolation::{ChebFun1D, RobinBc, solve_bvp_1d};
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
    if data.len() < 32 {
        return;
    }

    let vals = read_f64s(data, 12);

    if vals.len() < 4 {
        return;
    }

    let a = vals[0].min(vals[1]);
    let b = vals[0].max(vals[1]);

    if !(b - a > 1e-3 && (b - a).is_finite()) {
        return;
    }

    let freq = vals[2].clamp(-6.0, 6.0);
    let shift = vals[3].clamp(-2.0, 2.0);

    if let Ok(f) = ChebFun1D::from_fn_with_max_degree(a, b, 1e-10, 64, |x| {
        (freq * x).sin() + shift * x
    }) {
        let mid = a.midpoint(b);

        if let Ok(y) = f.eval(mid) {
            assert!(y.is_finite());
        }

        let df = f.diff();
        let _ = df.eval(mid);
        let integral = f.integrate();
        assert!(integral.is_finite());

        if let Ok(roots) = f.roots() {
            for r in roots {
                assert!(r >= a - 1e-9 && r <= b + 1e-9);
            }
        }
    }

    // Exercise 1D Dirichlet BVP collocation on bounded smooth coefficients.
    let c0 = -vals[2].abs().clamp(0.1, 4.0);
    let _ = solve_bvp_1d(
        a,
        b,
        RobinBc::dirichlet(vals[3]),
        RobinBc::dirichlet(-vals[3]),
        1e-9,
        |_| 1.0,
        |_| 0.0,
        |_| c0,
        |x| (freq * x).cos(),
    );
});
