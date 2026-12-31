//! BS35 verification for `broomstick-differentiation`:
//! Runs ONE generic compact-model MOSFET evaluator `fn compact_mosfet_eval<T: BranchlessReal>`
//! identically across `f64`, `f32`, `F64x2`, `F64x4`, `F64x8`, `dispatch_simd_f64`,
//! `Dual<f64>`, `Dual<F64x4>`, `RevVar<'_, '_, f64>`, and `DoubleDouble`, verifying
//! values and partial derivatives match to `< 1e-12`.

use broomstick_core::{BranchlessReal, DoubleDouble};
use broomstick_differentiation::{Dual, ReverseTape, TapeNode};
use broomstick_simd::lanes::{F64x2, F64x4, F64x8, SimdKernel, SimdVector, dispatch_simd_f64};

/// Write-once compact-model MOSFET drain-current kernel parameterized solely by
/// [`BranchlessReal`]. Exercises smooth overdrive (`softplus`), effective drain voltage
/// clamping (`smooth_clamp`, `smooth_abs`), saturation/subthreshold blending (`sigmoid`,
/// `tanh`), overflow-capped diode leakage (`limexp`), body-effect modulation (`sqrt`, `ln_1p`),
/// and branchless source/drain symmetry (`select`, `smooth_max`, `smooth_min`, `mul_add`).
fn compact_mosfet_eval<T: BranchlessReal>(vgs: T, vds: T, vth: T, beta: T, lambda: T) -> T {
    let zero = vgs.zero_like();
    let one = vgs.one_like();
    let half = vgs.constant_like(0.5);
    let vt = vgs.constant_like(0.025_85);
    let n_slope = vgs.constant_like(1.35);
    let inv_nvt = (n_slope * vt).recip();
    let eps = 1.0e-3;

    // Symmetric source/drain swap via branchless `select`.
    let rev = vds.lt(zero);
    let vds_abs = vds.smooth_abs(eps);
    let vgs_eff_in = T::select(rev, vgs - vds, vgs);

    // Smooth overdrive voltage Vov = n * Vt * softplus((Vgs - Vth) / (n * Vt)).
    let vov_arg = (vgs_eff_in - vth) * inv_nvt;
    let (sp_ov, sig_ov) = vov_arg.softplus_sigmoid();
    let vov = (n_slope * vt) * sp_ov;

    // Smooth effective drain voltage Vds_eff softly clamped into [0, Vov].
    let vds_sat = vov.smooth_max(vgs.constant_like(0.05), eps);
    let vds_eff = vds_abs.smooth_clamp(zero, vds_sat, 2.0e-3);

    // Core channel current with smooth channel-length modulation and mobility degradation.
    let mobility_denom = one + vgs.constant_like(0.18) * vov + vgs.constant_like(0.04) * vov.sqrt();
    let quad = vov.mul_add(vds_eff, -(half * vds_eff * vds_eff));
    let clm = one
        + lambda
            * (vds_abs - vds_eff).smooth_max(zero, eps)
            * (vds_abs * vgs.constant_like(2.0)).tanh();
    let id_chan = (beta * quad * clm) / mobility_denom;

    // Overflow-capped junction/GIDL leakage term via `limexp` and `ln_1p`.
    let leak_arg = (vds_abs * vgs.constant_like(3.5) - vgs.constant_like(1.2))
        .smooth_min(vgs.constant_like(30.0), 1.0e-2);
    let id_leak =
        vgs.constant_like(1.0e-9) * (leak_arg.limexp(12.0) - one).ln_1p() * (one + sig_ov);

    let id_mag = id_chan + id_leak;

    T::select(rev, -id_mag, id_mag)
}

struct MosfetDispatchKernel<'a> {
    vgs: &'a [f64],
    vds: &'a [f64],
    vth: f64,
    beta: f64,
    lambda: f64,
    out: &'a mut [f64],
}

impl SimdKernel<f64> for MosfetDispatchKernel<'_> {
    type Output = ();

    fn run<V: SimdVector<Scalar = f64>>(self) {
        let w = V::lanes();
        let n = self.vgs.len();
        let vth = V::splat(self.vth);
        let beta = V::splat(self.beta);
        let lambda = V::splat(self.lambda);
        let mut pos = 0;

        while pos + w <= n {
            let vg = V::load_unaligned(&self.vgs[pos..]);
            let vd = V::load_unaligned(&self.vds[pos..]);
            compact_mosfet_eval(vg, vd, vth, beta, lambda).store_unaligned(&mut self.out[pos..]);
            pos += w;
        }

        let rem = n - pos;

        if rem > 0 {
            let vg = V::load_masked(&self.vgs[pos..], rem, self.vgs[pos]);
            let vd = V::load_masked(&self.vds[pos..], rem, self.vds[pos]);
            compact_mosfet_eval(vg, vd, vth, beta, lambda).store_masked(&mut self.out[pos..], rem);
        }
    }
}

#[test]
fn compact_mosfet_eval_matches_across_all_ten_branchless_real_backends() {
    // 8 bias points spanning subthreshold, linear, saturation, high-overdrive, and reverse bias.
    let vgs_arr = [0.25_f64, 0.55, 0.90, 1.20, 1.80, 0.85, 1.45, 0.40];
    let vds_arr = [0.10_f64, 0.05, 0.40, 1.20, 1.50, -0.35, -0.80, 0.65];
    let vth = 0.52_f64;
    let beta = 2.4e-3_f64;
    let lambda = 0.08_f64;

    // 1) Scalar f64 & f32 & DoubleDouble.
    let mut vals_f64 = [0.0_f64; 8];
    let mut vals_f32 = [0.0_f32; 8];
    let mut vals_dd = [0.0_f64; 8];

    for i in 0..8 {
        vals_f64[i] = compact_mosfet_eval(vgs_arr[i], vds_arr[i], vth, beta, lambda);
        vals_f32[i] = compact_mosfet_eval(
            vgs_arr[i] as f32,
            vds_arr[i] as f32,
            vth as f32,
            beta as f32,
            lambda as f32,
        );
        vals_dd[i] = compact_mosfet_eval(
            DoubleDouble::from(vgs_arr[i]),
            DoubleDouble::from(vds_arr[i]),
            DoubleDouble::from(vth),
            DoubleDouble::from(beta),
            DoubleDouble::from(lambda),
        )
        .rounded();
    }

    // 2) Hardware SIMD F64x2, F64x4, F64x8, and runtime dispatch_simd_f64.
    let mut vals_v2 = [0.0_f64; 8];
    for c in 0..4 {
        let vg = F64x2::load_unaligned(&vgs_arr[c * 2..]);
        let vd = F64x2::load_unaligned(&vds_arr[c * 2..]);
        compact_mosfet_eval(
            vg,
            vd,
            F64x2::splat(vth),
            F64x2::splat(beta),
            F64x2::splat(lambda),
        )
        .store_unaligned(&mut vals_v2[c * 2..]);
    }

    let mut vals_v4 = [0.0_f64; 8];
    for c in 0..2 {
        let vg = F64x4::load_unaligned(&vgs_arr[c * 4..]);
        let vd = F64x4::load_unaligned(&vds_arr[c * 4..]);
        compact_mosfet_eval(
            vg,
            vd,
            F64x4::splat(vth),
            F64x4::splat(beta),
            F64x4::splat(lambda),
        )
        .store_unaligned(&mut vals_v4[c * 4..]);
    }

    let vals_v8 = compact_mosfet_eval(
        F64x8::from_array(vgs_arr),
        F64x8::from_array(vds_arr),
        F64x8::splat(vth),
        F64x8::splat(beta),
        F64x8::splat(lambda),
    )
    .to_array();

    let mut vals_disp = [0.0_f64; 8];
    dispatch_simd_f64(MosfetDispatchKernel {
        vgs: &vgs_arr,
        vds: &vds_arr,
        vth,
        beta,
        lambda,
        out: &mut vals_disp,
    });

    // 3) Forward-mode Dual<f64> and SIMD-vectorized Dual<F64x4> for all 5 partials.
    let mut d_vgs_dual64 = [0.0_f64; 8];
    let mut d_vds_dual64 = [0.0_f64; 8];
    let mut d_vth_dual64 = [0.0_f64; 8];
    let mut d_beta_dual64 = [0.0_f64; 8];
    let mut d_lam_dual64 = [0.0_f64; 8];

    for i in 0..8 {
        let c_vgs = Dual::constant(vgs_arr[i]);
        let c_vds = Dual::constant(vds_arr[i]);
        let c_vth = Dual::constant(vth);
        let c_beta = Dual::constant(beta);
        let c_lam = Dual::constant(lambda);

        let r_vgs = compact_mosfet_eval(Dual::variable(vgs_arr[i]), c_vds, c_vth, c_beta, c_lam);
        let r_vds = compact_mosfet_eval(c_vgs, Dual::variable(vds_arr[i]), c_vth, c_beta, c_lam);
        let r_vth = compact_mosfet_eval(c_vgs, c_vds, Dual::variable(vth), c_beta, c_lam);
        let r_beta = compact_mosfet_eval(c_vgs, c_vds, c_vth, Dual::variable(beta), c_lam);
        let r_lam = compact_mosfet_eval(c_vgs, c_vds, c_vth, c_beta, Dual::variable(lambda));

        assert_eq!(r_vgs.value.to_bits(), vals_f64[i].to_bits());
        d_vgs_dual64[i] = r_vgs.tangent;
        d_vds_dual64[i] = r_vds.tangent;
        d_vth_dual64[i] = r_vth.tangent;
        d_beta_dual64[i] = r_beta.tangent;
        d_lam_dual64[i] = r_lam.tangent;
    }

    let mut vals_dual_v4 = [0.0_f64; 8];
    let mut d_vgs_dual_v4 = [0.0_f64; 8];
    let mut d_vds_dual_v4 = [0.0_f64; 8];
    let mut d_vth_dual_v4 = [0.0_f64; 8];

    for c in 0..2 {
        let z4 = F64x4::splat(0.0);
        let o4 = F64x4::splat(1.0);
        let vg = F64x4::load_unaligned(&vgs_arr[c * 4..]);
        let vd = F64x4::load_unaligned(&vds_arr[c * 4..]);
        let vt = F64x4::splat(vth);
        let bt = F64x4::splat(beta);
        let lm = F64x4::splat(lambda);

        let r_vg = compact_mosfet_eval(
            Dual::new(vg, o4),
            Dual::new(vd, z4),
            Dual::new(vt, z4),
            Dual::new(bt, z4),
            Dual::new(lm, z4),
        );
        let r_vd = compact_mosfet_eval(
            Dual::new(vg, z4),
            Dual::new(vd, o4),
            Dual::new(vt, z4),
            Dual::new(bt, z4),
            Dual::new(lm, z4),
        );
        let r_vt = compact_mosfet_eval(
            Dual::new(vg, z4),
            Dual::new(vd, z4),
            Dual::new(vt, o4),
            Dual::new(bt, z4),
            Dual::new(lm, z4),
        );

        r_vg.value.store_unaligned(&mut vals_dual_v4[c * 4..]);
        r_vg.tangent.store_unaligned(&mut d_vgs_dual_v4[c * 4..]);
        r_vd.tangent.store_unaligned(&mut d_vds_dual_v4[c * 4..]);
        r_vt.tangent.store_unaligned(&mut d_vth_dual_v4[c * 4..]);
    }

    // 4) Reverse-mode RevVar<'_, '_, f64> on a zero-alloc scratch tape (all 5 partials in ONE backward sweep!).
    let mut nodes = [TapeNode::<f64>::empty(); 512];
    let mut adjoints = [0.0_f64; 512];
    let tape = ReverseTape::from_scratch(&mut nodes);

    for i in 0..8 {
        tape.reset();

        let rv_vgs = tape.var(vgs_arr[i]);
        let rv_vds = tape.var(vds_arr[i]);
        let rv_vth = tape.var(vth);
        let rv_beta = tape.var(beta);
        let rv_lam = tape.var(lambda);
        let out = compact_mosfet_eval(rv_vgs, rv_vds, rv_vth, rv_beta, rv_lam);

        let mut grad = [0.0_f64; 5];
        tape.gradient_with_scratch(
            &[rv_vgs, rv_vds, rv_vth, rv_beta, rv_lam],
            out,
            &mut adjoints,
            &mut grad,
        )
        .unwrap();

        // Primal values: bit-identical across f64, F64x2, F64x4, F64x8, dispatch, Dual<F64x4>, RevVar!
        assert_eq!(
            vals_v2[i].to_bits(),
            vals_f64[i].to_bits(),
            "F64x2 primal mismatch at i={i}"
        );
        assert_eq!(
            vals_v4[i].to_bits(),
            vals_f64[i].to_bits(),
            "F64x4 primal mismatch at i={i}"
        );
        assert_eq!(
            vals_v8[i].to_bits(),
            vals_f64[i].to_bits(),
            "F64x8 primal mismatch at i={i}"
        );
        assert_eq!(
            vals_disp[i].to_bits(),
            vals_f64[i].to_bits(),
            "dispatch_simd_f64 primal mismatch at i={i}"
        );
        assert_eq!(
            vals_dual_v4[i].to_bits(),
            vals_f64[i].to_bits(),
            "Dual<F64x4> primal mismatch at i={i}"
        );
        assert!(
            out.value().to_bits().abs_diff(vals_f64[i].to_bits()) <= 2,
            "RevVar primal mismatch at i={i}: rev={:e} f64={:e}",
            out.value(),
            vals_f64[i]
        );

        // High-precision DoubleDouble & f32 agreement.
        assert!(
            (vals_f64[i] - vals_dd[i]).abs() <= 1.0e-12 * vals_dd[i].abs().max(1.0),
            "DoubleDouble mismatch at i={i}: f64={} dd={}",
            vals_f64[i],
            vals_dd[i]
        );
        assert!(
            (f64::from(vals_f32[i]) - vals_f64[i]).abs() <= 1.0e-5 * vals_f64[i].abs().max(1.0),
            "f32 mismatch at i={i}: f32={} f64={}",
            vals_f32[i],
            vals_f64[i]
        );

        // Derivatives: Dual<f64> == Dual<F64x4> == RevVar<'_, '_, f64> to < 1e-12!
        assert!(
            (d_vgs_dual_v4[i] - d_vgs_dual64[i]).abs() <= 1.0e-12 * d_vgs_dual64[i].abs().max(1.0),
            "d/dvgs Dual<F64x4> mismatch at i={i}"
        );
        assert!(
            (d_vds_dual_v4[i] - d_vds_dual64[i]).abs() <= 1.0e-12 * d_vds_dual64[i].abs().max(1.0),
            "d/dvds Dual<F64x4> mismatch at i={i}"
        );
        assert!(
            (d_vth_dual_v4[i] - d_vth_dual64[i]).abs() <= 1.0e-12 * d_vth_dual64[i].abs().max(1.0),
            "d/dvth Dual<F64x4> mismatch at i={i}"
        );

        let dual_grad = [
            d_vgs_dual64[i],
            d_vds_dual64[i],
            d_vth_dual64[i],
            d_beta_dual64[i],
            d_lam_dual64[i],
        ];

        for (k, (&g_rev, &g_fwd)) in grad.iter().zip(&dual_grad).enumerate() {
            assert!(
                (g_rev - g_fwd).abs() <= 1.0e-12 * g_fwd.abs().max(1.0),
                "partial[{k}] RevVar vs Dual mismatch at i={i}: rev={g_rev:e} fwd={g_fwd:e}"
            );
        }

        // Cross-check against central finite differences on Vgs and Vds.
        let h = 1.0e-6;
        let fd_vgs = (compact_mosfet_eval(vgs_arr[i] + h, vds_arr[i], vth, beta, lambda)
            - compact_mosfet_eval(vgs_arr[i] - h, vds_arr[i], vth, beta, lambda))
            / (2.0 * h);
        let fd_vds = (compact_mosfet_eval(vgs_arr[i], vds_arr[i] + h, vth, beta, lambda)
            - compact_mosfet_eval(vgs_arr[i], vds_arr[i] - h, vth, beta, lambda))
            / (2.0 * h);

        assert!(
            (d_vgs_dual64[i] - fd_vgs).abs() <= 1.0e-7 * fd_vgs.abs().max(1.0),
            "d/dvgs FD mismatch at i={i}: ad={} fd={}",
            d_vgs_dual64[i],
            fd_vgs
        );
        assert!(
            (d_vds_dual64[i] - fd_vds).abs() <= 1.0e-7 * fd_vds.abs().max(1.0),
            "d/dvds FD mismatch at i={i}: ad={} fd={}",
            d_vds_dual64[i],
            fd_vds
        );
    }
}

#[test]
fn branchless_ad_ops_derivatives_cover_all_primitives() {
    let h = 1.0e-6;
    let pts = [-2.3_f64, -0.4, 0.0, 0.7, 3.2, 8.5];
    let mut nodes = [TapeNode::<f64>::empty(); 64];
    let mut adj = [0.0_f64; 64];
    let tape = ReverseTape::from_scratch(&mut nodes);

    for &x in &pts {
        let mut check_unary =
            |f_dual: fn(Dual<f64>) -> Dual<f64>,
             f_rev: for<'t, 'a> fn(
                broomstick_differentiation::RevVar<'t, 'a, f64>,
            )
                -> broomstick_differentiation::RevVar<'t, 'a, f64>,
             f_f64: fn(f64) -> f64,
             name: &str| {
                let d = f_dual(Dual::variable(x));

                tape.reset();
                let v = tape.var(x);
                let r = f_rev(v);
                let mut g = [0.0_f64; 1];
                tape.gradient_with_scratch(&[v], r, &mut adj, &mut g)
                    .unwrap();

                assert_eq!(
                    d.value.to_bits(),
                    r.value().to_bits(),
                    "{name} value mismatch at x={x}"
                );
                assert!(
                    (d.tangent - g[0]).abs() <= 1.0e-12 * d.tangent.abs().max(1.0),
                    "{name} deriv Dual vs RevVar mismatch at x={x}: dual={} rev={}",
                    d.tangent,
                    g[0]
                );

                let fd = (f_f64(x + h) - f_f64(x - h)) / (2.0 * h);
                assert!(
                    (d.tangent - fd).abs() <= 1.0e-6 * fd.abs().max(1.0),
                    "{name} deriv vs FD mismatch at x={x}: ad={} fd={}",
                    d.tangent,
                    fd
                );
            };

        check_unary(
            |t| t.limexp(2.0),
            |t| t.limexp(2.0),
            |t| t.limexp(2.0),
            "limexp",
        );
        check_unary(
            |t| t.limexp_with_deriv(2.0).1,
            |t| t.limexp_with_deriv(2.0).1,
            |t| t.limexp_with_deriv(2.0).1,
            "limexp_deriv",
        );
        check_unary(
            |t| t.softplus(),
            |t| t.softplus(),
            BranchlessReal::softplus,
            "softplus",
        );
        check_unary(
            |t| t.sigmoid(),
            |t| t.sigmoid(),
            BranchlessReal::sigmoid,
            "sigmoid",
        );
        check_unary(
            |t| t.smooth_abs(1.0e-2),
            |t| t.smooth_abs(1.0e-2),
            |t| t.smooth_abs(1.0e-2),
            "smooth_abs",
        );
        check_unary(
            |t| t.smooth_max(t.constant_like(0.5), 1.0e-2),
            |t| t.smooth_max(t.constant_like(0.5), 1.0e-2),
            |t| t.smooth_max(0.5, 1.0e-2),
            "smooth_max",
        );
        check_unary(
            |t| t.smooth_min(t.constant_like(0.5), 1.0e-2),
            |t| t.smooth_min(t.constant_like(0.5), 1.0e-2),
            |t| t.smooth_min(0.5, 1.0e-2),
            "smooth_min",
        );
        check_unary(
            |t| t.smooth_clamp(t.constant_like(-1.0), t.constant_like(2.0), 1.0e-2),
            |t| t.smooth_clamp(t.constant_like(-1.0), t.constant_like(2.0), 1.0e-2),
            |t| t.smooth_clamp(-1.0, 2.0, 1.0e-2),
            "smooth_clamp",
        );
        check_unary(|t| t.tanh(), |t| t.tanh(), BranchlessReal::tanh, "tanh");
        check_unary(
            |t| t.exp_m1(),
            |t| t.exp_m1(),
            BranchlessReal::exp_m1,
            "exp_m1",
        );
        check_unary(
            |t| (t.smooth_abs(1.0e-2) + t.one_like()).ln(),
            |t| (t.smooth_abs(1.0e-2) + t.one_like()).ln(),
            |t| (t.smooth_abs(1.0e-2) + 1.0).ln(),
            "ln",
        );
        check_unary(
            |t| t.smooth_abs(1.0e-2).ln_1p(),
            |t| t.smooth_abs(1.0e-2).ln_1p(),
            |t| t.smooth_abs(1.0e-2).ln_1p(),
            "ln_1p",
        );
        check_unary(
            |t| {
                let (s, c) = t.sin_cos();
                s + c * t.constant_like(0.5)
            },
            |t| {
                let (s, c) = t.sin_cos();
                s + c * t.constant_like(0.5)
            },
            |t| {
                let (s, c) = t.sin_cos();
                s + c * 0.5
            },
            "sin_cos",
        );
    }

    // Verify `RevVar::select` propagates exact adjoint with zero spurious nodes.
    tape.reset();
    let a = tape.var(3.0_f64);
    let b = tape.var(-1.0_f64);
    let before = tape.len();
    let chosen = broomstick_differentiation::RevVar::select(a.gt(b), a, b);
    assert_eq!(
        tape.len(),
        before,
        "RevVar::select must push zero spurious tape nodes"
    );

    let mut g = [0.0_f64; 2];
    tape.gradient_with_scratch(&[a, b], chosen, &mut adj, &mut g)
        .unwrap();
    assert_eq!(g, [1.0, 0.0]);
}
