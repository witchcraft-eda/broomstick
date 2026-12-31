//! Integration tests for BS38: Implicit Function Theorem (IFT) differentiation
//! (`implicit_vjp_into`, `implicit_vjp_tape_into`, `implicit_jvp_into`,
//! `implicit_jvp_dual_into`, `implicit_jacobian_into`, `DenseLu`, `DenseLinearSolver`)
//! and compiled expression graph replay (`GraphBuilder`, `CompiledTape`,
//! `CompiledTapeRef`, scalar/adjoint/`DualBatch`/SIMD-lane replay) with zero
//! warm heap allocations.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use broomstick_core::Float;
use broomstick_core::smooth::{smooth_abs, smooth_clamp, smooth_exp_lim, smooth_max, smooth_min};
#[cfg(feature = "serde")]
use broomstick_differentiation::CompiledTape;
use broomstick_differentiation::{
    CompiledBatchWorkspace, CompiledDualBatchWorkspace, CompiledError, CompiledTapeRef,
    CompiledWorkspace, DenseLinearSolver, DenseLu, Dual, DualBatch, GraphBuilder, ImplicitError,
    ImplicitWorkspace, Instruction, OpCode, RevVar, ReverseTape, TapeNode, implicit_jacobian_into,
    implicit_jvp_dual_into, implicit_jvp_into, implicit_vjp_into, implicit_vjp_tape_into,
};

struct CountingAlloc;

thread_local! {
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: delegates directly to `System` allocator while counting allocations
// on the current thread so parallel test threads do not interfere.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get() + 1));
        let _ = THREAD_ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
        // SAFETY: forwards to global `System` allocator with identical layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwards to global `System` allocator with identical pointer/layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get() + 1));
        let _ = THREAD_ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
        // SAFETY: forwards to global `System` allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn alloc_count() -> usize {
    THREAD_ALLOCS.with(Cell::get)
}

fn alloc_bytes() -> usize {
    THREAD_ALLOC_BYTES.with(Cell::get)
}

/// 2-node nonlinear diode-resistor circuit equilibrium `F(x, p) = 0`:
/// - `x = [v1, v2]` (node voltages)
/// - `p = [v_src, r1, r2, i_sat, v_t]`
///
/// KCL at node 1: `(v1 - v_src) / r1 + (v1 - v2) / r2 + i_sat * (exp(v1 / v_t) - 1) = 0`
/// KCL at node 2: `(v2 - v1) / r2 + i_sat * (exp(v2 / v_t) - 1) + 0.25 * v2 * v2 = 0`
fn diode_network_residual_dual<F: Float>(x: &[Dual<F>], p: &[Dual<F>], out: &mut [Dual<F>]) {
    let v1 = x[0];
    let v2 = x[1];
    let v_src = p[0];
    let r1 = p[1];
    let r2 = p[2];
    let i_sat = p[3];
    let v_t = p[4];

    let i_d1 = i_sat * (v1 / v_t).exp_m1();
    let i_d2 = i_sat * (v2 / v_t).exp_m1();

    out[0] = (v1 - v_src) / r1 + (v1 - v2) / r2 + i_d1;
    out[1] = (v2 - v1) / r2 + i_d2 + v2 * v2 * F::from_f64(0.25);
}

fn diode_network_residual_tape<'t, 'a, F: Float>(
    _tape: &'t ReverseTape<'a, F>,
    x: &[RevVar<'t, 'a, F>],
    p: &[RevVar<'t, 'a, F>],
    out: &mut [RevVar<'t, 'a, F>],
) {
    let v1 = x[0];
    let v2 = x[1];
    let v_src = p[0];
    let r1 = p[1];
    let r2 = p[2];
    let i_sat = p[3];
    let v_t = p[4];

    let i_d1 = i_sat * (v1 / v_t).exp_m1();
    let i_d2 = i_sat * (v2 / v_t).exp_m1();

    out[0] = (v1 - v_src) / r1 + (v1 - v2) / r2 + i_d1;
    out[1] = (v2 - v1) / r2 + i_d2 + v2 * v2 * F::from_f64(0.25);
}

fn solve_diode_network(p: &[f64; 5]) -> [f64; 2] {
    let mut x = [0.5_f64, 0.3_f64];
    let mut solver = DenseLinearSolver::<f64>::new(2);

    for _ in 0..40 {
        let mut f_val = [0.0; 2];
        let mut jac = [0.0; 4];

        for col in 0..2 {
            let mut xd = [Dual::constant(x[0]), Dual::constant(x[1])];
            xd[col].tangent = 1.0;

            let pd = [
                Dual::constant(p[0]),
                Dual::constant(p[1]),
                Dual::constant(p[2]),
                Dual::constant(p[3]),
                Dual::constant(p[4]),
            ];
            let mut fd = [Dual::constant(0.0); 2];

            diode_network_residual_dual(&xd, &pd, &mut fd);

            if col == 0 {
                f_val[0] = fd[0].value;
                f_val[1] = fd[1].value;
            }

            jac[col] = fd[0].tangent;
            jac[2 + col] = fd[1].tangent;
        }

        if f_val[0].abs().max(f_val[1].abs()) < 1.0e-15 {
            break;
        }

        let rhs = [-f_val[0], -f_val[1]];
        let mut dx = [0.0; 2];

        solver.factorize(&jac, 2).unwrap();
        solver.solve_into(&rhs, &mut dx).unwrap();

        x[0] += dx[0];
        x[1] += dx[1];
    }

    x
}

/// 3-variable coupled nonlinear equilibrium with non-symmetric Jacobian forcing LU pivoting.
fn coupled3_residual_dual<F: Float>(x: &[Dual<F>], p: &[Dual<F>], out: &mut [Dual<F>]) {
    let (x0, x1, x2) = (x[0], x[1], x[2]);
    let (p0, p1, p2, p3) = (p[0], p[1], p[2], p[3]);

    // Deliberately place small/zero leading diagonal on eq 0 so partial pivoting is exercised.
    out[0] = x0 * F::from_f64(0.01) + x1.exp() - p0 * x2 - p1;
    out[1] = x0 * x0 + p2 * x1.sin() + x2 - p3;
    out[2] = (x0 * x0 + F::from_f64(2.0)).ln() + x1 * x2 - p0 * p2 + p1 * x2;
}

fn coupled3_residual_tape<'t, 'a, F: Float>(
    _tape: &'t ReverseTape<'a, F>,
    x: &[RevVar<'t, 'a, F>],
    p: &[RevVar<'t, 'a, F>],
    out: &mut [RevVar<'t, 'a, F>],
) {
    let (x0, x1, x2) = (x[0], x[1], x[2]);
    let (p0, p1, p2, p3) = (p[0], p[1], p[2], p[3]);

    out[0] = x0 * F::from_f64(0.01) + x1.exp() - p0 * x2 - p1;
    out[1] = x0 * x0 + p2 * x1.sin() + x2 - p3;
    out[2] = (x0 * x0 + F::from_f64(2.0)).ln() + x1 * x2 - p0 * p2 + p1 * x2;
}

fn solve_coupled3(p: &[f64; 4]) -> [f64; 3] {
    let mut x = [0.7_f64, 0.3, 0.6];
    let mut solver = DenseLinearSolver::<f64>::new(3);

    for _ in 0..80 {
        let mut f_val = [0.0; 3];
        let mut jac = [0.0; 9];

        for col in 0..3 {
            let mut xd = [
                Dual::constant(x[0]),
                Dual::constant(x[1]),
                Dual::constant(x[2]),
            ];
            xd[col].tangent = 1.0;

            let pd = [
                Dual::constant(p[0]),
                Dual::constant(p[1]),
                Dual::constant(p[2]),
                Dual::constant(p[3]),
            ];
            let mut fd = [Dual::constant(0.0); 3];

            coupled3_residual_dual(&xd, &pd, &mut fd);

            if col == 0 {
                for r in 0..3 {
                    f_val[r] = fd[r].value;
                }
            }

            for r in 0..3 {
                jac[r * 3 + col] = fd[r].tangent;
            }
        }

        if f_val.iter().map(|v| v.abs()).fold(0.0_f64, f64::max) < 1.0e-14 {
            return x;
        }

        let rhs = [-f_val[0], -f_val[1], -f_val[2]];
        let mut dx = [0.0; 3];

        solver.factorize(&jac, 3).unwrap();
        solver.solve_into(&rhs, &mut dx).unwrap();

        let step_norm = dx.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let alpha = if step_norm > 0.5 {
            0.5 / step_norm
        } else {
            1.0
        };

        for i in 0..3 {
            x[i] += alpha * dx[i];
        }
    }

    panic!("solve_coupled3 did not converge");
}

#[cfg(feature = "complex")]
fn solve_coupled3_complex(
    p: &[broomstick_complex::Complex<f64>; 4],
) -> [broomstick_complex::Complex<f64>; 3] {
    use broomstick_complex::Complex;

    let mut x = [
        Complex::new(0.7, 0.0),
        Complex::new(0.3, 0.0),
        Complex::new(0.6, 0.0),
    ];

    for _ in 0..80 {
        let (x0, x1, x2) = (x[0], x[1], x[2]);
        let (p0, p1, p2, p3) = (p[0], p[1], p[2], p[3]);

        let f0 = Complex::new(0.01, 0.0) * x0 + x1.exp() - p0 * x2 - p1;
        let f1 = x0 * x0 + p2 * x1.sin() + x2 - p3;
        let f2 = (x0 * x0 + Complex::new(2.0, 0.0)).ln() + x1 * x2 - p0 * p2 + p1 * x2;

        let res_norm = f0.norm().max(f1.norm()).max(f2.norm());

        if res_norm < 1.0e-14 {
            return x;
        }

        // Exact complex 3x3 Jacobian for Newton refinement in C^3.
        let mut a = [
            [Complex::new(0.01, 0.0), x1.exp(), -p0],
            [
                Complex::new(2.0, 0.0) * x0,
                p2 * x1.cos(),
                Complex::new(1.0, 0.0),
            ],
            [
                (Complex::new(2.0, 0.0) * x0) / (x0 * x0 + Complex::new(2.0, 0.0)),
                x2,
                x1 + p1,
            ],
        ];
        let mut b = [-f0, -f1, -f2];

        // Partial pivoting Gaussian elimination in C^3.
        for k in 0..3 {
            let mut piv = k;
            let mut best = a[k][k].norm();

            for (i, row) in a.iter().enumerate().skip(k + 1) {
                if row[k].norm() > best {
                    best = row[k].norm();
                    piv = i;
                }
            }

            a.swap(k, piv);
            b.swap(k, piv);

            for i in (k + 1)..3 {
                let fac = a[i][k] / a[k][k];

                for j in (k + 1)..3 {
                    a[i][j] -= fac * a[k][j];
                }

                b[i] -= fac * b[k];
            }
        }

        let mut dx = [Complex::new(0.0, 0.0); 3];

        for i in (0..3).rev() {
            let mut s = b[i];

            for j in (i + 1)..3 {
                s -= a[i][j] * dx[j];
            }

            dx[i] = s / a[i][i];
        }

        let step_norm = dx[0].norm().max(dx[1].norm()).max(dx[2].norm());
        let alpha = if step_norm > 0.5 {
            0.5 / step_norm
        } else {
            1.0
        };

        for i in 0..3 {
            x[i] += Complex::new(alpha, 0.0) * dx[i];
        }
    }

    panic!("solve_coupled3_complex did not converge");
}

#[test]
fn implicit_diode_network_vjp_jvp_jacobian_parity_and_zero_allocs() {
    let p = [3.3_f64, 100.0, 220.0, 1.0e-9, 0.02585];
    let x_star = solve_diode_network(&p);

    // Compute exact J_x and J_p blocks once via Dual numbers for callback testing.
    let mut jac_x = [0.0_f64; 4];
    let mut jac_p = [0.0_f64; 10];

    for col in 0..2 {
        let mut xd = [Dual::constant(x_star[0]), Dual::constant(x_star[1])];
        xd[col].tangent = 1.0;

        let pd = [
            Dual::constant(p[0]),
            Dual::constant(p[1]),
            Dual::constant(p[2]),
            Dual::constant(p[3]),
            Dual::constant(p[4]),
        ];
        let mut fd = [Dual::constant(0.0); 2];

        diode_network_residual_dual(&xd, &pd, &mut fd);

        jac_x[col] = fd[0].tangent;
        jac_x[2 + col] = fd[1].tangent;
    }

    for col in 0..5 {
        let xd = [Dual::constant(x_star[0]), Dual::constant(x_star[1])];
        let mut pd = [
            Dual::constant(p[0]),
            Dual::constant(p[1]),
            Dual::constant(p[2]),
            Dual::constant(p[3]),
            Dual::constant(p[4]),
        ];
        pd[col].tangent = 1.0;

        let mut fd = [Dual::constant(0.0); 2];
        diode_network_residual_dual(&xd, &pd, &mut fd);

        jac_p[col] = fd[0].tangent;
        jac_p[5 + col] = fd[1].tangent;
    }

    // 1. Full implicit sensitivity matrix via ImplicitWorkspace.
    let mut ws = ImplicitWorkspace::<f64>::new(2, 5, 128);
    let mut sens = [0.0_f64; 10];

    implicit_jacobian_into(&x_star, &p, diode_network_residual_dual, &mut ws, &mut sens).unwrap();

    // Verify every entry of ∂x*/∂p against central finite differences of Newton solve.
    for j in 0..5 {
        let h = 1.0e-6 * p[j].abs();
        let mut p_hi = p;
        let mut p_lo = p;
        p_hi[j] += h;
        p_lo[j] -= h;

        let x_hi = solve_diode_network(&p_hi);
        let x_lo = solve_diode_network(&p_lo);

        for i in 0..2 {
            let fd_ij = (x_hi[i] - x_lo[i]) / (2.0 * h);
            let ad_ij = sens[i * 5 + j];
            let tol = 1.0e-8 * ad_ij.abs().max(1.0);

            assert!(
                (ad_ij - fd_ij).abs() <= tol,
                "diode sens[{i},{j}]: ad={ad_ij:e} fd={fd_ij:e}"
            );
        }
    }

    // 2. Verify zero-alloc scratch DenseLu + implicit_vjp_into, implicit_vjp_tape_into,
    //    implicit_jvp_into, and implicit_jvp_dual_into!
    let mut lu_buf = [0.0_f64; 4];
    let mut piv_buf = [0_usize; 2];
    let mut tmp_buf = [0.0_f64; 2];
    let lu = DenseLu::factorize(&jac_x, &mut lu_buf, &mut piv_buf, 2).unwrap();

    let x_bar = [0.7_f64, -1.3];
    let p_dot = [0.2_f64, -1.5, 2.0, 1.0e-11, 1.0e-4];

    let mut rhs = [0.0_f64; 2];
    let mut lambda = [0.0_f64; 2];
    let mut gp_cb = [0.0_f64; 5];
    let mut gp_tape = [0.0_f64; 5];
    let mut x_dot_cb = [0.0_f64; 2];
    let mut x_dot_dual = [0.0_f64; 2];

    let mut node_scratch = [TapeNode::<f64>::empty(); 128];
    let tape = ReverseTape::from_scratch(&mut node_scratch);
    let mut adj_scratch = [0.0_f64; 128];

    // Warm-up workspace methods.
    let mut gp_ws = [0.0_f64; 5];
    let mut x_dot_ws = [0.0_f64; 2];

    ws.vjp_tape_into(
        &x_star,
        &p,
        &x_bar,
        diode_network_residual_tape,
        |b, out| lu.solve_transpose_into(b, out, &mut tmp_buf),
        &mut gp_ws,
    )
    .unwrap();
    ws.jvp_dual_into(
        &x_star,
        &p,
        &p_dot,
        diode_network_residual_dual,
        |b, out| lu.solve_into(b, out),
        &mut x_dot_ws,
    )
    .unwrap();

    // Measure allocations strictly across warm loops!
    let before = alloc_count();

    for _ in 0..20 {
        implicit_vjp_into(
            &x_bar,
            |b, out| lu.solve_transpose_into(b, out, &mut tmp_buf),
            |lam, out| {
                for j in 0..5 {
                    out[j] = jac_p[j] * lam[0] + jac_p[5 + j] * lam[1];
                }
            },
            &mut rhs,
            &mut lambda,
            &mut gp_cb,
        )
        .unwrap();

        implicit_vjp_tape_into(
            &x_star,
            &p,
            &x_bar,
            &tape,
            diode_network_residual_tape,
            |b, out| lu.solve_transpose_into(b, out, &mut tmp_buf),
            &mut rhs,
            &mut lambda,
            &mut adj_scratch,
            &mut gp_tape,
        )
        .unwrap();

        implicit_jvp_into(
            &p_dot,
            |dp, out| {
                for i in 0..2 {
                    let mut s = 0.0;

                    for j in 0..5 {
                        s += jac_p[i * 5 + j] * dp[j];
                    }

                    out[i] = s;
                }
            },
            |b, out| lu.solve_into(b, out),
            &mut rhs,
            &mut x_dot_cb,
        )
        .unwrap();

        implicit_jvp_dual_into(
            &x_star,
            &p,
            &p_dot,
            diode_network_residual_dual,
            |b, out| lu.solve_into(b, out),
            &mut rhs,
            &mut x_dot_dual,
        )
        .unwrap();

        ws.vjp_tape_into(
            &x_star,
            &p,
            &x_bar,
            diode_network_residual_tape,
            |b, out| lu.solve_transpose_into(b, out, &mut tmp_buf),
            &mut gp_ws,
        )
        .unwrap();

        ws.jvp_dual_into(
            &x_star,
            &p,
            &p_dot,
            diode_network_residual_dual,
            |b, out| lu.solve_into(b, out),
            &mut x_dot_ws,
        )
        .unwrap();

        implicit_jacobian_into(&x_star, &p, diode_network_residual_dual, &mut ws, &mut sens)
            .unwrap();
    }

    assert_eq!(
        alloc_count() - before,
        0,
        "warm implicit VJP/JVP/Jacobian loops must allocate 0 times"
    );

    // Verify exact parity between callbacks, tape, dual, and full Jacobian!
    for j in 0..5 {
        let expected_gp = x_bar[0] * sens[j] + x_bar[1] * sens[5 + j];
        let tol = 1.0e-12 * expected_gp.abs().max(1.0);

        assert!((gp_cb[j] - expected_gp).abs() <= tol);
        assert!((gp_tape[j] - expected_gp).abs() <= tol);
        assert!((gp_ws[j] - expected_gp).abs() <= tol);
    }

    for i in 0..2 {
        let mut expected_xdot = 0.0;

        for j in 0..5 {
            expected_xdot += sens[i * 5 + j] * p_dot[j];
        }

        let tol = 1.0e-12 * expected_xdot.abs().max(1.0);

        assert!((x_dot_cb[i] - expected_xdot).abs() <= tol);
        assert!((x_dot_dual[i] - expected_xdot).abs() <= tol);
        assert!((x_dot_ws[i] - expected_xdot).abs() <= tol);
    }

    // Adjoint dot-product identity: <x_bar, x_dot> == <g_p, p_dot>.
    let lhs: f64 = x_bar.iter().zip(&x_dot_dual).map(|(a, b)| a * b).sum();
    let rhs_dot: f64 = gp_tape.iter().zip(&p_dot).map(|(a, b)| a * b).sum();

    assert!((lhs - rhs_dot).abs() <= 1.0e-13 * lhs.abs().max(1.0));
}

#[test]
fn implicit_coupled3_complex_step_and_pivoted_transpose_parity() {
    let p = [1.2_f64, 0.65, 1.25, 1.35];
    let x_star = solve_coupled3(&p);

    let mut ws = ImplicitWorkspace::<f64>::new(3, 4, 256);
    let mut sens = [0.0_f64; 12];

    implicit_jacobian_into(&x_star, &p, coupled3_residual_dual, &mut ws, &mut sens).unwrap();

    // Verify against complex-step derivatives to < 1e-12!
    #[cfg(feature = "complex")]
    {
        use broomstick_complex::Complex;

        let h = 1.0e-20_f64;

        for j in 0..4 {
            let mut pc = [
                Complex::new(p[0], 0.0),
                Complex::new(p[1], 0.0),
                Complex::new(p[2], 0.0),
                Complex::new(p[3], 0.0),
            ];
            pc[j] = Complex::new(p[j], h);

            let xc = solve_coupled3_complex(&pc);

            for i in 0..3 {
                let cs_deriv = xc[i].im / h;
                let ad_deriv = sens[i * 4 + j];
                let tol = 1.0e-12 * cs_deriv.abs().max(1.0);

                assert!(
                    (ad_deriv - cs_deriv).abs() <= tol,
                    "coupled3 complex-step mismatch at ({i},{j}): ad={ad_deriv:e} cs={cs_deriv:e}"
                );
            }
        }
    }

    // Verify DenseLinearSolver transpose solve matches pivoted J_x^T via VJP tape!
    let mut jac_x = [0.0_f64; 9];

    for col in 0..3 {
        let mut xd = [
            Dual::constant(x_star[0]),
            Dual::constant(x_star[1]),
            Dual::constant(x_star[2]),
        ];
        xd[col].tangent = 1.0;

        let pd = [
            Dual::constant(p[0]),
            Dual::constant(p[1]),
            Dual::constant(p[2]),
            Dual::constant(p[3]),
        ];
        let mut fd = [Dual::constant(0.0); 3];

        coupled3_residual_dual(&xd, &pd, &mut fd);

        for row in 0..3 {
            jac_x[row * 3 + col] = fd[row].tangent;
        }
    }

    let mut solver = DenseLinearSolver::<f64>::new(3);
    solver.factorize(&jac_x, 3).unwrap();

    let x_bar = [1.5_f64, -0.8, 2.25];
    let mut gp = [0.0_f64; 4];

    ws.vjp_tape_into(
        &x_star,
        &p,
        &x_bar,
        coupled3_residual_tape,
        |b, out| solver.solve_transpose_into(b, out),
        &mut gp,
    )
    .unwrap();

    for j in 0..4 {
        let expected = x_bar[0] * sens[j] + x_bar[1] * sens[4 + j] + x_bar[2] * sens[8 + j];
        let tol = 1.0e-12 * expected.abs().max(1.0);

        assert!((gp[j] - expected).abs() <= tol);
    }

    // Verify zero warm allocs on DenseLinearSolver::factorize / solve_into / solve_transpose_into.
    let mut sol_f = [0.0_f64; 3];
    let mut sol_t = [0.0_f64; 3];
    let before = alloc_count();

    for _ in 0..20 {
        solver.factorize(&jac_x, 3).unwrap();
        solver.solve_into(&x_bar, &mut sol_f).unwrap();
        solver.solve_transpose_into(&x_bar, &mut sol_t).unwrap();
    }

    assert_eq!(alloc_count() - before, 0);
}

#[test]
fn implicit_error_conditions_and_edge_cases() {
    // 1. Singular Jacobian rejected.
    let singular = [1.0_f64, 2.0, 2.0, 4.0];
    let mut solver = DenseLinearSolver::<f64>::new(2);

    assert_eq!(
        solver.factorize(&singular, 2),
        Err(ImplicitError::SingularJacobian)
    );

    // 2. Non-finite inputs rejected.
    let mut rhs = [0.0_f64; 2];
    let mut lam = [0.0_f64; 2];
    let mut gp = [0.0_f64; 2];

    assert_eq!(
        implicit_vjp_into(
            &[f64::NAN, 1.0],
            |_, _| Ok(()),
            |_, _| {},
            &mut rhs,
            &mut lam,
            &mut gp
        ),
        Err(ImplicitError::NonFinite)
    );

    // 3. LinearSolveFailed propagated from custom solver callback.
    assert_eq!(
        implicit_vjp_into(
            &[1.0, 2.0],
            |_, _| Err(ImplicitError::LinearSolveFailed),
            |_, _| {},
            &mut rhs,
            &mut lam,
            &mut gp
        ),
        Err(ImplicitError::LinearSolveFailed)
    );

    // 4. Length mismatch rejected.
    let mut short_rhs = [0.0_f64; 1];

    assert_eq!(
        implicit_jvp_into(
            &[1.0, 2.0],
            |_, _| {},
            |_, _| Ok(()),
            &mut short_rhs,
            &mut gp
        ),
        Err(ImplicitError::LengthMismatch {
            expected: 2,
            actual: 1
        })
    );

    // 5. f32 precision smoke test.
    let a = [3.0_f32, 1.0, 2.0, 4.0];
    let mut lu_buf = [0.0_f32; 4];
    let mut piv = [0_usize; 2];
    let mut tmp = [0.0_f32; 2];
    let lu = DenseLu::factorize(&a, &mut lu_buf, &mut piv, 2).unwrap();
    let mut x = [0.0_f32; 2];

    lu.solve_transpose_into(&[5.0, 5.0], &mut x, &mut tmp)
        .unwrap();

    // A^T = [[3, 2], [1, 4]], A^T * [1, 1] = [5, 5].
    assert!((x[0] - 1.0).abs() < 1.0e-6);
    assert!((x[1] - 1.0).abs() < 1.0e-6);
}

#[test]
fn compiled_tape_all_ops_parity_with_reverse_dual_dual_batch_and_simd() {
    let gb = GraphBuilder::<f64>::new();
    let x = gb.input();
    let y = gb.input();
    let z = gb.input();

    // Build a rich multi-output expression exercising EVERY OpCode!
    let c1 = gb.constant(0.35);
    let sum_diff = (x + y) - (z * 0.5) + (2.0 - x) / (y + 3.0);
    let neg_fma = (-x).mul_add(y, c1);
    let elem1 = (x * x + 1.0).sqrt() + (y + 2.0).recip() + x.exp() - z.exp_m1();
    let elem2 = (y + 2.5).ln() + (x * 0.25).ln_1p() + x.sin() * y.cos() + (z * 0.3).tan();
    let hyp = (x * 0.5).sinh() + (y * 0.4).cosh() + z.tanh();
    let inv_trig = (x * 0.2).asin() + (y * 0.2).acos() + z.atan();
    let powers = x.powi(3) + (y + 1.5).powi(-2) + z.powi(2) + x.powi(0) + y.powi(1) + z.powi(-1);
    let nonsmooth = x.abs() + x.min(y) + y.max(z) + (x - y).select_gt_zero(x * z, y + z);
    let smooth_ops = (x * 5.0).limexp(2.0) + (y * 3.0).softplus() + (z * 2.0).sigmoid();

    let out0 = sum_diff + neg_fma + elem1 + elem2;
    let out1 = hyp + inv_trig + powers + nonsmooth + smooth_ops;

    let tape = gb.compile(&[out0, out1]).unwrap();

    // Reference evaluator using generic Dual<f64> / DualBatch<f64, W> / scalar f64!
    let eval_dual = |xv: Dual<f64>, yv: Dual<f64>, zv: Dual<f64>| -> [Dual<f64>; 2] {
        let sum_diff = (xv + yv) - (zv * 0.5) + (2.0 - xv) / (yv + 3.0);
        let neg_fma = (-xv).mul_add(yv, Dual::constant(0.35));
        let elem1 = (xv * xv + 1.0).sqrt() + (yv + 2.0).recip() + xv.exp() - zv.exp_m1();
        let elem2 = (yv + 2.5).ln() + (xv * 0.25).ln_1p() + xv.sin() * yv.cos() + (zv * 0.3).tan();
        let hyp = (xv * 0.5).sinh() + (yv * 0.4).cosh() + zv.tanh();
        let inv_trig = (xv * 0.2).asin() + (yv * 0.2).acos() + zv.atan();
        let powers =
            xv.powi(3) + (yv + 1.5).powi(-2) + zv.powi(2) + xv.powi(0) + yv.powi(1) + zv.powi(-1);
        let abs_x = if xv.value > 0.0 { xv } else { -xv };
        let min_xy = if xv.value <= yv.value { xv } else { yv };
        let max_yz = if yv.value >= zv.value { yv } else { zv };
        let sel = if (xv.value - yv.value) > 0.0 {
            xv * zv
        } else {
            yv + zv
        };
        let nonsmooth = abs_x + min_xy + max_yz + sel;
        let lim = smooth_exp_lim(xv * 5.0, 2.0);
        let sp = if (yv * 3.0).value >= 0.0 {
            yv * 3.0 + (-(yv * 3.0)).exp().ln_1p()
        } else {
            (yv * 3.0).exp().ln_1p()
        };
        let sig = 1.0 / (1.0 + (-(zv * 2.0)).exp());
        let smooth_ops = lim + sp + sig;

        [
            sum_diff + neg_fma + elem1 + elem2,
            hyp + inv_trig + powers + nonsmooth + smooth_ops,
        ]
    };

    // Test BOTH branches of SelectGtZero, Min, Max, Abs, LimExp (x*5 > 2 and x*5 < 2)!
    let test_points: [[f64; 3]; 4] = [
        [0.85, 0.40, 0.65],   // x > y (sel pos), x*5 = 4.25 > 2 (limexp tail)
        [-0.35, 0.60, -0.50], // x < y (sel neg), x < 0 (abs neg), x*5 < 2 (limexp exp)
        [0.25, -0.45, 0.90],  // x > y, x*5 = 1.25 < 2, y*3 < 0 (softplus neg branch)
        [-0.90, -0.20, 0.30], // x < 0, y < 0, z > 0
    ];
    let weights = [1.35_f64, -0.75];

    let mut ws = CompiledWorkspace::<f64>::for_tape(&tape);
    let mut outputs_fwd = [0.0_f64; 2];
    let mut outputs_grad = [0.0_f64; 2];
    let mut grad = [0.0_f64; 3];

    for pt in &test_points {
        tape.eval_into(pt, &mut outputs_fwd, &mut ws).unwrap();
        tape.eval_and_grad_into(pt, &weights, &mut outputs_grad, &mut grad, &mut ws)
            .unwrap();

        // Compute exact primal + weighted gradient via Dual.
        let mut expected_out = [0.0_f64; 2];
        let mut expected_grad = [0.0_f64; 3];

        for dim in 0..3 {
            let mut seeds = [
                Dual::constant(pt[0]),
                Dual::constant(pt[1]),
                Dual::constant(pt[2]),
            ];
            seeds[dim].tangent = 1.0;

            let res = eval_dual(seeds[0], seeds[1], seeds[2]);

            if dim == 0 {
                expected_out = [res[0].value, res[1].value];
            }

            expected_grad[dim] = weights[0] * res[0].tangent + weights[1] * res[1].tangent;
        }

        for r in 0..2 {
            let tol = 1.0e-13 * expected_out[r].abs().max(1.0);

            assert!((outputs_fwd[r] - expected_out[r]).abs() <= tol);
            assert!((outputs_grad[r] - expected_out[r]).abs() <= tol);
        }

        for d in 0..3 {
            let tol = 1.0e-13 * expected_grad[d].abs().max(1.0);

            assert!(
                (grad[d] - expected_grad[d]).abs() <= tol,
                "grad[{d}] mismatch at {pt:?}: got={} expected={}",
                grad[d],
                expected_grad[d]
            );
        }
    }

    // Verify eval_dual_batch_into<4> against scalar Dual!
    let pt = test_points[0];
    let mut db_ws = CompiledDualBatchWorkspace::<f64, 4>::for_tape(&tape);
    let db_in = [
        DualBatch::<f64, 4>::new(pt[0], [1.0, 0.0, 0.0, 0.5]),
        DualBatch::<f64, 4>::new(pt[1], [0.0, 1.0, 0.0, -0.25]),
        DualBatch::<f64, 4>::new(pt[2], [0.0, 0.0, 1.0, 0.75]),
    ];
    let mut db_out = [DualBatch::<f64, 4>::constant(0.0); 2];

    tape.eval_dual_batch_into(&db_in, &mut db_out, &mut db_ws)
        .unwrap();

    for lane in 0..4 {
        let res = eval_dual(
            Dual::new(db_in[0].value, db_in[0].tangents[lane]),
            Dual::new(db_in[1].value, db_in[1].tangents[lane]),
            Dual::new(db_in[2].value, db_in[2].tangents[lane]),
        );

        for r in 0..2 {
            assert!(
                (db_out[r].value - res[r].value).abs() <= 1.0e-13 * res[r].value.abs().max(1.0)
            );
            assert!(
                (db_out[r].tangents[lane] - res[r].tangent).abs()
                    <= 1.0e-13 * res[r].tangent.abs().max(1.0)
            );
        }
    }

    // Verify eval_batch_simd_into<4> evaluates all 4 points (spanning different branches!) identically!
    let mut simd_ws = CompiledBatchWorkspace::<f64, 4>::for_tape(&tape);
    let simd_in: [[f64; 4]; 3] = [
        [
            test_points[0][0],
            test_points[1][0],
            test_points[2][0],
            test_points[3][0],
        ],
        [
            test_points[0][1],
            test_points[1][1],
            test_points[2][1],
            test_points[3][1],
        ],
        [
            test_points[0][2],
            test_points[1][2],
            test_points[2][2],
            test_points[3][2],
        ],
    ];
    let mut simd_out = [[0.0_f64; 4]; 2];

    tape.eval_batch_simd_into(&simd_in, &mut simd_out, &mut simd_ws)
        .unwrap();

    for (lane, pt) in test_points.iter().enumerate() {
        let mut scalar_out = [0.0_f64; 2];
        tape.eval_into(pt, &mut scalar_out, &mut ws).unwrap();

        for r in 0..2 {
            assert!(
                (simd_out[r][lane] - scalar_out[r]).abs() <= 1.0e-14 * scalar_out[r].abs().max(1.0)
            );
        }
    }

    // Strictly verify ZERO heap allocations across all 4 warm replay modes!
    let before = alloc_count();

    for _ in 0..50 {
        tape.eval_into(&test_points[0], &mut outputs_fwd, &mut ws)
            .unwrap();
        tape.eval_and_grad_into(
            &test_points[0],
            &weights,
            &mut outputs_grad,
            &mut grad,
            &mut ws,
        )
        .unwrap();
        tape.eval_dual_batch_into(&db_in, &mut db_out, &mut db_ws)
            .unwrap();
        tape.eval_batch_simd_into(&simd_in, &mut simd_out, &mut simd_ws)
            .unwrap();
    }

    assert_eq!(
        alloc_count() - before,
        0,
        "warm CompiledTape replay must allocate 0 times across all 4 modes"
    );
}

#[test]
fn compiled_tape_matches_reverse_tape_and_no_std_ref_validation() {
    // Compare CompiledTape eval_and_grad_into directly against ReverseTape on a 6-input graph.
    let gb = GraphBuilder::<f64>::new();
    let xs = gb.inputs(6);
    let mut acc = gb.constant(0.0);

    for i in 0..5 {
        let d = xs[i + 1] - xs[i] * xs[i];
        let o = 1.0 - xs[i];
        acc += d * d * 100.0 + o * o + (xs[i] * xs[i + 1]).sin();
    }

    let compiled = gb.compile(&[acc]).unwrap();

    let x_vals = [0.3_f64, -0.5, 0.7, -0.2, 0.9, 0.4];
    let mut ws = CompiledWorkspace::<f64>::for_tape(&compiled);
    let mut out_c = [0.0_f64; 1];
    let mut grad_c = [0.0_f64; 6];

    compiled
        .eval_and_grad_into(&x_vals, &[1.0], &mut out_c, &mut grad_c, &mut ws)
        .unwrap();

    let r_tape = ReverseTape::<f64>::with_capacity(256);
    let r_vars: Vec<_> = x_vals.iter().copied().map(|v| r_tape.var(v)).collect();
    let mut r_acc = r_tape.constant(0.0);

    for i in 0..5 {
        let d = r_vars[i + 1] - r_vars[i] * r_vars[i];
        let o = 1.0 - r_vars[i];
        r_acc += d * d * 100.0 + o * o + (r_vars[i] * r_vars[i + 1]).sin();
    }

    let mut r_adj = Vec::new();
    let mut grad_r = [0.0_f64; 6];
    r_tape
        .gradient_into(&r_vars, r_acc, &mut r_adj, &mut grad_r)
        .unwrap();

    assert!((out_c[0] - r_acc.value()).abs() <= 1.0e-13 * r_acc.value().abs().max(1.0));

    for i in 0..6 {
        assert!((grad_c[i] - grad_r[i]).abs() <= 1.0e-13 * grad_r[i].abs().max(1.0));
    }

    // Pure #![no_std] CompiledTapeRef constructed from static instructions + stack scratch!
    let insts: [Instruction; 4] = [
        Instruction::new(OpCode::Input, 0, 0, 0),
        Instruction::new(OpCode::Const, 0, 0, 0),
        Instruction::new(OpCode::Mul, 0, 0, 0),
        Instruction::new(OpCode::Add, 2, 1, 0),
    ];
    let consts: [f32; 1] = [5.0];
    let outs: [u32; 1] = [3];

    let tref = CompiledTapeRef::new(1, &insts, &consts, &outs).unwrap();
    let mut vals = [0.0_f32; 4];
    let mut adjs = [0.0_f32; 4];
    let mut out = [0.0_f32; 1];
    let mut g = [0.0_f32; 1];

    let before = alloc_count();
    tref.eval_and_grad_with_scratch(
        &[3.0_f32],
        &[1.0_f32],
        &mut out,
        &mut g,
        &mut vals,
        &mut adjs,
    )
    .unwrap();
    assert_eq!(alloc_count() - before, 0);

    assert!((out[0] - 14.0).abs() < 1.0e-6);
    assert!((g[0] - 6.0).abs() < 1.0e-6);

    // Invalid DAG topological reference rejected.
    let bad_insts: [Instruction; 2] = [
        Instruction::new(OpCode::Input, 0, 0, 0),
        Instruction::new(OpCode::Add, 0, 1, 0), // self-reference violates DAG!
    ];
    assert_eq!(
        CompiledTapeRef::new(1, &bad_insts, &consts, &[1]),
        Err(CompiledError::InvalidGraph {
            node: 1,
            index: 1,
            limit: 1
        })
    );
}

#[test]
fn implicit_workspace_large_dim_o_n_memory_and_zero_allocs() {
    // 1. ImplicitWorkspace::new(10_000, 100, 0) must allocate ONLY O(n + m) (< 2 MiB, NOT 1.6 GiB!).
    let n_large = 10_000_usize;
    let m_large = 100_usize;

    let bytes_before = alloc_bytes();
    let mut ws = ImplicitWorkspace::<f64>::new(n_large, m_large, 0);
    let allocated = alloc_bytes() - bytes_before;

    assert!(
        allocated < 2 * 1024 * 1024,
        "ImplicitWorkspace::new(10_000, 100, 0) allocated {allocated} bytes (must be < 2 MiB)"
    );

    // Diagonal system F_i(x, p) = d_i * x_i - p_{i % m} = 0  =>  dx*_i / dp_j = (1 / d_i) if i % m == j.
    let diag: Vec<f64> = (0..n_large).map(|i| 2.0 + 0.001 * (i as f64)).collect();
    let x_bar: Vec<f64> = (0..n_large).map(|i| ((i as f64) * 0.17).sin()).collect();
    let p_dot: Vec<f64> = (0..m_large).map(|j| ((j as f64) * 0.31).cos()).collect();
    let mut out_gp = vec![0.0_f64; m_large];
    let mut out_xdot = vec![0.0_f64; n_large];

    let before_ops = alloc_count();

    for _ in 0..5 {
        ws.vjp_into(
            &x_bar,
            |rhs, lam| {
                for i in 0..n_large {
                    lam[i] = rhs[i] / diag[i];
                }
                Ok(())
            },
            |lam, gp| {
                for i in 0..n_large {
                    gp[i % m_large] -= lam[i];
                }
            },
            &mut out_gp,
        )
        .unwrap();

        ws.jvp_into(
            &p_dot,
            |dp, out| {
                for i in 0..n_large {
                    out[i] = -dp[i % m_large];
                }
            },
            |rhs, xdot| {
                for i in 0..n_large {
                    xdot[i] = rhs[i] / diag[i];
                }
                Ok(())
            },
            &mut out_xdot,
        )
        .unwrap();
    }

    assert_eq!(
        alloc_count() - before_ops,
        0,
        "vjp_into and jvp_into at n=10_000, m=100 must allocate 0 times"
    );

    // Verify adjoint identity <x_bar, x_dot> == <g_p, p_dot>.
    let lhs: f64 = x_bar.iter().zip(&out_xdot).map(|(a, b)| a * b).sum();
    let rhs: f64 = out_gp.iter().zip(&p_dot).map(|(a, b)| a * b).sum();
    assert!((lhs - rhs).abs() <= 1e-12 * lhs.abs().max(1.0));

    // 2. Large-dim vjp_tape_into & jvp_dual_into past stack tier (n = 2_000 > 1024) must allocate 0 times!
    let n_tape = 2_000_usize;
    let m_tape = 64_usize;

    let bytes_tape_before = alloc_bytes();
    let mut ws_tape = ImplicitWorkspace::<f64>::new(n_tape, m_tape, n_tape * 8);
    let tape_ws_bytes = alloc_bytes() - bytes_tape_before;

    assert!(
        tape_ws_bytes < 2 * 1024 * 1024,
        "ImplicitWorkspace::new(2_000, 64, 16_000) allocated {tape_ws_bytes} bytes (must be < 2 MiB)"
    );

    let x_star: Vec<f64> = (0..n_tape).map(|i| 0.5 + 1e-4 * (i as f64)).collect();
    let p_vec: Vec<f64> = (0..m_tape).map(|j| 1.0 + 0.02 * (j as f64)).collect();
    let x_bar2: Vec<f64> = (0..n_tape).map(|i| ((i as f64) * 0.23).cos()).collect();
    let p_dot2: Vec<f64> = (0..m_tape).map(|j| ((j as f64) * 0.41).sin()).collect();
    let mut gp2 = vec![0.0_f64; m_tape];
    let mut xdot2 = vec![0.0_f64; n_tape];

    let before_large_ad = alloc_count();

    for _ in 0..4 {
        ws_tape
            .vjp_tape_into(
                &x_star,
                &p_vec,
                &x_bar2,
                |_tape, x, p, out| {
                    for i in 0..n_tape {
                        let pj = p[i % m_tape];
                        out[i] = x[i] * 3.0 - pj * pj;
                    }
                },
                |rhs, lam| {
                    for i in 0..n_tape {
                        lam[i] = rhs[i] / 3.0;
                    }
                    Ok(())
                },
                &mut gp2,
            )
            .unwrap();

        ws_tape
            .jvp_dual_into(
                &x_star,
                &p_vec,
                &p_dot2,
                |x, p, out| {
                    for i in 0..n_tape {
                        let pj = p[i % m_tape];
                        out[i] = x[i] * 3.0 - pj * pj;
                    }
                },
                |rhs, xdot| {
                    for i in 0..n_tape {
                        xdot[i] = rhs[i] / 3.0;
                    }
                    Ok(())
                },
                &mut xdot2,
            )
            .unwrap();
    }

    assert_eq!(
        alloc_count() - before_large_ad,
        0,
        "vjp_tape_into and jvp_dual_into at n=2_000 (> 1024) must allocate 0 times"
    );

    let lhs2: f64 = x_bar2.iter().zip(&xdot2).map(|(a, b)| a * b).sum();
    let rhs2: f64 = gp2.iter().zip(&p_dot2).map(|(a, b)| a * b).sum();
    assert!((lhs2 - rhs2).abs() <= 1e-11 * lhs2.abs().max(1.0));

    // 3. ImplicitWorkspace::with_dense_solver executes implicit_jacobian_into with 0 allocs on the FIRST call!
    let p_diode = [3.3_f64, 100.0, 220.0, 1.0e-9, 0.02585];
    let x_diode = solve_diode_network(&p_diode);
    let mut dense_ws = ImplicitWorkspace::<f64>::with_dense_solver(2, 5, 128);
    let mut sens = [0.0_f64; 10];

    let before_dense = alloc_count();
    implicit_jacobian_into(
        &x_diode,
        &p_diode,
        diode_network_residual_dual,
        &mut dense_ws,
        &mut sens,
    )
    .unwrap();
    assert_eq!(
        alloc_count() - before_dense,
        0,
        "with_dense_solver must allow 0-alloc first call to implicit_jacobian_into"
    );
}

#[test]
fn compiled_tape_extended_spice_ops_symbolic_select_and_serde() {
    let gb = GraphBuilder::<f64>::new();
    let x = gb.input();
    let y = gb.input();
    let z = gb.input();

    let c_lo = gb.constant(-0.2);
    let c_hi = gb.constant(0.6);

    // Exercise every new SPICE/Verilog-A opcode and symbolic selection helper!
    let pow_h = (x + 2.0).powf(y * 0.5 + 1.5) + x.hypot(y) + y.atan2(x + 2.0);
    let inv_hyp = x.asinh() + (y.abs() + 1.5).acosh() + (z * 0.5).atanh() + (x + 2.5).log10();
    let discrete = (x * 3.1).floor()
        + (y * 2.7).ceil()
        + (z * 4.2).trunc()
        + (x * 2.3).round()
        + (y + 0.1).signum();
    let clamped = x.clamp(c_lo, c_hi);
    let sel_ge = x.select_ge(y, x * 2.0 + z, y * 3.0 - z);
    let sel_lt = z.select_lt(y, z + 1.0, y - 1.0);
    let sel_le = x.select_le(z, x * z, x + z);
    let sel_gt = y.select_gt(z, y * 0.5, z * 0.5);
    let smooth_all = x.smooth_abs(0.05)
        + x.smooth_max(y, 0.08)
        + y.smooth_min(z, 0.08)
        + x.smooth_clamp(c_lo, c_hi, 0.04)
        + z.smooth_clamp_const(-0.3, 0.5, 0.06);

    let out0 = pow_h + inv_hyp + clamped + smooth_all;
    let out1 = discrete + sel_ge + sel_lt + sel_le + sel_gt;

    let tape = gb.compile(&[out0, out1]).unwrap();

    let eval_dual = |xv: Dual<f64>, yv: Dual<f64>, zv: Dual<f64>| -> [Dual<f64>; 2] {
        let lo = Dual::constant(-0.2);
        let hi = Dual::constant(0.6);

        let pow_h = (xv + 2.0).powf(yv * 0.5 + 1.5) + xv.hypot(yv) + yv.atan2(xv + 2.0);
        let abs_y = if yv.value > 0.0 { yv } else { -yv };
        let inv_hyp = xv.asinh() + (abs_y + 1.5).acosh() + (zv * 0.5).atanh() + (xv + 2.5).log10();
        let discrete = Dual::<f64>::constant(
            (xv.value * 3.1).floor()
                + (yv.value * 2.7).ceil()
                + (zv.value * 4.2).trunc()
                + (xv.value * 2.3).round()
                + (yv.value + 0.1).signum(),
        );
        let clamped = if xv.value < lo.value {
            lo
        } else if xv.value > hi.value {
            hi
        } else {
            xv
        };
        let sel_ge = if xv.value >= yv.value {
            xv * 2.0 + zv
        } else {
            yv * 3.0 - zv
        };
        let sel_lt = if zv.value < yv.value {
            zv + 1.0
        } else {
            yv - 1.0
        };
        let sel_le = if xv.value <= zv.value {
            xv * zv
        } else {
            xv + zv
        };
        let sel_gt = if yv.value > zv.value {
            yv * 0.5
        } else {
            zv * 0.5
        };
        let smooth_all = smooth_abs(xv, 0.05)
            + smooth_max(xv, yv, 0.08)
            + smooth_min(yv, zv, 0.08)
            + smooth_clamp(xv, lo, hi, 0.04)
            + smooth_clamp(zv, Dual::constant(-0.3), Dual::constant(0.5), 0.06);

        [
            pow_h + inv_hyp + clamped + smooth_all,
            discrete + sel_ge + sel_lt + sel_le + sel_gt,
        ]
    };

    // Cover clamp below/inside/above, tie boundary x == y for select_ge, and signed inputs!
    let test_points: [[f64; 3]; 4] = [
        [0.35, 0.35, -0.45], // x == y boundary (select_ge takes true branch!), clamp inside
        [-0.75, 0.42, 0.65], // clamp below lo, x < y
        [0.95, -0.55, 0.95], // clamp above hi, x == z boundary (select_le takes true branch!)
        [-0.10, -0.30, 0.25], // all mixed signs
    ];
    let weights = [1.15_f64, -0.85];

    let mut ws = CompiledWorkspace::<f64>::for_tape(&tape);
    let mut out_fwd = [0.0_f64; 2];
    let mut out_grad = [0.0_f64; 2];
    let mut grad = [0.0_f64; 3];

    for pt in &test_points {
        tape.eval_into(pt, &mut out_fwd, &mut ws).unwrap();
        tape.eval_and_grad_into(pt, &weights, &mut out_grad, &mut grad, &mut ws)
            .unwrap();

        let mut exp_out = [0.0_f64; 2];
        let mut exp_grad = [0.0_f64; 3];

        for dim in 0..3 {
            let mut seeds = [
                Dual::constant(pt[0]),
                Dual::constant(pt[1]),
                Dual::constant(pt[2]),
            ];
            seeds[dim].tangent = 1.0;

            let res = eval_dual(seeds[0], seeds[1], seeds[2]);

            if dim == 0 {
                exp_out = [res[0].value, res[1].value];
            }

            exp_grad[dim] = weights[0] * res[0].tangent + weights[1] * res[1].tangent;
        }

        for r in 0..2 {
            let tol = 1e-12 * exp_out[r].abs().max(1.0);
            assert!((out_fwd[r] - exp_out[r]).abs() <= tol);
            assert!((out_grad[r] - exp_out[r]).abs() <= tol);
        }

        for d in 0..3 {
            let tol = 1e-12 * exp_grad[d].abs().max(1.0);
            assert!(
                (grad[d] - exp_grad[d]).abs() <= tol,
                "extended op grad[{d}] mismatch at {pt:?}: got={} expected={}",
                grad[d],
                exp_grad[d]
            );
        }
    }

    // Verify DualBatch<f64, 4> and SIMD [f64; 4] parity + zero warm allocations!
    let mut db_ws = CompiledDualBatchWorkspace::<f64, 4>::for_tape(&tape);
    let pt = test_points[0];
    let db_in = [
        DualBatch::<f64, 4>::new(pt[0], [1.0, 0.0, 0.0, -0.4]),
        DualBatch::<f64, 4>::new(pt[1], [0.0, 1.0, 0.0, 0.6]),
        DualBatch::<f64, 4>::new(pt[2], [0.0, 0.0, 1.0, 0.2]),
    ];
    let mut db_out = [DualBatch::<f64, 4>::constant(0.0); 2];
    tape.eval_dual_batch_into(&db_in, &mut db_out, &mut db_ws)
        .unwrap();

    for lane in 0..4 {
        let res = eval_dual(
            Dual::new(db_in[0].value, db_in[0].tangents[lane]),
            Dual::new(db_in[1].value, db_in[1].tangents[lane]),
            Dual::new(db_in[2].value, db_in[2].tangents[lane]),
        );

        for r in 0..2 {
            assert!((db_out[r].value - res[r].value).abs() <= 1e-12 * res[r].value.abs().max(1.0));
            assert!(
                (db_out[r].tangents[lane] - res[r].tangent).abs()
                    <= 1e-12 * res[r].tangent.abs().max(1.0)
            );
        }
    }

    let mut simd_ws = CompiledBatchWorkspace::<f64, 4>::for_tape(&tape);
    let simd_in: [[f64; 4]; 3] = [
        [
            test_points[0][0],
            test_points[1][0],
            test_points[2][0],
            test_points[3][0],
        ],
        [
            test_points[0][1],
            test_points[1][1],
            test_points[2][1],
            test_points[3][1],
        ],
        [
            test_points[0][2],
            test_points[1][2],
            test_points[2][2],
            test_points[3][2],
        ],
    ];
    let mut simd_out = [[0.0_f64; 4]; 2];
    tape.eval_batch_simd_into(&simd_in, &mut simd_out, &mut simd_ws)
        .unwrap();

    for (lane, pt) in test_points.iter().enumerate() {
        let mut s_out = [0.0_f64; 2];
        tape.eval_into(pt, &mut s_out, &mut ws).unwrap();

        for r in 0..2 {
            assert!((simd_out[r][lane] - s_out[r]).abs() <= 1e-13 * s_out[r].abs().max(1.0));
        }
    }

    let before_warm = alloc_count();

    for _ in 0..20 {
        tape.eval_into(&pt, &mut out_fwd, &mut ws).unwrap();
        tape.eval_and_grad_into(&pt, &weights, &mut out_grad, &mut grad, &mut ws)
            .unwrap();
        tape.eval_dual_batch_into(&db_in, &mut db_out, &mut db_ws)
            .unwrap();
        tape.eval_batch_simd_into(&simd_in, &mut simd_out, &mut simd_ws)
            .unwrap();
    }

    assert_eq!(alloc_count() - before_warm, 0);

    // Verify serde round-trip + invalid-graph rejection on deserialization!
    #[cfg(feature = "serde")]
    {
        let json = serde_json::to_string(&tape).unwrap();
        let restored: CompiledTape<f64> = serde_json::from_str(&json).unwrap();
        assert_eq!(tape, restored);

        let mut out_rt = [0.0_f64; 2];
        let mut grad_rt = [0.0_f64; 3];
        restored
            .eval_and_grad_into(&pt, &weights, &mut out_rt, &mut grad_rt, &mut ws)
            .unwrap();

        assert_eq!(out_rt, out_grad);
        assert_eq!(grad_rt, grad);

        // Direct OpCode and Instruction round-trip.
        let inst = Instruction::new(OpCode::SmoothClamp, 0, 1, 0);
        let inst_json = serde_json::to_string(&inst).unwrap();
        let inst_rt: Instruction = serde_json::from_str(&inst_json).unwrap();
        assert_eq!(inst, inst_rt);

        // Corrupted DAG (self-reference) must fail deserialization validation instead of panicking!
        let bad_cycle = r#"{"num_inputs":1,"instructions":[{"op":"Input","a":0,"b":0,"c":0},{"op":"Add","a":0,"b":1,"c":0}],"constants":[],"outputs":[1]}"#;
        assert!(serde_json::from_str::<CompiledTape<f64>>(bad_cycle).is_err());

        // Corrupted SmoothClamp (fewer than 3 constants at offset b) must fail validation!
        let bad_smooth_clamp = r#"{"num_inputs":1,"instructions":[{"op":"Input","a":0,"b":0,"c":0},{"op":"SmoothClamp","a":0,"b":0,"c":0}],"constants":[0.0,1.0],"outputs":[1]}"#;
        assert!(serde_json::from_str::<CompiledTape<f64>>(bad_smooth_clamp).is_err());

        // Out-of-bounds output index must fail validation!
        let bad_out = r#"{"num_inputs":1,"instructions":[{"op":"Input","a":0,"b":0,"c":0}],"constants":[],"outputs":[5]}"#;
        assert!(serde_json::from_str::<CompiledTape<f64>>(bad_out).is_err());
    }
}
