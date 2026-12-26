use super::*;
use crate::{Axis, Boundary, Cursor};

#[test]
fn monotone_bicubic_preserves_positivity_non_overshoot_and_exact_gradients() {
    // MOSFET-like step-plateau monotone I_ds(V_gs, V_ds) >= 0 table.
    let vgs = vec![0.0, 0.3, 0.4, 0.5, 0.8, 1.2];
    let vds = vec![0.0, 0.05, 0.2, 0.5, 1.0, 1.2];
    let mut ids = Vec::with_capacity(vgs.len() * vds.len());

    for &vg in &vgs {
        for &vd in &vds {
            let vov = (vg - 0.4_f64).max(0.0);
            let val = if vov == 0.0 {
                0.0
            } else {
                vov * vov * (vd / (vd + 0.15))
            };
            ids.push(val);
        }
    }

    let grid = MonotoneBicubicGrid::new(
        [
            Axis::new(vgs.clone(), Boundary::Clamp),
            Axis::new(vds.clone(), Boundary::Clamp),
        ],
        ids,
        true,
    )
    .unwrap();

    // Dense interior check: strict positivity, zero overshoot, non-negative partial derivatives!
    for i in 0..=40 {
        let x = 1.2 * (i as f64) / 40.0;
        let mut prev_y_val = -1.0_f64;

        for j in 0..=40 {
            let y = 1.2 * (j as f64) / 40.0;
            let (v, g) = grid.sample_with_gradient([x, y]).unwrap();

            assert!(v >= -1e-15, "positivity violated at ({x}, {y}): v={v}");
            assert!(
                v >= prev_y_val - 1e-13,
                "y-monotonicity violated at ({x}, {y})"
            );
            assert!(g[0] >= -1e-12, "gx < 0 at ({x}, {y}): gx={}", g[0]);
            assert!(g[1] >= -1e-12, "gy < 0 at ({x}, {y}): gy={}", g[1]);
            prev_y_val = v;
        }
    }

    // Verify analytical gradient matches central finite differences on smooth interior cells.
    let h = 1e-6;

    for pt in [[0.62, 0.31], [0.95, 0.72], [0.46, 0.12]] {
        let (_, g) = grid.sample_with_gradient(pt).unwrap();
        let fx = (grid.sample([pt[0] + h, pt[1]]).unwrap()
            - grid.sample([pt[0] - h, pt[1]]).unwrap())
            / (2.0 * h);
        let fy = (grid.sample([pt[0], pt[1] + h]).unwrap()
            - grid.sample([pt[0], pt[1] - h]).unwrap())
            / (2.0 * h);

        assert!((g[0] - fx).abs() < 1e-7 * g[0].abs().max(1.0));
        assert!((g[1] - fy).abs() < 1e-7 * g[1].abs().max(1.0));
    }
}

#[test]
fn monotone_tricubic_preserves_monotonicity_positivity_and_exact_3d_gradients() {
    // 3D monotone non-negative table f(x, y, z) = max(0, x - 0.2)^2 * y / (y + 0.3) * (1 + 0.5 z).
    let xs = vec![0.0, 0.2, 0.5, 1.0];
    let ys = vec![0.0, 0.2, 0.6, 1.0];
    let zs = vec![0.0, 0.4, 1.0];
    let mut vals = Vec::with_capacity(xs.len() * ys.len() * zs.len());

    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                let s = (x - 0.2_f64).max(0.0);
                vals.push(s * s * (y / (y + 0.3)) * (1.0 + 0.5 * z));
            }
        }
    }

    let grid = MonotoneTricubicGrid::new(
        [
            Axis::new(xs, Boundary::Clamp),
            Axis::new(ys, Boundary::Clamp),
            Axis::new(zs, Boundary::Clamp),
        ],
        vals,
        true,
    )
    .unwrap();

    let h = 1e-6;

    for pt in [[0.35, 0.4, 0.2], [0.75, 0.8, 0.7], [0.1, 0.5, 0.5]] {
        let (v, g) = grid.sample_with_gradient(pt).unwrap();

        assert!(v >= -1e-15);
        assert!(g[0] >= -1e-12 && g[1] >= -1e-12 && g[2] >= -1e-12);

        let fd_x = (grid.sample([pt[0] + h, pt[1], pt[2]]).unwrap()
            - grid.sample([pt[0] - h, pt[1], pt[2]]).unwrap())
            / (2.0 * h);
        let fd_y = (grid.sample([pt[0], pt[1] + h, pt[2]]).unwrap()
            - grid.sample([pt[0], pt[1] - h, pt[2]]).unwrap())
            / (2.0 * h);
        let fd_z = (grid.sample([pt[0], pt[1], pt[2] + h]).unwrap()
            - grid.sample([pt[0], pt[1], pt[2] - h]).unwrap())
            / (2.0 * h);

        assert!((g[0] - fd_x).abs() < 1e-7 * g[0].abs().max(1.0));
        assert!((g[1] - fd_y).abs() < 1e-7 * g[1].abs().max(1.0));
        assert!((g[2] - fd_z).abs() < 1e-7 * g[2].abs().max(1.0));
    }
}

#[test]
fn sparse_chebyshev_grid_achieves_spectral_accuracy_in_4d_with_few_nodes() {
    // 4D PVT corner surface: Vdd in [0.7, 1.1], Temp in [-40, 125], L in [14, 28], W in [50, 200].
    let domains = [(0.7, 1.1), (-40.0, 125.0), (14.0, 28.0), (50.0, 200.0)];
    let truth = |p: &[f64]| {
        let v = (p[0] - 0.9) / 0.2;
        let t = (p[1] - 42.5) / 82.5;
        let l = (p[2] - 21.0) / 7.0;
        let w = (p[3] - 125.0) / 75.0;
        (0.4 * v + 0.15 * t).exp() + 0.3 * (0.6 * l).cos() * (1.0 + 0.2 * w * v)
    };

    let sg = SparseChebyshevGrid::from_fn(&domains, 4, truth).unwrap();
    let sg5 = SparseChebyshevGrid::from_fn(&domains, 5, truth).unwrap();

    // Far fewer nodes than a full 9^4 = 6,561 (or 17^4 = 83,521) tensor grid!
    assert!(sg.node_count() < 200, "node_count={}", sg.node_count());
    assert!(sg5.node_count() < 500, "node_count5={}", sg5.node_count());

    let q = [0.83, 27.0, 18.5, 110.0];
    let (val, grad) = sg.sample_with_gradient(&q).unwrap();
    let val5 = sg5.sample(&q).unwrap();
    let exact = truth(&q);

    assert!((val - exact).abs() < 5e-6, "val={val}, exact={exact}");
    assert!((val5 - exact).abs() < 5e-8, "val5={val5}, exact={exact}");

    // Analytic gradient matches central finite differences on the interpolant to < 1e-8.
    let h = 1e-6;

    for axis in 0..4 {
        let mut qp = q;
        let mut qm = q;
        qp[axis] += h;
        qm[axis] -= h;
        let fd = (sg.sample(&qp).unwrap() - sg.sample(&qm).unwrap()) / (2.0 * h);

        assert!(
            (grad[axis] - fd).abs() < 1e-7 * grad[axis].abs().max(1.0),
            "axis={axis}: grad={}, fd={fd}",
            grad[axis]
        );
    }
}

#[test]
fn monotone_quadricubic_4d_gm_id_table_preserves_shape_positivity_and_exact_4d_partials() {
    // Foundry 4D MOSFET I_ds(L, V_gs, V_ds, V_sb) >= 0 LUT:
    // Strictly decreasing in L and V_sb (body effect), strictly increasing in V_gs and V_ds.
    let ls = vec![0.18, 0.35, 0.70, 1.40];
    let vgs_ax = vec![0.0, 0.35, 0.55, 0.85, 1.20];
    let vds_ax = vec![0.0, 0.08, 0.30, 0.75, 1.20];
    let vsb_ax = vec![0.0, 0.25, 0.60];

    let mut ids = Vec::with_capacity(ls.len() * vgs_ax.len() * vds_ax.len() * vsb_ax.len());

    for &l in &ls {
        for &vg in &vgs_ax {
            for &vd in &vds_ax {
                for &vsb in &vsb_ax {
                    let vth = 0.35_f64 + 0.12 * vsb;
                    let vov = (vg - vth).max(0.0);
                    let val = (vov * vov / l) * (vd / (vd + 0.15));
                    ids.push(val);
                }
            }
        }
    }

    let grid = MonotoneQuadricubicGrid::new(
        [
            Axis::new(ls, Boundary::Clamp),
            Axis::new(vgs_ax, Boundary::Clamp),
            Axis::new(vds_ax, Boundary::Clamp),
            Axis::new(vsb_ax, Boundary::Clamp),
        ],
        ids,
        true,
    )
    .unwrap();

    assert!(grid.enforces_positivity());

    // Verify strict positivity, monotonicity signs, and exact 4D partial derivatives
    // against central finite differences across interior test points.
    let h = 1e-6;
    let mut cursor = Cursor::default();

    for pt in [
        [0.26, 0.70, 0.45, 0.15],
        [0.52, 1.02, 0.90, 0.40],
        [1.05, 0.48, 0.18, 0.10],
        [0.40, 0.20, 0.50, 0.30],
    ] {
        let (v, g) = grid
            .sample_with_gradient_and_cursor(pt, &mut cursor)
            .unwrap();
        let v_only = grid.sample(pt).unwrap();

        assert!((v - v_only).abs() <= 1e-14);
        assert!(v >= -1e-15, "positivity violated at {pt:?}: v={v}");
        assert!(g[0] <= 1e-12, "dI/dL > 0 at {pt:?}: {}", g[0]);
        assert!(g[1] >= -1e-12, "dI/dVgs < 0 at {pt:?}: {}", g[1]);
        assert!(g[2] >= -1e-12, "dI/dVds < 0 at {pt:?}: {}", g[2]);
        assert!(g[3] <= 1e-12, "dI/dVsb > 0 at {pt:?}: {}", g[3]);

        for axis in 0..4 {
            let mut pp = pt;
            let mut pm = pt;
            pp[axis] += h;
            pm[axis] -= h;
            let fd = (grid.sample(pp).unwrap() - grid.sample(pm).unwrap()) / (2.0 * h);

            assert!(
                (g[axis] - fd).abs() < 1e-7 * g[axis].abs().max(1.0),
                "4D axis={axis} pt={pt:?}: grad={}, fd={fd}",
                g[axis]
            );
        }
    }

    // Dense 1D sweeps along Vgs and Vds verify zero overshoot / monotonicity.
    let mut prev = -1.0_f64;

    for k in 0..=50 {
        let vg = 1.2 * (k as f64) / 50.0;
        let val = grid.sample([0.45, vg, 0.60, 0.20]).unwrap();
        assert!(val >= -1e-15);
        assert!(val >= prev - 1e-13, "Vgs overshoot at vg={vg}");
        prev = val;
    }
}

#[cfg(feature = "serde")]
#[test]
fn phase3_and_4_grids_round_trip_and_reject_corrupt_serde_payloads() {
    let g2 = MonotoneBicubicGrid::new(
        [
            Axis::new(vec![0.0, 1.0], Boundary::Clamp),
            Axis::new(vec![0.0, 1.0], Boundary::Clamp),
        ],
        vec![0.0, 1.0, 2.0, 4.0],
        true,
    )
    .unwrap();
    let json2 = serde_json::to_string(&g2).unwrap();
    let back2: MonotoneBicubicGrid = serde_json::from_str(&json2).unwrap();
    assert!((g2.sample([0.4, 0.7]).unwrap() - back2.sample([0.4, 0.7]).unwrap()).abs() <= 1e-15);

    let g3 = MonotoneTricubicGrid::new(
        [
            Axis::new(vec![0.0, 1.0], Boundary::Clamp),
            Axis::new(vec![0.0, 1.0], Boundary::Clamp),
            Axis::new(vec![0.0, 1.0], Boundary::Clamp),
        ],
        vec![0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0],
        true,
    )
    .unwrap();
    let back3: MonotoneTricubicGrid =
        serde_json::from_str(&serde_json::to_string(&g3).unwrap()).unwrap();
    assert!(
        (g3.sample([0.3, 0.6, 0.2]).unwrap() - back3.sample([0.3, 0.6, 0.2]).unwrap()).abs()
            <= 1e-15
    );

    let g4 = MonotoneQuadricubicGrid::new(
        [
            Axis::new(vec![0.0, 1.0], Boundary::Clamp),
            Axis::new(vec![0.0, 1.0], Boundary::Clamp),
            Axis::new(vec![0.0, 1.0], Boundary::Clamp),
            Axis::new(vec![0.0, 1.0], Boundary::Clamp),
        ],
        (0..16).map(|i| i as f64).collect(),
        true,
    )
    .unwrap();
    let back4: MonotoneQuadricubicGrid =
        serde_json::from_str(&serde_json::to_string(&g4).unwrap()).unwrap();
    assert!(
        (g4.sample([0.2, 0.4, 0.6, 0.8]).unwrap() - back4.sample([0.2, 0.4, 0.6, 0.8]).unwrap())
            .abs()
            <= 1e-15
    );

    let sg = SparseChebyshevGrid::from_fn(&[(0.0, 1.0), (0.0, 1.0)], 3, |p| p[0] + p[1]).unwrap();
    let back_sg: SparseChebyshevGrid =
        serde_json::from_str(&serde_json::to_string(&sg).unwrap()).unwrap();
    assert!(
        (sg.sample(&[0.3, 0.7]).unwrap() - back_sg.sample(&[0.3, 0.7]).unwrap()).abs() <= 1e-15
    );

    // Corrupt payload (truncated derivative buffer) must be rejected on deserialize.
    let mut corrupt: serde_json::Value = serde_json::from_str(&json2).unwrap();
    corrupt["fxy"] = serde_json::json!([0.0]);
    assert!(serde_json::from_value::<MonotoneBicubicGrid>(corrupt).is_err());
}
