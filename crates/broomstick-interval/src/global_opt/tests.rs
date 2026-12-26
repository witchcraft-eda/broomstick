//! Unit tests for certified global optimization (`global_opt`).
#![forbid(unsafe_code)]

use super::*;

fn box_contains_point<const D: usize>(boxes: &[[Interval<f64>; D]], pt: &[f64; D]) -> bool {
    boxes
        .iter()
        .any(|b| (0..D).all(|axis| b[axis].contains(pt[axis])))
}

#[test]
fn certified_global_min_encloses_both_six_hump_camel_minima() {
    // Six-Hump Camel on [-2, 2] x [-1.2, 1.2]:
    // f(x, y) = (4 - 2.1 x^2 + x^4/3) x^2 + x y + (-4 + 4 y^2) y^2
    // Exact 2 symmetric global minima:
    // (+0.08984201310031806, -0.7126564030207396) and (-0.08984201310031806, +0.7126564030207396)
    // Exact global minimum value: f* = -1.0316284534898774.
    let domain = [
        Interval::from_bounds(-2.0, 2.0).unwrap(),
        Interval::from_bounds(-1.2, 1.2).unwrap(),
    ];

    let eval_camel = |v: &[MultiTaylorModel<f64, 2, 3>; 2]|
     -> Result<MultiTaylorModel<f64, 2, 3>, EnclosureError> {
        let x = &v[0];
        let y = &v[1];
        let x2 = x * x;
        let x4 = &x2 * &x2;
        let y2 = y * y;
        let c4 = MultiTaylorModel::constant(4.0)?;
        let c21 = MultiTaylorModel::constant(2.1)?;
        let c_third = MultiTaylorModel::constant(1.0 / 3.0)?;

        let t1 = (&(&c4 - &(&c21 * &x2)) + &(&c_third * &x4)) * x2;
        let t2 = x * y;
        let t3 = (&(&c4 * &y2) - &c4) * y2;

        Ok(&(&t1 + &t2) + &t3)
    };

    let opts = GlobalOptOptions::default()
        .with_tolerances(1e-8, 1e-6)
        .with_max_boxes(20_000);
    let res = certified_global_min::<2, 3, _>(domain, opts, eval_camel).unwrap();

    let f_star = -1.031_628_453_489_877_4_f64;
    let m1 = [0.089_842_013_100_318_06, -0.712_656_403_020_739_6];
    let m2 = [-0.089_842_013_100_318_06, 0.712_656_403_020_739_6];

    assert!(res.converged);
    assert!(
        res.value_enclosure.contains(f_star),
        "enclosure {:?} missed exact f* = {f_star}",
        res.value_enclosure.bounds()
    );
    assert!(res.value_enclosure.width().unwrap() <= 1e-8);
    assert!(
        box_contains_point(&res.optimizer_boxes, &m1),
        "missed minimizer 1!"
    );
    assert!(
        box_contains_point(&res.optimizer_boxes, &m2),
        "missed minimizer 2!"
    );

    // Now run with Krawczyk + monotonicity + 2x2 non-convexity pruning and verify massive speedup!
    let grad_camel = |b: &[Interval<f64>; 2]| -> [Interval<f64>; 2] {
        let x = b[0];
        let y = b[1];
        let x2 = x.square();
        let x3 = x2 * x;
        let x5 = x3 * x2;
        let y3 = y.square() * y;
        let c8 = Interval::point(8.0).unwrap();
        let c84 = Interval::point(8.4).unwrap();
        let c2 = Interval::point(2.0).unwrap();
        let c16 = Interval::point(16.0).unwrap();

        let gx = c8 * x - c84 * x3 + c2 * x5 + y;
        let gy = x - c8 * y + c16 * y3;

        [gx, gy]
    };

    let hess_camel = |b: &[Interval<f64>; 2]| -> [[Interval<f64>; 2]; 2] {
        let x2 = b[0].square();
        let x4 = x2.square();
        let y2 = b[1].square();
        let c8 = Interval::point(8.0).unwrap();
        let c252 = Interval::point(25.2).unwrap();
        let c10 = Interval::point(10.0).unwrap();
        let c48 = Interval::point(48.0).unwrap();

        [
            [c8 - c252 * x2 + c10 * x4, Interval::ONE],
            [Interval::ONE, c48 * y2 - c8],
        ]
    };

    let res_k = certified_global_min_krawczyk::<2, 3, _, _, _>(
        domain, opts, eval_camel, grad_camel, hess_camel,
    )
    .unwrap();

    assert!(res_k.converged);
    assert!(res_k.value_enclosure.contains(f_star));
    assert!(box_contains_point(&res_k.optimizer_boxes, &m1));
    assert!(box_contains_point(&res_k.optimizer_boxes, &m2));
    assert!(
        res_k.boxes_evaluated < res.boxes_evaluated,
        "expected Krawczyk pruning to evaluate fewer boxes ({} vs {})",
        res_k.boxes_evaluated,
        res.boxes_evaluated
    );
}

#[test]
fn krawczyk_prunes_boundary_face_and_rejects_pure_saddle_via_2x2_minor() {
    // Boundary-face minimizer with interior free axis:
    //   f(x, y, z) = 2*x + (y - 0.3)^2 + (z + 0.4)^2 + 0.2*y*z on [0, 2] x [-1, 1] x [-1, 1].
    //   df/dx = 2 > 0 everywhere => monotonicity collapses x = 0 immediately, leaving free (y, z)!
    //   Reduced stationary system on x = 0: 2(y - 0.3) + 0.2 z = 0, 2(z + 0.4) + 0.2 y = 0.
    //   Exact solution: y* = (0.6 - 0.2*(-0.4))/(2 - 0.02)... wait: solve 2x2 linear system:
    //   2 y + 0.2 z = 0.6, 0.2 y + 2 z = -0.8 => det = 3.96,
    //   y* = (1.2 + 0.16) / 3.96 = 1.36 / 3.96, z* = (-1.6 - 0.12) / 3.96 = -1.72 / 3.96.
    let domain = [
        Interval::from_bounds(0.0, 2.0).unwrap(),
        Interval::from_bounds(-1.0, 1.0).unwrap(),
        Interval::from_bounds(-1.0, 1.0).unwrap(),
    ];

    let y_star = 1.36_f64 / 3.96_f64;
    let z_star = -1.72_f64 / 3.96_f64;
    let f_star = (y_star - 0.3).powi(2) + (z_star + 0.4).powi(2) + 0.2 * y_star * z_star;

    let opts = GlobalOptOptions::default()
        .with_tolerances(1e-10, 1e-8)
        .with_max_boxes(2_000);

    let res = certified_global_min_krawczyk::<3, 2, _, _, _>(
        domain,
        opts,
        |v| {
            let x = &v[0];
            let y = &v[1];
            let z = &v[2];
            let dy = y - &MultiTaylorModel::constant(0.3)?;
            let dz = z + &MultiTaylorModel::constant(0.4)?;

            Ok(
                &(&(MultiTaylorModel::constant(2.0)? * x.clone()) + &dy.square())
                    + &(&dz.square() + &(MultiTaylorModel::constant(0.2)? * (y * z))),
            )
        },
        |b| {
            let c2 = Interval::point(2.0).unwrap();
            let c02 = Interval::point(0.2).unwrap();
            let c03 = Interval::point(0.3).unwrap();
            let c04 = Interval::point(0.4).unwrap();

            [
                c2,
                c2 * (b[1] - c03) + c02 * b[2],
                c2 * (b[2] + c04) + c02 * b[1],
            ]
        },
        |_b| {
            let c2 = Interval::point(2.0).unwrap();
            let c02 = Interval::point(0.2).unwrap();

            [
                [Interval::ZERO, Interval::ZERO, Interval::ZERO],
                [Interval::ZERO, c2, c02],
                [Interval::ZERO, c02, c2],
            ]
        },
    )
    .unwrap();

    assert!(res.converged);
    assert!(
        res.value_enclosure.contains(f_star),
        "boundary face min missed f*={f_star}: {:?}",
        res.value_enclosure.bounds()
    );
    assert!(box_contains_point(
        &res.optimizer_boxes,
        &[0.0, y_star, z_star]
    ));
    assert!(
        res.boxes_evaluated <= 40,
        "expected boundary-face reduced Krawczyk to converge in <= 40 boxes, got {}",
        res.boxes_evaluated
    );

    // Pure saddle rejection via 2x2 principal minor:
    //   g(x, y) = 0.01 x^2 + 0.01 y^2 + x * y on [-1, 1]^2.
    //   H_xx = 0.02 > 0, H_yy = 0.02 > 0 (diagonal check CANNOT reject!),
    //   but H_xx * H_yy - H_xy^2 = 0.0004 - 1 = -0.9996 < 0 -> every interior box is rejected!
    //   Exact global minima lie on corners (+1, -1) and (-1, +1) with f* = -0.98.
    let saddle_dom = [
        Interval::from_bounds(-1.0, 1.0).unwrap(),
        Interval::from_bounds(-1.0, 1.0).unwrap(),
    ];
    let saddle_res = certified_global_min_krawczyk::<2, 2, _, _, _>(
        saddle_dom,
        GlobalOptOptions::default()
            .with_tolerances(1e-9, 1e-7)
            .with_max_boxes(500),
        |v| {
            let x = &v[0];
            let y = &v[1];
            let c = MultiTaylorModel::constant(0.01)?;
            Ok(&(&(&c * &x.square()) + &(&c * &y.square())) + &(x * y))
        },
        |b| {
            let c = Interval::point(0.02).unwrap();
            [c * b[0] + b[1], c * b[1] + b[0]]
        },
        |_| {
            let c = Interval::point(0.02).unwrap();
            [[c, Interval::ONE], [Interval::ONE, c]]
        },
    )
    .unwrap();

    assert!(saddle_res.converged);
    assert!(saddle_res.value_enclosure.contains(-0.98));
    assert!(box_contains_point(
        &saddle_res.optimizer_boxes,
        &[1.0, -1.0]
    ));
    assert!(box_contains_point(
        &saddle_res.optimizer_boxes,
        &[-1.0, 1.0]
    ));
}

#[cfg(feature = "exact")]
#[test]
fn certified_global_min_encloses_all_three_branin_minima() {
    // Classic multimodal Branin-Hoo benchmark on [-5, 10] x [0, 15]:
    // f(x, y) = (y - b x^2 + c x - 6)^2 + 10(1 - t) cos(x) + 10
    // 3 global minima at (-pi, 12.275), (pi, 2.275), (3 pi, 2.475) with f* = 0.39788735772973816.
    let pi = core::f64::consts::PI;
    let b = 5.1 / (4.0 * pi * pi);
    let c = 5.0 / pi;
    let s = 10.0 * (1.0 - 1.0 / (8.0 * pi));

    let domain = [
        Interval::from_bounds(-5.0, 10.0).unwrap(),
        Interval::from_bounds(0.0, 15.0).unwrap(),
    ];

    let eval_branin = |v: &[MultiTaylorModel<f64, 2, 3>; 2]|
     -> Result<MultiTaylorModel<f64, 2, 3>, EnclosureError> {
        let x = &v[0];
        let y = &v[1];
        let x2 = x * x;
        let term = &(y - &(MultiTaylorModel::constant(b)? * x2))
            + &(MultiTaylorModel::constant(c)? * x.clone())
            - MultiTaylorModel::constant(6.0)?;
        let cos_x = x.cos()?;

        Ok(&(&term * &term)
            + &(MultiTaylorModel::constant(s)? * cos_x)
            + MultiTaylorModel::constant(10.0)?)
    };

    let opts = GlobalOptOptions::default()
        .with_tolerances(1e-5, 1e-3)
        .with_max_boxes(8_000);
    let res = certified_global_min_krawczyk::<2, 3, _, _, _>(
        domain,
        opts,
        eval_branin,
        |box_iv| {
            let x = box_iv[0];
            let y = box_iv[1];
            let term = y - Interval::point(b).unwrap() * x.square()
                + Interval::point(c).unwrap() * x
                - Interval::point(6.0).unwrap();
            let dterm_dx = Interval::point(-2.0 * b).unwrap() * x + Interval::point(c).unwrap();
            let gx = Interval::point(2.0).unwrap() * term * dterm_dx
                - Interval::point(s).unwrap() * x.sin();
            let gy = Interval::point(2.0).unwrap() * term;

            [gx, gy]
        },
        |box_iv| {
            let x = box_iv[0];
            let y = box_iv[1];
            let term = y - Interval::point(b).unwrap() * x.square()
                + Interval::point(c).unwrap() * x
                - Interval::point(6.0).unwrap();
            let dterm_dx = Interval::point(-2.0 * b).unwrap() * x + Interval::point(c).unwrap();
            let hxx = Interval::point(2.0).unwrap() * dterm_dx.square()
                + Interval::point(-4.0 * b).unwrap() * term
                - Interval::point(s).unwrap() * x.cos();
            let hxy = Interval::point(2.0).unwrap() * dterm_dx;
            let hyy = Interval::point(2.0).unwrap();

            [[hxx, hxy], [hxy, hyy]]
        },
    )
    .unwrap();

    let f_star = 0.397_887_357_729_738_16_f64;
    let minima = [[-pi, 12.275], [pi, 2.275], [3.0 * pi, 2.475]];

    assert!(res.converged);
    assert!(res.value_enclosure.contains(f_star));

    for (idx, m) in minima.iter().enumerate() {
        assert!(
            box_contains_point(&res.optimizer_boxes, m),
            "Branin missed global minimum #{idx}: {m:?}"
        );
    }
}

#[test]
fn certified_global_extrema_3d_rosenbrock_and_miri_smoke() {
    // 3D Rosenbrock on [0.5, 1.5]^3: unique minimum at (1, 1, 1) with f* = 0.
    let domain = [
        Interval::from_bounds(0.5, 1.5).unwrap(),
        Interval::from_bounds(0.5, 1.5).unwrap(),
        Interval::from_bounds(0.5, 1.5).unwrap(),
    ];

    let eval_rosen = |v: &[MultiTaylorModel<f64, 3, 2>; 3]|
     -> Result<MultiTaylorModel<f64, 3, 2>, EnclosureError> {
        let one = MultiTaylorModel::constant(1.0)?;
        let c10 = MultiTaylorModel::constant(10.0)?;
        let mut acc = MultiTaylorModel::constant(0.0)?;

        for i in 0..2 {
            let t1 = &v[i + 1] - &(&v[i] * &v[i]);
            let t2 = &one - &v[i];
            acc = &acc + &(&(&c10 * &(&t1 * &t1)) + &(&t2 * &t2));
        }

        Ok(acc)
    };

    let opts = GlobalOptOptions::default()
        .with_tolerances(1e-4, 1e-3)
        .with_max_boxes(8_000);
    let ext = certified_global_extrema::<3, 2, _>(domain, opts, eval_rosen).unwrap();

    assert!(ext.min.value_enclosure.contains(0.0));
    assert!(box_contains_point(
        &ext.min.optimizer_boxes,
        &[1.0, 1.0, 1.0]
    ));
    assert!(ext.max.value_enclosure.lower().unwrap() > 10.0);
    assert!(ext.range.contains(0.0));
}

#[test]
fn certified_global_opt_small_smoke_miri() {
    // 1D double-well f(x) = (x^2 - 1)^2 + 0.1 x on [-2, 2].
    let domain = [Interval::from_bounds(-2.0, 2.0).unwrap()];
    let opts = GlobalOptOptions::default()
        .with_tolerances(1e-5, 1e-4)
        .with_max_boxes(200);

    let ext = certified_global_extrema::<1, 3, _>(domain, opts, |v| {
        let x = &v[0];
        let one = MultiTaylorModel::constant(1.0)?;
        let d = &(x * x) - &one;

        Ok(&(&d * &d) + &(MultiTaylorModel::constant(0.1)? * x.clone()))
    })
    .unwrap();

    assert!(ext.min.converged);
    assert!(ext.min.value_enclosure.upper().unwrap() < -0.09);
    assert!(ext.max.value_enclosure.lower().unwrap() > 9.1);
}
