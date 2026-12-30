//! Integration tests for BS30: Affine Arithmetic, hyperbolic-cross sparse
//! Taylor models, Lohner QR-preconditioning + Makino–Berz shrink-wrapping
//! ODE flowpipes, and vectorized ARM64 NEON interval Batch parity / zero-alloc.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use broomstick_interval::{
    AffineApprox, AffineForm, EnclosureError, FlowCoeff, FlowJet, FlowpipeOptions,
    HyperbolicCrossTaylorModel, Interval, MultiTaylorModel, NoiseAllocator, OdeVectorField,
    PreconditionedFlowpipeOptions, PreconditioningMode, add_into, checked_div_into, dot, dot_view,
    gemm, hyperbolic_cross_count, hyperbolic_cross_index, integrate_flowpipe,
    integrate_flowpipe_preconditioned, integrate_flowpipe_qr, mul_into, shrink_wrap_models,
    sub_into,
};
use broomstick_views::{MatrixView, MatrixViewMut, VectorView};

struct CountingAlloc;

thread_local! {
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: delegates directly to `System` allocator while counting allocations
// on the current thread so parallel test threads do not interfere.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get() + 1));
        // SAFETY: forwards to global `System` allocator with identical layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwards to global `System` allocator with identical pointer/layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get() + 1));
        // SAFETY: forwards to global `System` allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn alloc_count() -> usize {
    THREAD_ALLOCS.with(Cell::get)
}

/// Deterministic xorshift64 PRNG for reproducible enclosure sampling.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Uniform sample in `[-1.0, 1.0]`.
    fn next_unit(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1_u64 << 53) as f64);
        2.0 * u - 1.0
    }
}

struct HarmonicOscillator;

impl OdeVectorField<2> for HarmonicOscillator {
    fn eval<S: FlowCoeff, const K: usize>(
        &self,
        state: &[FlowJet<S, K>; 2],
    ) -> Result<[FlowJet<S, K>; 2], EnclosureError> {
        Ok([state[1].clone(), -&state[0]])
    }
}

struct LotkaVolterra;

impl OdeVectorField<2> for LotkaVolterra {
    fn eval<S: FlowCoeff, const K: usize>(
        &self,
        state: &[FlowJet<S, K>; 2],
    ) -> Result<[FlowJet<S, K>; 2], EnclosureError> {
        let c15 = FlowJet::constant(1.5)?;
        let c10 = FlowJet::constant(1.0)?;

        Ok([
            &state[0] * &(&c15 - &state[1]),
            &state[1] * &(&state[0] - &c10),
        ])
    }
}

struct VanDerPol {
    mu: f64,
}

impl OdeVectorField<2> for VanDerPol {
    fn eval<S: FlowCoeff, const K: usize>(
        &self,
        state: &[FlowJet<S, K>; 2],
    ) -> Result<[FlowJet<S, K>; 2], EnclosureError> {
        let one = FlowJet::constant(1.0)?;
        let mu = FlowJet::constant(self.mu)?;
        let x2 = &state[0] * &state[0];
        let damp = &(&mu * &(&one - &x2)) * &state[1];

        Ok([state[1].clone(), &damp - &state[0]])
    }
}

fn rk4_2d<F: Fn(f64, f64) -> (f64, f64)>(
    f: F,
    mut x: f64,
    mut y: f64,
    t: f64,
    steps: usize,
) -> (f64, f64) {
    let dt = t / (steps as f64);

    for _ in 0..steps {
        let (k1x, k1y) = f(x, y);
        let (k2x, k2y) = f(x + 0.5 * dt * k1x, y + 0.5 * dt * k1y);
        let (k3x, k3y) = f(x + 0.5 * dt * k2x, y + 0.5 * dt * k2y);
        let (k4x, k4y) = f(x + dt * k3x, y + dt * k3y);

        x += (dt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
        y += (dt / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y);
    }

    (x, y)
}

#[test]
fn affine_form_rigorous_enclosure_across_all_elementary_operations() {
    let mut alloc = NoiseAllocator::new();
    let x_dom = Interval::from_bounds(0.6, 1.4).unwrap();
    let y_dom = Interval::from_bounds(-0.5, 0.9).unwrap();
    let z_dom = Interval::from_bounds(1.5, 2.5).unwrap();

    let x = alloc.variable(x_dom).unwrap();
    let y = alloc.variable(y_dom).unwrap();
    let z = alloc.variable(z_dom).unwrap();

    // Exact cancellation of correlated symbols.
    let diff = &x - &x;
    assert_eq!(diff.interval_bounds(), Interval::ZERO);

    let ratio_self = x.div(&x).unwrap();
    assert_eq!(ratio_self.interval_bounds(), Interval::ONE);

    // Build nonlinear expressions exercising every elementary op.
    let sum_xy = &x + &y;
    let sub_xy = &x - &y;
    let mul_xy = &x * &y;
    let sqr_x = x.sqr();
    let inv_z = z.inv().unwrap();
    let inv_z_mr = z.inv_with_mode(AffineApprox::MinRange).unwrap();
    let div_xz = x.div(&z).unwrap();
    let sqrt_x = x.sqrt().unwrap();
    let sqrt_x_mr = x.sqrt_with_mode(AffineApprox::MinRange).unwrap();
    let exp_y = y.exp().unwrap();
    let exp_y_mr = y.exp_with_mode(AffineApprox::MinRange).unwrap();
    let ln_z = z.ln().unwrap();
    let ln_z_mr = z.ln_with_mode(AffineApprox::MinRange).unwrap();
    let sin_x = x.sin().unwrap();
    let cos_x = x.cos().unwrap();
    let sin_y = y.sin().unwrap(); // crosses inflection point x = 0!
    let cos_z = z.cos().unwrap(); // crosses inflection point x = pi/2!

    // Correlated composite expression: f(x, y, z) = (x - y) / z + sqrt(x) * exp(y) - ln(z) + sin(y) + cos(x)
    let composite =
        &(&(&sub_xy.div(&z).unwrap() + &(&sqrt_x * &exp_y)) - &ln_z) + &(&sin_y + &cos_x);

    // Verify MinRange never overshoots exact range endpoints on monotone functions.
    assert!(inv_z_mr.interval_bounds().lower().unwrap() >= 0.399_999_999);
    assert!(sqrt_x_mr.interval_bounds().lower().unwrap() >= 0.6_f64.sqrt() - 1e-12);

    // Check condensation preserves containment.
    let mut condensed = composite.clone();
    condensed.condense(1);
    assert!(
        composite
            .interval_bounds()
            .is_subset_of(condensed.interval_bounds())
    );

    let mut promoted = mul_xy.clone();
    let fresh = alloc.next_id().unwrap();
    promoted.promote_error_to_symbol(fresh).unwrap();
    assert_eq!(promoted.error_radius(), 0.0);
    assert!(
        mul_xy
            .interval_bounds()
            .is_subset_of(promoted.interval_bounds())
    );

    // Verify 2,000 sampled points strictly lie inside every enclosure.
    let mut rng = Rng(0xA11F_5EED_CAFE_1234);

    for _ in 0..2_000 {
        let ex = rng.next_unit();
        let ey = rng.next_unit();
        let ez = rng.next_unit();
        let xv = 1.0 + 0.4 * ex;
        let yv = 0.2 + 0.7 * ey;
        let zv = 2.0 + 0.5 * ez;

        assert!(sum_xy.interval_bounds().contains(xv + yv));
        assert!(sub_xy.interval_bounds().contains(xv - yv));
        assert!(mul_xy.interval_bounds().contains(xv * yv));
        assert!(sqr_x.interval_bounds().contains(xv * xv));
        assert!(inv_z.interval_bounds().contains(1.0 / zv));
        assert!(inv_z_mr.interval_bounds().contains(1.0 / zv));
        assert!(div_xz.interval_bounds().contains(xv / zv));
        assert!(sqrt_x.interval_bounds().contains(xv.sqrt()));
        assert!(sqrt_x_mr.interval_bounds().contains(xv.sqrt()));
        assert!(exp_y.interval_bounds().contains(yv.exp()));
        assert!(exp_y_mr.interval_bounds().contains(yv.exp()));
        assert!(ln_z.interval_bounds().contains(zv.ln()));
        assert!(ln_z_mr.interval_bounds().contains(zv.ln()));
        assert!(sin_x.interval_bounds().contains(xv.sin()));
        assert!(cos_x.interval_bounds().contains(xv.cos()));
        assert!(sin_y.interval_bounds().contains(yv.sin()));
        assert!(cos_z.interval_bounds().contains(zv.cos()));

        let comp_val = (xv - yv) / zv + xv.sqrt() * yv.exp() - zv.ln() + yv.sin() + xv.cos();
        assert!(
            composite.interval_bounds().contains(comp_val),
            "composite missed {comp_val} in {:?}",
            composite.interval_bounds().bounds()
        );
    }

    // Also test sqr is strictly tighter than general mul on x * x.
    assert!(
        sqr_x.interval_bounds().width().unwrap() < (&x * &x).interval_bounds().width().unwrap()
    );
}

#[test]
fn affine_form_500_parameter_correlated_pvt_box_tight_and_fast() {
    const D: usize = 500;

    let domains: Vec<Interval<f64>> = (0..D)
        .map(|i| {
            let nom = 1.0 + 0.002 * ((i % 25) as f64);
            let tol = 0.015;
            Interval::from_bounds(nom - tol, nom + tol).unwrap()
        })
        .collect();

    let start = std::time::Instant::now();
    let vars = AffineForm::from_box(&domains).unwrap();

    // Correlated 500-parameter PVT delay / gain balance network:
    //   S1 = sum_{i=0..D} w_i * p_i
    //   S2 = sum_{i=0..D} u_i * p_i
    //   Y  = (S1 - 0.85 * S2) / (1 + 0.01 * S1) + 0.25 * sqrt(1 + 0.002 * S2)
    // Naive interval arithmetic suffers severe dependency inflation on S1 and S2;
    // AffineForm tracks all 500 correlated noise symbols directly.
    let mut s1 = AffineForm::constant(0.0_f64).unwrap();
    let mut s2 = AffineForm::constant(0.0_f64).unwrap();
    let mut scratch = AffineForm::constant(0.0_f64).unwrap();
    let mut sum_buf = AffineForm::constant(0.0_f64).unwrap();

    for (i, v) in vars.iter().enumerate() {
        let w = 1.0 / (D as f64) * (1.0 + 0.3 * ((i % 7) as f64 - 3.0) / 3.0);
        let u = 1.0 / (D as f64) * (1.0 + 0.2 * (((i * 3) % 5) as f64 - 2.0) / 2.0);

        v.scale_into(w, &mut scratch).unwrap();
        s1.add_into(&scratch, &mut sum_buf);
        std::mem::swap(&mut s1, &mut sum_buf);

        v.scale_into(u, &mut scratch).unwrap();
        s2.add_into(&scratch, &mut sum_buf);
        std::mem::swap(&mut s2, &mut sum_buf);
    }

    let num = &s1 - &s2.scale(0.85).unwrap();
    let den = s1.scale(0.01).unwrap().add_interval(Interval::ONE);
    let term1 = num.div(&den).unwrap();
    let term2 = s2
        .scale(0.002)
        .unwrap()
        .add_interval(Interval::ONE)
        .sqrt()
        .unwrap()
        .scale(0.25)
        .unwrap();
    let y_aff = &term1 + &term2;
    let y_bounds = y_aff.interval_bounds();
    let elapsed = start.elapsed();

    // Exact worst-case corner range from linear sign alignment + MC sampling.
    let eval_pvt = |p: &[f64]| -> f64 {
        let mut v1 = 0.0_f64;
        let mut v2 = 0.0_f64;

        for (i, &pi) in p.iter().enumerate() {
            let w = 1.0 / (D as f64) * (1.0 + 0.3 * ((i % 7) as f64 - 3.0) / 3.0);
            let u = 1.0 / (D as f64) * (1.0 + 0.2 * (((i * 3) % 5) as f64 - 2.0) / 2.0);
            v1 += w * pi;
            v2 += u * pi;
        }

        (v1 - 0.85 * v2) / (1.0 + 0.01 * v1) + 0.25 * (1.0 + 0.002 * v2).sqrt()
    };

    // Corner maximizing/minimizing the exact affine sensitivities gives true extremal samples.
    let mut p_hi = vec![0.0_f64; D];
    let mut p_lo = vec![0.0_f64; D];

    for (i, dom) in domains.iter().enumerate() {
        let (lo, hi) = dom.bounds().unwrap();
        let coeff = y_aff
            .terms()
            .iter()
            .find(|&&(id, _)| id.0 == i as u32)
            .map_or(0.0, |&(_, c)| c);

        if coeff >= 0.0 {
            p_hi[i] = hi;
            p_lo[i] = lo;
        } else {
            p_hi[i] = lo;
            p_lo[i] = hi;
        }
    }

    let mut mc_min = eval_pvt(&p_lo);
    let mut mc_max = eval_pvt(&p_hi);
    assert!(y_bounds.contains(mc_min));
    assert!(y_bounds.contains(mc_max));

    let mut rng = Rng(0x500D_7777_1111_2222);
    let mut p_sample = vec![0.0_f64; D];

    for _ in 0..500 {
        for (i, dom) in domains.iter().enumerate() {
            let mid = dom.midpoint().unwrap();
            let rad = dom.radius().unwrap();
            p_sample[i] = mid + rad * rng.next_unit();
        }

        let val = eval_pvt(&p_sample);
        assert!(y_bounds.contains(val));
        mc_min = mc_min.min(val);
        mc_max = mc_max.max(val);
    }

    let aff_width = y_bounds.width().unwrap();
    let true_width = mc_max - mc_min;
    let overestimation = aff_width / true_width;

    assert!(
        overestimation < 1.2,
        "500-param AffineForm overestimation {overestimation:.4}x >= 1.2x (aff={aff_width:.6e}, true={true_width:.6e})"
    );

    // Compare against naive interval evaluation to prove dramatic correlation gain.
    let mut iv_s1 = Interval::ZERO;
    let mut iv_s2 = Interval::ZERO;

    for (i, &dom) in domains.iter().enumerate() {
        let w = 1.0 / (D as f64) * (1.0 + 0.3 * ((i % 7) as f64 - 3.0) / 3.0);
        let u = 1.0 / (D as f64) * (1.0 + 0.2 * (((i * 3) % 5) as f64 - 2.0) / 2.0);
        iv_s1 += Interval::point(w).unwrap() * dom;
        iv_s2 += Interval::point(u).unwrap() * dom;
    }

    let iv_y = (iv_s1 - Interval::point(0.85).unwrap() * iv_s2)
        .checked_div(Interval::ONE + Interval::point(0.01).unwrap() * iv_s1)
        .unwrap()
        + Interval::point(0.25).unwrap()
            * (Interval::ONE + Interval::point(0.002).unwrap() * iv_s2)
                .sqrt()
                .unwrap();

    assert!(
        aff_width < iv_y.width().unwrap() * 0.25,
        "AffineForm should beat naive interval arithmetic by >4x: aff={aff_width}, iv={}",
        iv_y.width().unwrap()
    );

    // Sanity check runtime even in debug mode (release is < 1 ms).
    assert!(
        elapsed.as_millis() < 500,
        "500-param AffineForm unexpectedly slow: {elapsed:?}"
    );
}

#[test]
fn hyperbolic_cross_breaks_combinatorial_explosion_and_preserves_soundness() {
    // Combinatorial reduction check.
    assert_eq!(hyperbolic_cross_index(&[0, 0, 0]), Some(1));
    assert_eq!(hyperbolic_cross_index(&[2, 1, 0]), Some(6));
    assert_eq!(hyperbolic_cross_count(10, 4), 86); // vs C(14, 4) = 1001 (>11x reduction!)
    assert_eq!(hyperbolic_cross_count(16, 4), 185); // vs C(20, 4) = 4845 (>26x reduction!)
    assert_eq!(hyperbolic_cross_count(20, 4), 271); // vs C(24, 4) = 10626 (>39x reduction!)

    // Dense MultiTaylorModel hyperbolic-cross truncation and multiplication.
    let doms = [
        Interval::from_bounds(0.8, 1.2).unwrap(),
        Interval::from_bounds(-0.3, 0.5).unwrap(),
        Interval::from_bounds(0.5, 1.1).unwrap(),
        Interval::from_bounds(-0.2, 0.4).unwrap(),
    ];
    let vars = MultiTaylorModel::<f64, 4, 4>::variables(doms).unwrap();
    let s = &(&vars[0] + &vars[1]) + &(&vars[2] + &vars[3]);
    let p_full = &s * &s;
    let p_hc = s.mul_hyperbolic_cross(&s, 3);
    let q_hc = p_hc.mul_hyperbolic_cross(&s, 3);

    // Confirm high-order cross terms were pruned (e.g. t0 * t1 * t2 has index 2*2*2 = 8 > 4).
    assert_eq!(q_hc.coeff([1, 1, 1, 0]), 0.0);

    // Verify zero warm-loop allocations for mul_hyperbolic_cross_into.
    let mut out_hc = MultiTaylorModel::<f64, 4, 4>::from_interval(Interval::ZERO);
    s.mul_hyperbolic_cross_into(&s, 3, &mut out_hc);

    let before = alloc_count();
    s.mul_hyperbolic_cross_into(&s, 3, &mut out_hc);
    assert_eq!(
        alloc_count() - before,
        0,
        "mul_hyperbolic_cross_into allocated on warm path"
    );

    // Verify rigorous containment on 500 sampled points.
    let mut rng = Rng(0xAC00_0098_7654_3210);

    for _ in 0..500 {
        let t: [f64; 4] = std::array::from_fn(|_| rng.next_unit());
        let x: [f64; 4] = std::array::from_fn(|j| {
            let mid = doms[j].midpoint().unwrap();
            let rad = doms[j].radius().unwrap();
            mid + rad * t[j]
        });
        let sv = x[0] + x[1] + x[2] + x[3];
        assert!(p_full.enclosure().contains(sv * sv));
        assert!(p_hc.enclosure().contains(sv * sv));
        assert!(q_hc.enclosure().contains(sv * sv * sv));
        assert!(q_hc.eval_point(t).unwrap().contains(sv * sv * sv));
    }

    // Sparse HyperbolicCrossTaylorModel at D = 20, level = 4 (impossible densely at ORD=4 cheaply!).
    let d20 = 20_usize;
    let doms20: Vec<Interval<f64>> = (0..d20)
        .map(|i| {
            let c = 0.5 + 0.05 * (i as f64);
            Interval::from_bounds(c - 0.02, c + 0.02).unwrap()
        })
        .collect();
    let sv20 = HyperbolicCrossTaylorModel::variables(4, &doms20).unwrap();
    let mut lin = HyperbolicCrossTaylorModel::constant(d20, 4, 0.0).unwrap();

    for (i, v) in sv20.iter().enumerate() {
        let w = if i % 2 == 0 { 0.1 } else { -0.08 };
        lin = &lin + &v.scale(Interval::point(w).unwrap());
    }

    let poly = &lin.square() - &lin.scale(Interval::point(0.5).unwrap());
    assert!(poly.term_count() <= hyperbolic_cross_count(d20, 4));

    for _ in 0..400 {
        let t: Vec<f64> = (0..d20).map(|_| rng.next_unit()).collect();
        let mut lv = 0.0_f64;

        for (i, &ti) in t.iter().enumerate() {
            let x = doms20[i].midpoint().unwrap() + doms20[i].radius().unwrap() * ti;
            let w = if i % 2 == 0 { 0.1 } else { -0.08 };
            lv += w * x;
        }

        let exact = lv * lv - 0.5 * lv;
        assert!(poly.enclosure().contains(exact));
        assert!(poly.eval_point(&t).unwrap().contains(exact));
    }
}

#[test]
fn lohner_qr_and_shrink_wrap_suppress_wrapping_on_harmonic_vdp_and_lv() {
    // 1. Harmonic oscillator over T = 4 * TAU (25.13 rad, 4 full rotations!).
    // Naive interval propagation (ORD = 0, None) blows up by exp(25.13) ~ 8e10x!
    // Lohner QR (ORD = 0) and Lohner QR + ShrinkWrap (ORD = 2) preserve exact width ~0.10!
    let x0_ho = [
        Interval::from_bounds(0.95, 1.05).unwrap(),
        Interval::from_bounds(-0.05, 0.05).unwrap(),
    ];
    let t_ho = 4.0 * std::f64::consts::TAU;
    let opts_ho = FlowpipeOptions::new(t_ho, 0.08)
        .with_step_bounds(1e-4, 0.1)
        .with_remainder_tol(1e-7, 1_000);

    let naive_ho = integrate_flowpipe::<2, 0, 5, _>(&HarmonicOscillator, x0_ho, opts_ho).unwrap();
    let qr_ho = integrate_flowpipe_preconditioned::<2, 0, 5, _>(
        &HarmonicOscillator,
        x0_ho,
        PreconditionedFlowpipeOptions::new(opts_ho, PreconditioningMode::LohnerQr),
    )
    .unwrap();
    let qr_sw_ho =
        integrate_flowpipe_qr::<2, 2, 5, _>(&HarmonicOscillator, x0_ho, opts_ho).unwrap();

    assert!(qr_ho.reached_t_end);
    assert!(qr_sw_ho.reached_t_end);
    assert!(x0_ho[0].is_subset_of(qr_ho.final_enclosure[0]));
    assert!(x0_ho[1].is_subset_of(qr_ho.final_enclosure[1]));
    assert!(x0_ho[0].is_subset_of(qr_sw_ho.final_enclosure[0]));
    assert!(x0_ho[1].is_subset_of(qr_sw_ho.final_enclosure[1]));

    let naive_w = naive_ho.final_enclosure[0].width().unwrap();
    let qr_w = qr_ho.final_enclosure[0].width().unwrap();
    let qr_sw_w = qr_sw_ho.final_enclosure[0].width().unwrap();

    assert!(
        qr_w < 0.105 && qr_sw_w < 0.105,
        "QR harmonic widths blew up: qr={qr_w}, qr_sw={qr_sw_w}"
    );
    assert!(
        naive_w > qr_w * 1e6,
        "expected orders-of-magnitude tightening over naive interval: naive={naive_w}, qr={qr_w}"
    );

    // 2. Nonlinear Van der Pol limit-cycle oscillator (mu = 1.0) over T = 5.0!
    let vdp = VanDerPol { mu: 1.0 };
    let x0_vdp = [
        Interval::from_bounds(1.39, 1.41).unwrap(),
        Interval::from_bounds(2.39, 2.41).unwrap(),
    ];
    let t_vdp = 5.0_f64;
    let opts_vdp = FlowpipeOptions::new(t_vdp, 0.04)
        .with_step_bounds(1e-4, 0.06)
        .with_remainder_tol(1e-6, 800);

    let naive_vdp = integrate_flowpipe::<2, 0, 5, _>(&vdp, x0_vdp, opts_vdp);
    let qr_vdp = integrate_flowpipe_preconditioned::<2, 0, 5, _>(
        &vdp,
        x0_vdp,
        PreconditionedFlowpipeOptions::new(opts_vdp, PreconditioningMode::LohnerQr),
    )
    .unwrap();
    let qr_sw_vdp = integrate_flowpipe_qr::<2, 2, 5, _>(&vdp, x0_vdp, opts_vdp).unwrap();

    assert!(qr_vdp.reached_t_end);
    assert!(qr_sw_vdp.reached_t_end);

    for &(ix, iy) in &[
        (1.39, 2.39),
        (1.41, 2.39),
        (1.39, 2.41),
        (1.41, 2.41),
        (1.40, 2.40),
    ] {
        let (rx, ry) = rk4_2d(|x, y| (y, (1.0 - x * x) * y - x), ix, iy, t_vdp, 25_000);
        assert!(
            qr_vdp.final_enclosure[0].contains(rx) && qr_vdp.final_enclosure[1].contains(ry),
            "LohnerQr Van der Pol missed ({rx}, {ry}) in {:?}",
            qr_vdp.final_enclosure
        );
        assert!(
            qr_sw_vdp.final_enclosure[0].contains(rx) && qr_sw_vdp.final_enclosure[1].contains(ry),
            "LohnerQrShrinkWrap Van der Pol missed ({rx}, {ry}) in {:?}",
            qr_sw_vdp.final_enclosure
        );
    }

    // Naive interval propagation either fails/collapses or blows up massively compared to QR.
    let qr_vdp_w = qr_sw_vdp.final_enclosure[0].width().unwrap();
    assert!(
        qr_vdp_w < 0.08,
        "Van der Pol QR+SW width too wide: {qr_vdp_w}"
    );

    if let Ok(nv) = naive_vdp {
        let nw = nv.final_enclosure[0].width().unwrap();
        assert!(
            nw > qr_vdp_w * 20.0,
            "expected massive tightening on Van der Pol: naive={nw}, qr_sw={qr_vdp_w}"
        );
    }

    // 3. Nonlinear Lotka–Volterra over T = 5.5 (>1 full nonlinear oscillation period!).
    let x0_lv = [
        Interval::from_bounds(0.99, 1.01).unwrap(),
        Interval::from_bounds(0.99, 1.01).unwrap(),
    ];
    let t_lv = 5.5_f64;
    let opts_lv = FlowpipeOptions::new(t_lv, 0.04)
        .with_step_bounds(1e-4, 0.06)
        .with_remainder_tol(1e-6, 800);

    let naive_lv = integrate_flowpipe::<2, 0, 5, _>(&LotkaVolterra, x0_lv, opts_lv);
    let sw_lv = integrate_flowpipe_preconditioned::<2, 2, 5, _>(
        &LotkaVolterra,
        x0_lv,
        PreconditionedFlowpipeOptions::new(opts_lv, PreconditioningMode::ShrinkWrap),
    )
    .unwrap();
    let qr_sw_lv = integrate_flowpipe_qr::<2, 2, 5, _>(&LotkaVolterra, x0_lv, opts_lv).unwrap();

    assert!(sw_lv.reached_t_end);
    assert!(qr_sw_lv.reached_t_end);

    for &(ix, iy) in &[
        (0.99, 0.99),
        (1.01, 0.99),
        (0.99, 1.01),
        (1.01, 1.01),
        (1.00, 1.00),
    ] {
        let (rx, ry) = rk4_2d(|x, y| (x * (1.5 - y), y * (x - 1.0)), ix, iy, t_lv, 25_000);
        assert!(sw_lv.final_enclosure[0].contains(rx) && sw_lv.final_enclosure[1].contains(ry));
        assert!(
            qr_sw_lv.final_enclosure[0].contains(rx) && qr_sw_lv.final_enclosure[1].contains(ry)
        );
    }

    let lv_w = qr_sw_lv.final_enclosure[0].width().unwrap();
    assert!(lv_w < 0.05, "Lotka-Volterra QR+SW width too wide: {lv_w}");

    if let Ok(nv) = naive_lv {
        let nw = nv.final_enclosure[0].width().unwrap();
        assert!(
            nw > lv_w * 50.0,
            "expected >50x tightening on Lotka-Volterra: naive={nw}, qr_sw={lv_w}"
        );
    }

    // 4. Standalone Makino–Berz shrink-wrapping absorbs remainder into polynomial.
    let mut tm = MultiTaylorModel::<f64, 2, 2>::variables([
        Interval::from_bounds(0.9, 1.1).unwrap(),
        Interval::from_bounds(-0.1, 0.1).unwrap(),
    ])
    .unwrap();
    tm[0] = tm[0].add_remainder(Interval::from_bounds(-1e-4, 1e-4).unwrap());
    tm[1] = tm[1].add_remainder(Interval::from_bounds(-1e-4, 1e-4).unwrap());
    let old_enc = [tm[0].enclosure(), tm[1].enclosure()];

    let q = shrink_wrap_models(&mut tm, 1.25).expect("shrink-wrap should certify");
    assert!((1.0..1.005).contains(&q));
    assert!(tm[0].remainder().magnitude().unwrap() < 1e-14);
    assert!(tm[1].remainder().magnitude().unwrap() < 1e-14);
    assert!(old_enc[0].is_subset_of(tm[0].enclosure()));
    assert!(old_enc[1].is_subset_of(tm[1].enclosure()));
}

#[test]
fn vectorized_batch_bit_exact_parity_and_zero_warm_allocs() {
    let samples_f64 = [
        Interval::<f64>::from_bounds(-1.25, 2.5).unwrap(),
        Interval::<f64>::from_bounds(0.5, 1.5).unwrap(),
        Interval::<f64>::from_bounds(-3.0, -0.25).unwrap(),
        Interval::<f64>::point(0.0).unwrap(),
        Interval::<f64>::from_bounds(f64::from_bits(1), f64::MIN_POSITIVE).unwrap(),
        Interval::<f64>::from_bounds(-1e200, 1e200).unwrap(),
        Interval::<f64>::from_bounds(f64::NEG_INFINITY, 1.0).unwrap(),
        Interval::<f64>::empty(),
        Interval::<f64>::point(1.0 / 3.0).unwrap(),
        Interval::<f64>::from_bounds(1e-300, 1e-290).unwrap(),
    ];

    let bits_eq_f64 = |a: Interval<f64>, b: Interval<f64>| {
        assert_eq!(
            a.bounds().map(|(l, h)| (l.to_bits(), h.to_bits())),
            b.bounds().map(|(l, h)| (l.to_bits(), h.to_bits()))
        );
    };
    let bits_eq_f32 = |a: Interval<f32>, b: Interval<f32>| {
        assert_eq!(
            a.bounds().map(|(l, h)| (l.to_bits(), h.to_bits())),
            b.bounds().map(|(l, h)| (l.to_bits(), h.to_bits()))
        );
    };

    for len in [
        0_usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 67, 131,
    ] {
        let lhs: Vec<_> = (0..len)
            .map(|i| samples_f64[i % samples_f64.len()])
            .collect();
        let rhs: Vec<_> = (0..len)
            .map(|i| samples_f64[(i * 3 + 1) % samples_f64.len()])
            .collect();
        let mut out = vec![Interval::ZERO; len];

        add_into(&lhs, &rhs, &mut out).unwrap();

        for i in 0..len {
            bits_eq_f64(out[i], lhs[i] + rhs[i]);
        }

        sub_into(&lhs, &rhs, &mut out).unwrap();

        for i in 0..len {
            bits_eq_f64(out[i], lhs[i] - rhs[i]);
        }

        mul_into(&lhs, &rhs, &mut out).unwrap();

        for i in 0..len {
            bits_eq_f64(out[i], lhs[i] * rhs[i]);
        }

        let fin_lhs: Vec<_> = (0..len)
            .map(|i| {
                Interval::<f64>::from_bounds(-2.0 + 0.05 * (i as f64), 1.5 + 0.07 * (i as f64))
                    .unwrap()
            })
            .collect();
        let nz_rhs: Vec<_> = (0..len)
            .map(|i| {
                if i % 2 == 0 {
                    Interval::<f64>::from_bounds(0.25 + 0.1 * (i as f64), 2.5 + 0.1 * (i as f64))
                        .unwrap()
                } else {
                    Interval::<f64>::from_bounds(-3.0 - 0.1 * (i as f64), -0.5).unwrap()
                }
            })
            .collect();

        checked_div_into(&fin_lhs, &nz_rhs, &mut out).unwrap();

        for i in 0..len {
            bits_eq_f64(out[i], fin_lhs[i].checked_div(nz_rhs[i]).unwrap());
        }

        let d_batch = dot(&fin_lhs, &nz_rhs).unwrap();
        let d_view = dot_view(
            VectorView::from_slice(&fin_lhs),
            VectorView::from_slice(&nz_rhs),
        )
        .unwrap();
        let d_scalar = fin_lhs
            .iter()
            .zip(&nz_rhs)
            .fold(Interval::ZERO, |acc, (&a, &b)| acc + a * b);
        bits_eq_f64(d_batch, d_scalar);
        bits_eq_f64(d_view, d_scalar);

        // Also test dot with mixed empty/inf/overflow inputs.
        let d_mix = dot(&lhs, &rhs).unwrap();
        let d_mix_scalar = lhs
            .iter()
            .zip(&rhs)
            .fold(Interval::ZERO, |acc, (&a, &b)| acc + a * b);
        bits_eq_f64(d_mix, d_mix_scalar);

        // f32 parity across lengths covering 16-wide 4-strip NEON and odd tails.
        let lhs32: Vec<_> = (0..len)
            .map(|i| {
                Interval::<f32>::from_bounds(-1.5 + 0.05 * (i as f32), 2.0 + 0.07 * (i as f32))
                    .unwrap()
            })
            .collect();
        let rhs32: Vec<_> = (0..len)
            .map(|i| {
                Interval::<f32>::from_bounds(0.5 + 0.03 * (i as f32), 1.5 + 0.04 * (i as f32))
                    .unwrap()
            })
            .collect();
        let mut out32 = vec![Interval::ZERO; len];

        add_into(&lhs32, &rhs32, &mut out32).unwrap();

        for i in 0..len {
            bits_eq_f32(out32[i], lhs32[i] + rhs32[i]);
        }

        sub_into(&lhs32, &rhs32, &mut out32).unwrap();

        for i in 0..len {
            bits_eq_f32(out32[i], lhs32[i] - rhs32[i]);
        }

        mul_into(&lhs32, &rhs32, &mut out32).unwrap();

        for i in 0..len {
            bits_eq_f32(out32[i], lhs32[i] * rhs32[i]);
        }

        checked_div_into(&lhs32, &rhs32, &mut out32).unwrap();

        for i in 0..len {
            bits_eq_f32(out32[i], lhs32[i].checked_div(rhs32[i]).unwrap());
        }

        let d32_batch = dot(&lhs32, &rhs32).unwrap();
        let d32_scalar = lhs32
            .iter()
            .zip(&rhs32)
            .fold(Interval::ZERO, |acc, (&a, &b)| acc + a * b);
        bits_eq_f32(d32_batch, d32_scalar);
    }

    // GEMM parity across rectangular shapes (including non-multiple-of-4 columns and K > 32).
    for &(m, k_dim, n) in &[(1, 1, 1), (3, 5, 4), (5, 37, 9), (8, 16, 8)] {
        let a_data: Vec<Interval<f64>> = (0..m * k_dim)
            .map(|i| {
                let lo = -1.2 + 0.03 * ((i % 41) as f64);
                let hi = lo + 0.8 + 0.02 * ((i % 19) as f64);
                Interval::from_bounds(lo, hi).unwrap()
            })
            .collect();
        let b_data: Vec<Interval<f64>> = (0..k_dim * n)
            .map(|i| {
                let lo = -0.8 + 0.04 * ((i % 37) as f64);
                let hi = lo + 0.9 + 0.01 * ((i % 23) as f64);
                Interval::from_bounds(lo, hi).unwrap()
            })
            .collect();
        let mut c_data = vec![Interval::ZERO; m * n];

        let a_view = MatrixView::from_row_major(&a_data, m, k_dim).unwrap();
        let b_view = MatrixView::from_row_major(&b_data, k_dim, n).unwrap();
        let c_view = MatrixViewMut::from_row_major(&mut c_data, m, n).unwrap();

        gemm(a_view, b_view, c_view).unwrap();

        for r in 0..m {
            for c in 0..n {
                let mut ref_sum = Interval::ZERO;

                for k in 0..k_dim {
                    ref_sum += a_view[(r, k)] * b_view[(k, c)];
                }

                bits_eq_f64(c_data[r * n + c], ref_sum);
            }
        }

        // f32 GEMM parity.
        let a32: Vec<Interval<f32>> = (0..m * k_dim)
            .map(|i| {
                let lo = -1.2 + 0.03 * ((i % 41) as f32);
                let hi = lo + 0.8 + 0.02 * ((i % 19) as f32);
                Interval::from_bounds(lo, hi).unwrap()
            })
            .collect();
        let b32: Vec<Interval<f32>> = (0..k_dim * n)
            .map(|i| {
                let lo = -0.8 + 0.04 * ((i % 37) as f32);
                let hi = lo + 0.9 + 0.01 * ((i % 23) as f32);
                Interval::from_bounds(lo, hi).unwrap()
            })
            .collect();
        let mut c32 = vec![Interval::ZERO; m * n];

        let a32_v = MatrixView::from_row_major(&a32, m, k_dim).unwrap();
        let b32_v = MatrixView::from_row_major(&b32, k_dim, n).unwrap();
        let c32_v = MatrixViewMut::from_row_major(&mut c32, m, n).unwrap();

        gemm(a32_v, b32_v, c32_v).unwrap();

        for r in 0..m {
            for c in 0..n {
                let mut ref_sum = Interval::ZERO;

                for k in 0..k_dim {
                    ref_sum += a32_v[(r, k)] * b32_v[(k, c)];
                }

                bits_eq_f32(c32[r * n + c], ref_sum);
            }
        }
    }

    // Counting-allocator zero warm-loop heap allocation check across Batch and AffineForm.
    let a = vec![Interval::from_bounds(-1.5_f64, 2.25).unwrap(); 256];
    let b = vec![Interval::from_bounds(0.5_f64, 1.75).unwrap(); 256];
    let mut out = vec![Interval::ZERO; 256];
    let ma = vec![Interval::from_bounds(-1.0_f64, 1.5).unwrap(); 64];
    let mb = vec![Interval::from_bounds(0.25_f64, 1.25).unwrap(); 64];
    let mut mc = vec![Interval::ZERO; 64];

    let aff_doms: Vec<Interval<f64>> = (0..32)
        .map(|i| Interval::from_bounds(1.0 + 0.01 * (i as f64), 1.1 + 0.01 * (i as f64)).unwrap())
        .collect();
    let aff_vars = AffineForm::from_box(&aff_doms).unwrap();
    let mut aff_a = aff_vars[0].clone();

    for v in &aff_vars[1..16] {
        aff_a = &aff_a + v;
    }

    let mut aff_b = aff_vars[8].clone();

    for v in &aff_vars[9..24] {
        aff_b = &aff_b + v;
    }

    let mut aff_out = &aff_a * &aff_b;

    let before = alloc_count();

    add_into(&a, &b, &mut out).unwrap();
    sub_into(&a, &b, &mut out).unwrap();
    mul_into(&a, &b, &mut out).unwrap();
    checked_div_into(&a, &b, &mut out).unwrap();
    let _ = dot(&a, &b).unwrap();
    gemm(
        MatrixView::from_row_major(&ma, 8, 8).unwrap(),
        MatrixView::from_row_major(&mb, 8, 8).unwrap(),
        MatrixViewMut::from_row_major(&mut mc, 8, 8).unwrap(),
    )
    .unwrap();
    aff_a.add_into(&aff_b, &mut aff_out);
    aff_a.sub_into(&aff_b, &mut aff_out);
    aff_a.mul_into(&aff_b, &mut aff_out);
    aff_a.scale_into(1.5, &mut aff_out).unwrap();
    aff_a.neg_into(&mut aff_out);
    let _ = aff_out.interval_bounds();

    assert_eq!(
        alloc_count() - before,
        0,
        "warm-loop interval Batch / AffineForm routines must perform zero heap allocations"
    );
}
