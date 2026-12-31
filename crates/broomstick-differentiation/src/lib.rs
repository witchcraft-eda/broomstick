#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

mod branchless_impl;
#[cfg(feature = "complex")]
mod complex_step;
mod macros;
mod richardson;
#[cfg(feature = "alloc")]
pub mod sparse_coloring;

pub mod dual;
pub mod dual_batch;
pub mod hyper_dual;
pub mod jet;
pub mod reverse;
pub mod revolve;
pub mod taylor;

pub mod compiled;
pub mod implicit;

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use broomstick_core::{Float, Scaled};
#[cfg(feature = "alloc")]
use broomstick_views::MatrixViewMut;

pub use broomstick_core::checked::perturb;
#[cfg(feature = "complex")]
pub use complex_step::{complex_step, complex_step_with, try_complex_step, try_complex_step_with};
pub use dual::{Dual, derivative};
#[cfg(feature = "alloc")]
pub use dual::{gradient_into, jacobian_forward_into};
pub use dual_batch::DualBatch;
#[cfg(feature = "alloc")]
pub use hyper_dual::hessian_forward_into;
pub use hyper_dual::{HyperDual, hessian_forward, second_derivative};
pub use jet::{Jet, gradient, jacobian_forward};
#[cfg(feature = "alloc")]
pub use reverse::{HvpSession, HvpWorkspace, hvp_and_grad_into, hvp_into};
pub use reverse::{
    RevVar, ReverseError, ReverseTape, TapeCheckpoint, TapeNode, TapeScalar,
    hvp_and_grad_with_scratch, hvp_with_scratch,
};
pub use revolve::{
    OnlineForwardAction, OnlineReverseSchedule, OnlineRevolve, RevolveAction, RevolveSchedule,
    revolve_max_steps, revolve_min_advances, revolve_min_reps,
};
pub use richardson::{
    RichardsonOptions, RichardsonReport, richardson, richardson_with, try_richardson,
    try_richardson_with,
};
#[cfg(feature = "alloc")]
pub use sparse_coloring::{
    Coloring, SparseJacobianWorkspace, SparsityPattern, color_hessian_symmetric,
    color_jacobian_columns, color_jacobian_rows, sparse_hessian_forward_into,
    sparse_hessian_from_gradient_batched_into, sparse_hessian_from_gradient_into,
    sparse_jacobian_forward_batched_into, sparse_jacobian_forward_into,
    sparse_jacobian_reverse_into,
};
pub use taylor::{Taylor, taylor_derivatives};

#[cfg(feature = "alloc")]
pub use compiled::{
    CompiledBatchWorkspace, CompiledDualBatchWorkspace, CompiledTape, CompiledWorkspace,
    GraphBuilder, GraphVar,
};
pub use compiled::{CompiledError, CompiledTapeRef, Instruction, OpCode};
#[cfg(feature = "alloc")]
pub use implicit::{DenseLinearSolver, ImplicitWorkspace, implicit_jacobian_into};
pub use implicit::{
    DenseLu, ImplicitError, implicit_jvp_dual_into, implicit_jvp_into, implicit_vjp_into,
    implicit_vjp_tape_into,
};

/// Failure to construct a finite numerical derivative.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum Error<E = core::convert::Infallible> {
    /// An offset was invalid or did not change its coordinate.
    #[error("step must produce distinct finite samples")]
    Step,
    /// Non-finite callback value or derivative.
    #[error("derivative outside representable range")]
    Range,
    /// Samples, slices, or Jacobian dimensions disagree.
    #[error("mismatched sample, slice, or Jacobian dimensions")]
    Shape,
    /// The callback returned an error.
    #[error("derivative evaluation failed ({0})")]
    Evaluation(#[source] E),
}

/// Principled forward-difference step size proportional to `ε^(1/2) * max(|x|, |scale|)`.
/// Falls back to unit scale when both `x` and `scale` are zero.
#[must_use]
pub fn optimal_step_forward<F: Float>(x: F, scale: F) -> F {
    optimal_step(x, scale, F::EPSILON.sqrt())
}

/// Principled central-difference step size proportional to `ε^(1/3) * max(|x|, |scale|)`.
/// Falls back to unit scale when both `x` and `scale` are zero.
#[must_use]
pub fn optimal_step_central<F: Float>(x: F, scale: F) -> F {
    optimal_step(x, scale, F::EPSILON.cbrt())
}

fn optimal_step<F: Float>(x: F, scale: F, factor: F) -> F {
    if x.is_nan() || scale.is_nan() {
        return F::NAN;
    }

    let magnitude = x.abs().max(scale.abs());
    let reference = if magnitude > F::ZERO && magnitude.is_finite() {
        magnitude
    } else {
        F::ONE
    };

    factor * reference
}

/// Compute `(b - a) / width` without narrowing the intermediate range.
/// Keep this representation when a subsequent change of scale may bring
/// a very large or very small derivative back into range.
pub fn secant<F: Float>(a: F, b: F, width: F) -> Scaled<F> {
    secant_scaled(a, b, Scaled::from(width))
}

fn secant_scaled<F: Float>(a: F, b: F, width: Scaled<F>) -> Scaled<F> {
    (Scaled::from(b) - Scaled::from(a)) / width
}

/// Combine two neighboring secants on an uneven grid. The left slope
/// has the weight of the right interval, and vice versa.
pub fn three_point<F: Float>(
    left: Scaled<F>,
    right: Scaled<F>,
    h_left: F,
    h_right: F,
) -> Scaled<F> {
    three_point_scaled(left, right, Scaled::from(h_left), Scaled::from(h_right))
}

fn three_point_scaled<F: Float>(
    left: Scaled<F>,
    right: Scaled<F>,
    h_left: Scaled<F>,
    h_right: Scaled<F>,
) -> Scaled<F> {
    (left * h_right + right * h_left) / (h_left + h_right)
}

fn checked<F: Float, E>(x: Scaled<F>) -> Result<F, Error<E>> {
    let value = x.rounded();

    if value.is_finite() && (value != F::ZERO || x.is_zero()) {
        Ok(value)
    } else {
        Err(Error::Range)
    }
}

/// One-sided derivative, using the actual representable displacement.
///
/// # Errors
/// Returns an error on an unresolved step, nonfinite sample or out-of-range result.
pub fn forward<F: Float>(mut f: impl FnMut(F) -> F, x: F, h: F) -> Result<F, Error> {
    try_forward(|t| Ok(f(t)), x, h)
}

/// One-sided derivative of a fallible callback, using the actual representable displacement.
///
/// # Errors
/// Propagates callback failures and rejects unresolved steps or out-of-range results.
pub fn try_forward<F: Float, E>(
    mut f: impl FnMut(F) -> Result<F, E>,
    x: F,
    h: F,
) -> Result<F, Error<E>> {
    let hi = perturb(x, h).map_err(|_| Error::Step)?;
    let fx = f(x).map_err(Error::Evaluation)?;
    let fhi = f(hi).map_err(Error::Evaluation)?;

    checked(secant(fx, fhi, hi - x))
}

/// Centered derivative using the actual left and right spacings.
///
/// # Errors
/// Returns an error on an invalid step, nonfinite sample or out-of-range result.
pub fn central<F: Float>(mut f: impl FnMut(F) -> F, x: F, h: F) -> Result<F, Error> {
    try_central(|t| Ok(f(t)), x, h)
}

/// Centered derivative of a fallible callback using the actual left and right spacings.
///
/// # Errors
/// Propagates callback failures and rejects invalid steps or out-of-range results.
pub fn try_central<F: Float, E>(
    mut f: impl FnMut(F) -> Result<F, E>,
    x: F,
    h: F,
) -> Result<F, Error<E>> {
    if !h.is_finite() || h <= F::ZERO {
        return Err(Error::Step);
    }

    let hi = perturb(x, h).map_err(|_| Error::Step)?;
    let lo = perturb(x, -h).map_err(|_| Error::Step)?;
    let mid = f(x).map_err(Error::Evaluation)?;

    central_from_points(f, x, mid, lo, hi)
}

/// Centered derivative reusing a caller-supplied value `fx = f(x)` to skip one evaluation.
///
/// # Errors
/// Returns an error on an invalid step, nonfinite sample or out-of-range result.
pub fn central_with_value<F: Float>(
    mut f: impl FnMut(F) -> F,
    x: F,
    fx: F,
    h: F,
) -> Result<F, Error> {
    try_central_with_value(|t| Ok(f(t)), x, fx, h)
}

/// Centered derivative of a fallible callback reusing `fx = f(x)`.
///
/// # Errors
/// Propagates callback failures and rejects invalid steps or out-of-range results.
pub fn try_central_with_value<F: Float, E>(
    f: impl FnMut(F) -> Result<F, E>,
    x: F,
    fx: F,
    h: F,
) -> Result<F, Error<E>> {
    if !h.is_finite() || h <= F::ZERO {
        return Err(Error::Step);
    }

    let hi = perturb(x, h).map_err(|_| Error::Step)?;
    let lo = perturb(x, -h).map_err(|_| Error::Step)?;

    central_from_points(f, x, fx, lo, hi)
}

fn central_from_points<F: Float, E>(
    mut f: impl FnMut(F) -> Result<F, E>,
    x: F,
    mid: F,
    lo: F,
    hi: F,
) -> Result<F, Error<E>> {
    if !mid.is_finite() {
        return Err(Error::Range);
    }

    let flo = f(lo).map_err(Error::Evaluation)?;
    let fhi = f(hi).map_err(Error::Evaluation)?;
    let a = Scaled::from(x) - Scaled::from(lo);
    let b = Scaled::from(hi) - Scaled::from(x);

    checked(three_point_scaled(
        secant_scaled(flo, mid, a),
        secant_scaled(mid, fhi, b),
        a,
        b,
    ))
}

/// Derivatives at strictly increasing knots, with one-sided endpoints.
///
/// # Errors
/// Rejects invalid lengths, non-increasing knots and nonfinite or unrepresentable results.
#[cfg(feature = "alloc")]
pub fn sampled<F: Float>(x: &[F], y: &[F]) -> Result<Vec<F>, Error> {
    if x.len() < 2 || x.len() != y.len() {
        return Err(Error::Shape);
    }

    let mut slopes = Vec::with_capacity(x.len());
    let mut previous = None;

    for (xx, yy) in x.windows(2).zip(y.windows(2)) {
        let h = xx[1] - xx[0];

        if !h.is_finite() || h <= F::ZERO {
            return Err(Error::Step);
        }

        let d = secant(yy[0], yy[1], h);
        let slope = match previous {
            Some((width, prior)) => three_point(prior, d, width, h),
            None => d,
        };

        slopes.push(checked(slope)?);
        previous = Some((h, d));
    }

    let (_, last) = previous.ok_or(Error::Shape)?;
    slopes.push(checked(last)?);

    Ok(slopes)
}

fn prepare_direction<F: Float, E>(
    x: &[F],
    direction: &[F],
    step: F,
    plus: &mut [F],
    minus: &mut [F],
) -> Result<(Scaled<F>, Scaled<F>), Error<E>> {
    if x.len() != direction.len() {
        return Err(Error::Shape);
    }

    if !step.is_finite()
        || step <= F::ZERO
        || !direction.iter().all(|d| d.is_finite())
        || direction.iter().all(|&d| d == F::ZERO)
    {
        return Err(Error::Step);
    }

    plus.copy_from_slice(x);
    minus.copy_from_slice(x);

    let mut norm_sq = Scaled::from(F::ZERO);
    let mut dot_plus = Scaled::from(F::ZERO);
    let mut dot_minus = Scaled::from(F::ZERO);
    let mut nonzero = 0usize;
    let mut single = (
        Scaled::from(F::ZERO),
        Scaled::from(F::ZERO),
        Scaled::from(F::ZERO),
    );

    for i in 0..x.len() {
        if !x[i].is_finite() {
            return Err(Error::Range);
        }

        if direction[i] != F::ZERO {
            let offset = (Scaled::from(direction[i]) * Scaled::from(step)).rounded();
            plus[i] = perturb(x[i], offset).map_err(|_| Error::Step)?;
            minus[i] = perturb(x[i], -offset).map_err(|_| Error::Step)?;

            let d = Scaled::from(direction[i]);
            let dp = Scaled::from(plus[i]) - Scaled::from(x[i]);
            let dm = Scaled::from(x[i]) - Scaled::from(minus[i]);

            nonzero += 1;

            if nonzero == 1 {
                single = (d, dm, dp);
            }

            norm_sq += d * d;
            dot_plus += dp * d;
            dot_minus += dm * d;
        }
    }

    if nonzero == 1 {
        Ok((single.1 / single.0, single.2 / single.0))
    } else {
        Ok((dot_minus / norm_sq, dot_plus / norm_sq))
    }
}

/// Central directional derivative of a vector callback along `direction`,
/// using the actual representable left and right displacements.
///
/// # Errors
/// Rejects nonfinite, zero or unresolvable directions and invalid results.
pub fn directional<F: Float, const N: usize, const M: usize>(
    mut f: impl FnMut([F; N]) -> [F; M],
    x: [F; N],
    direction: [F; N],
    step: F,
) -> Result<[F; M], Error> {
    try_directional(|v| Ok(f(v)), x, direction, step)
}

/// Central directional derivative of a fallible vector callback along `direction`.
///
/// # Errors
/// Propagates callback failures and rejects nonfinite, zero or unresolvable directions.
pub fn try_directional<F: Float, E, const N: usize, const M: usize>(
    mut f: impl FnMut([F; N]) -> Result<[F; M], E>,
    x: [F; N],
    direction: [F; N],
    step: F,
) -> Result<[F; M], Error<E>> {
    let mut plus = x;
    let mut minus = x;
    let (t_minus, t_plus) = prepare_direction(&x, &direction, step, &mut plus, &mut minus)?;

    let mid = f(x).map_err(Error::Evaluation)?;
    let lo = f(minus).map_err(Error::Evaluation)?;
    let mut hi = f(plus).map_err(Error::Evaluation)?;

    for i in 0..M {
        let left = secant_scaled(lo[i], mid[i], t_minus);
        let right = secant_scaled(mid[i], hi[i], t_plus);
        hi[i] = checked(three_point_scaled(left, right, t_minus, t_plus))?;
    }

    Ok(hi)
}

/// Runtime-sized central directional derivative writing into `out`.
///
/// # Errors
/// Rejects mismatched slice lengths, invalid steps/directions, and out-of-range results.
#[cfg(feature = "alloc")]
pub fn directional_into<F: Float>(
    mut f: impl FnMut(&[F], &mut [F]),
    x: &[F],
    direction: &[F],
    step: F,
    out: &mut [F],
) -> Result<(), Error> {
    try_directional_into(
        |input, output| {
            f(input, output);
            Ok(())
        },
        x,
        direction,
        step,
        out,
    )
}

/// Runtime-sized central directional derivative of a fallible callback writing into `out`.
///
/// `out` is only modified if every component succeeds.
///
/// # Errors
/// Propagates callback failures and rejects mismatched lengths, invalid steps, or nonfinite outputs.
#[cfg(feature = "alloc")]
pub fn try_directional_into<F: Float, E>(
    mut f: impl FnMut(&[F], &mut [F]) -> Result<(), E>,
    x: &[F],
    direction: &[F],
    step: F,
    out: &mut [F],
) -> Result<(), Error<E>> {
    let mut plus = vec![F::ZERO; x.len()];
    let mut minus = vec![F::ZERO; x.len()];
    let (t_minus, t_plus) = prepare_direction(x, direction, step, &mut plus, &mut minus)?;

    let m = out.len();
    let mut mid = vec![F::ZERO; m];
    let mut lo = vec![F::ZERO; m];
    let mut hi = vec![F::ZERO; m];

    f(x, &mut mid).map_err(Error::Evaluation)?;
    f(&minus, &mut lo).map_err(Error::Evaluation)?;
    f(&plus, &mut hi).map_err(Error::Evaluation)?;

    for i in 0..m {
        let left = secant_scaled(lo[i], mid[i], t_minus);
        let right = secant_scaled(mid[i], hi[i], t_plus);
        hi[i] = checked(three_point_scaled(left, right, t_minus, t_plus))?;
    }

    out.copy_from_slice(&hi);
    Ok(())
}

/// Dense Jacobian in output-row, input-column order. Evaluates `f` once
/// at the center and twice per input coordinate.
///
/// # Errors
/// Rejects unresolved offsets and nonfinite samples or derivatives.
pub fn jacobian<F: Float, const N: usize, const M: usize>(
    mut f: impl FnMut([F; N]) -> [F; M],
    x: [F; N],
    steps: [F; N],
) -> Result<[[F; N]; M], Error> {
    try_jacobian(|v| Ok(f(v)), x, steps)
}

/// Dense Jacobian of a fallible callback in output-row, input-column order.
///
/// # Errors
/// Propagates callback failures and rejects unresolved offsets or nonfinite derivatives.
pub fn try_jacobian<F: Float, E, const N: usize, const M: usize>(
    mut f: impl FnMut([F; N]) -> Result<[F; M], E>,
    x: [F; N],
    steps: [F; N],
) -> Result<[[F; N]; M], Error<E>> {
    let mut bounds = [(F::ZERO, F::ZERO); N];

    for j in 0..N {
        if !steps[j].is_finite() || steps[j] <= F::ZERO {
            return Err(Error::Step);
        }

        let lo = perturb(x[j], -steps[j]).map_err(|_| Error::Step)?;
        let hi = perturb(x[j], steps[j]).map_err(|_| Error::Step)?;
        bounds[j] = (lo, hi);
    }

    let center = f(x).map_err(Error::Evaluation)?;
    let mut rows = [[F::ZERO; N]; M];

    for j in 0..N {
        let mut lo = x;
        let mut hi = x;
        lo[j] = bounds[j].0;
        hi[j] = bounds[j].1;

        let a = Scaled::from(x[j]) - Scaled::from(lo[j]);
        let b = Scaled::from(hi[j]) - Scaled::from(x[j]);
        let left = f(lo).map_err(Error::Evaluation)?;
        let right = f(hi).map_err(Error::Evaluation)?;

        for i in 0..M {
            rows[i][j] = checked(three_point_scaled(
                secant_scaled(left[i], center[i], a),
                secant_scaled(center[i], right[i], b),
                a,
                b,
            ))?;
        }
    }

    Ok(rows)
}

/// Runtime-sized dense Jacobian writing into `out` (`nrows = outputs`, `ncols = inputs`).
///
/// # Errors
/// Rejects shape mismatches, unresolved offsets, and nonfinite derivatives.
#[cfg(feature = "alloc")]
pub fn jacobian_into<F: Float>(
    mut f: impl FnMut(&[F], &mut [F]),
    x: &[F],
    steps: &[F],
    out: MatrixViewMut<'_, F>,
) -> Result<(), Error> {
    try_jacobian_into(
        |input, output| {
            f(input, output);
            Ok(())
        },
        x,
        steps,
        out,
    )
}

/// Runtime-sized dense Jacobian of a fallible callback writing into `out`.
///
/// `out` is only modified after all columns have been validated.
///
/// # Errors
/// Propagates callback failures and rejects shape mismatches, unresolved offsets, or nonfinite outputs.
#[cfg(feature = "alloc")]
pub fn try_jacobian_into<F: Float, E>(
    mut f: impl FnMut(&[F], &mut [F]) -> Result<(), E>,
    x: &[F],
    steps: &[F],
    mut out: MatrixViewMut<'_, F>,
) -> Result<(), Error<E>> {
    let n = x.len();
    let m = out.nrows();

    if steps.len() != n || out.ncols() != n {
        return Err(Error::Shape);
    }

    let mut bounds = Vec::with_capacity(n);

    for j in 0..n {
        if !steps[j].is_finite() || steps[j] <= F::ZERO {
            return Err(Error::Step);
        }

        let lo = perturb(x[j], -steps[j]).map_err(|_| Error::Step)?;
        let hi = perturb(x[j], steps[j]).map_err(|_| Error::Step)?;
        bounds.push((lo, hi));
    }

    let mut center = vec![F::ZERO; m];
    f(x, &mut center).map_err(Error::Evaluation)?;

    let mut work = x.to_vec();
    let mut left = vec![F::ZERO; m];
    let mut right = vec![F::ZERO; m];
    let mut entries = vec![F::ZERO; m * n];

    for (j, &(lo_j, hi_j)) in bounds.iter().enumerate() {
        work[j] = lo_j;
        f(&work, &mut left).map_err(Error::Evaluation)?;

        work[j] = hi_j;
        f(&work, &mut right).map_err(Error::Evaluation)?;

        work[j] = x[j];

        let a = Scaled::from(x[j]) - Scaled::from(lo_j);
        let b = Scaled::from(hi_j) - Scaled::from(x[j]);

        for i in 0..m {
            entries[i * n + j] = checked(three_point_scaled(
                secant_scaled(left[i], center[i], a),
                secant_scaled(center[i], right[i], b),
                a,
                b,
            ))?;
        }
    }

    for i in 0..m {
        for j in 0..n {
            out[(i, j)] = entries[i * n + j];
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stencils_respect_spacing_and_range() {
        assert_eq!(sampled(&[0., 1., 3.], &[0., 1., 9.]).unwrap(), [1., 2., 4.]);
        assert_eq!(
            sampled(&[0.0_f32, 1.0, 3.0], &[0.0, 1.0, 9.0]).unwrap(),
            [1.0_f32, 2.0, 4.0]
        );
        assert_eq!(central(|x| x, 0., f64::MAX).unwrap(), 1.);
        assert_eq!(forward(|x| x, 1., 1e-30), Err(Error::Step));
        assert_eq!(secant(-f64::MAX, f64::MAX, 2.).rounded(), f64::MAX);
        assert_eq!(central(|_| f64::NAN, 1., 0.1), Err(Error::Range));

        let f = |[x, y]: [f64; 2]| [x * y, x + y];

        assert_eq!(
            jacobian(f, [2., 3.], [0.125; 2]).unwrap(),
            [[3., 2.], [1., 1.]]
        );
        assert_eq!(
            directional(f, [2., 3.], [1., -1.], 0.125).unwrap(),
            [1., 0.]
        );
    }

    #[test]
    fn directional_uses_actual_displacements_and_validates_direction() {
        // Near a binade boundary (x = 1.0), +1.5e-16 and -1.5e-16 round to
        // different spacings (2^-52 vs 2^-53).
        assert_eq!(
            directional(|[x]| [x], [1.0], [1.0], 1.5e-16).unwrap(),
            [1.0]
        );
        assert_eq!(
            directional(|[x]| [x], [1.0], [-2.0], 1.5e-16).unwrap(),
            [-2.0]
        );

        // Three-point weighting eliminates first-order bias on quadratics with
        // asymmetric representable displacements.
        assert_eq!(
            directional(
                |[x]: [f64; 1]| [1e16 * (x - 1.0).powi(2)],
                [1.0],
                [1.0],
                1.5e-16
            )
            .unwrap(),
            [0.0]
        );

        // Multi-component binade boundary.
        assert_eq!(
            directional(|[x, y]| [x - y, x + y], [1.0, 1.0], [1.0, -1.0], 1.5e-16).unwrap(),
            [2.0, 0.0]
        );

        // Large direction magnitudes must not overflow norm_sq.
        assert_eq!(
            directional(|[x, y]| [x - y], [0.0, 0.0], [1e200, -1e200], 1e-200).unwrap(),
            [2e200]
        );

        // Non-finite directions are rejected as Step errors even if x is non-finite.
        assert_eq!(
            directional(|[x]| [x], [f64::NAN], [f64::NAN], 0.1),
            Err(Error::Step)
        );
        assert_eq!(
            directional(|[x]| [x], [1.0], [f64::INFINITY], 0.1),
            Err(Error::Step)
        );
        assert_eq!(
            directional(|[x]| [x], [f64::NAN], [1.0], 0.1),
            Err(Error::Range)
        );
    }

    #[test]
    fn generic_fallible_auto_step_and_slice_view_apis() {
        // Auto step sizes scale appropriately in f32 and f64.
        let hf64 = optimal_step_forward(10.0_f64, 1.0);
        let hc32 = optimal_step_central(0.0_f32, 0.0);

        assert!((hf64 - 10.0 * f64::EPSILON.sqrt()).abs() <= 1e-20);
        assert_eq!(hc32, f32::EPSILON.cbrt());
        assert!(optimal_step_forward(f64::NAN, 1.0).is_nan());

        // central_with_value skips evaluating f at x.
        let mut calls = 0usize;
        let slope = central_with_value(
            |x: f32| {
                calls += 1;
                assert_ne!(x, 3.0);
                x * x
            },
            3.0_f32,
            9.0,
            optimal_step_central(3.0_f32, 1.0),
        )
        .unwrap();

        assert_eq!(calls, 2);
        assert!((slope - 6.0).abs() < 1e-4);

        // Fallible callbacks propagate errors without masking them.
        assert_eq!(
            try_forward(|x: f64| if x > 1.0 { Err("oob") } else { Ok(x) }, 1.0, 0.1),
            Err(Error::Evaluation("oob"))
        );
        assert_eq!(
            try_central(|_: f64| Err::<f64, _>("fail"), 1.0, 0.1),
            Err(Error::Evaluation("fail"))
        );

        // Slice directional_into and MatrixViewMut jacobian_into work with runtime sizes.
        let mut dir_out = [0.0_f64; 2];

        directional_into(
            |v, out| {
                out[0] = v[0] * v[1];
                out[1] = v[0] + v[1];
            },
            &[2.0, 3.0],
            &[1.0, -1.0],
            0.125,
            &mut dir_out,
        )
        .unwrap();

        assert_eq!(dir_out, [1.0, 0.0]);

        let mut jac_buf = [0.0_f32; 6];
        let jac_view = MatrixViewMut::from_col_major(&mut jac_buf, 2, 3).unwrap();

        jacobian_into(
            |v, out| {
                out[0] = v[0] * v[1] + v[2];
                out[1] = v[0] - 2.0 * v[1] + 3.0 * v[2];
            },
            &[2.0_f32, 3.0, 4.0],
            &[0.125; 3],
            jac_view,
        )
        .unwrap();

        let view = broomstick_views::MatrixView::from_col_major(&jac_buf, 2, 3).unwrap();

        assert_eq!(
            [
                [view[(0, 0)], view[(0, 1)], view[(0, 2)]],
                [view[(1, 0)], view[(1, 1)], view[(1, 2)]],
            ],
            [[3.0, 2.0, 1.0], [1.0, -2.0, 3.0]]
        );

        // Failed try_jacobian_into leaves destination untouched.
        let mut untouched = [-99.0_f64; 4];
        let view_mut = MatrixViewMut::from_row_major(&mut untouched, 2, 2).unwrap();

        let err = try_jacobian_into(
            |v, out| {
                if v[1] > 3.0 {
                    return Err("boom");
                }

                out[0] = v[0];
                out[1] = v[1];
                Ok(())
            },
            &[2.0, 3.0],
            &[0.125, 0.125],
            view_mut,
        );

        assert_eq!(err, Err(Error::Evaluation("boom")));
        assert_eq!(untouched, [-99.0; 4]);
    }
}
