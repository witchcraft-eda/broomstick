//! Certified continuous-box global optimization (`certified_global_min`,
//! `certified_global_max`, `certified_global_extrema`, `certified_global_min_krawczyk`)
//! combining [`MultiTaylorModel`] tight range enclosures, Taylor-model smear split
//! selection, Baumann/Hansen 1D quadratic domain reduction, fast `eval_point`
//! incumbent pre-filtering, strict monotonicity face-pruning, 1×1 & 2×2 Hessian
//! principal-minor non-convexity rejection, and reduced-dimension Hansen–Sengupta
//! Krawczyk stationary-point contraction.
//!
//! Guarantees that **zero** global minimizers or maximizers can ever be missed
//! anywhere in a continuous $D$-dimensional parameter box $\mathbf{B} \subset \mathbb{R}^D$
//! ($D \in 1..=6$).
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

mod pruning;
#[cfg(test)]
mod tests;

use alloc::collections::BinaryHeap;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::multi_taylor::SeparableQuadratic;
use crate::{EnclosureError, Interval, MultiTaylorModel};

use pruning::{PruneOutcome, box_midpoint, krawczyk_stationary_prune, quadratic_domain_reduce};

/// Configuration for certified branch-and-bound global optimization.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GlobalOptOptions {
    /// Target width of the certified global optimum enclosure
    /// $\overline{f^*} - \underline{f^*} \le \text{value\_tol}$ (default `1e-8`).
    pub value_tol: f64,
    /// Minimum box width below which a box is no longer bisected (default `1e-8`).
    pub box_tol: f64,
    /// Maximum number of box evaluations before terminating with a still-certified
    /// enclosure (default `25_000`).
    pub max_boxes: usize,
}

impl Default for GlobalOptOptions {
    fn default() -> Self {
        Self {
            value_tol: 1e-8,
            box_tol: 1e-8,
            max_boxes: 25_000,
        }
    }
}

impl GlobalOptOptions {
    /// Override value and box tolerances.
    #[must_use]
    pub const fn with_tolerances(mut self, value_tol: f64, box_tol: f64) -> Self {
        self.value_tol = value_tol;
        self.box_tol = box_tol;
        self
    }

    /// Override maximum box evaluations.
    #[must_use]
    pub const fn with_max_boxes(mut self, max_boxes: usize) -> Self {
        self.max_boxes = max_boxes;
        self
    }

    fn validate(&self) -> Result<(), EnclosureError> {
        if !self.value_tol.is_finite()
            || self.value_tol < 0.0
            || !self.box_tol.is_finite()
            || self.box_tol < 0.0
            || self.max_boxes == 0
        {
            return Err(EnclosureError::OutsideDomain);
        }

        Ok(())
    }
}

/// Certified continuous global minimum (or maximum) over a $D$-dimensional box.
#[derive(Clone, Debug, PartialEq)]
pub struct GlobalOptimum<const D: usize> {
    /// Mathematically guaranteed enclosure $[\underline{f^*}, \overline{f^*}]$
    /// containing the exact continuous global optimum $f^*$.
    pub value_enclosure: Interval<f64>,
    /// Feasible witness point $\hat{\mathbf{x}} \in \mathbf{B}$ attaining the
    /// certified incumbent bound.
    pub witness_point: [f64; D],
    /// Exhaustive list of remaining candidate sub-boxes guaranteed to contain
    /// **every** global optimizer $\mathbf{x}^* \in \mathbf{B}$.
    pub optimizer_boxes: Vec<[Interval<f64>; D]>,
    /// Total number of sub-boxes evaluated.
    pub boxes_evaluated: usize,
    /// Whether `value_tol` or `box_tol` termination was reached before exhausting `max_boxes`.
    pub converged: bool,
}

/// Certified simultaneous continuous global minimum and maximum over a $D$-dimensional box.
#[derive(Clone, Debug, PartialEq)]
pub struct GlobalExtrema<const D: usize> {
    /// Certified continuous global minimum over $\mathbf{B}$.
    pub min: GlobalOptimum<D>,
    /// Certified continuous global maximum over $\mathbf{B}$.
    pub max: GlobalOptimum<D>,
    /// Certified global range $[\underline{f_{\min}}, \overline{f_{\max}}]$ over $\mathbf{B}$.
    pub range: Interval<f64>,
}

/// Priority-queue node ordered so the box with the **lowest** lower bound is popped first.
#[derive(Clone, Debug)]
struct QueueItem<const D: usize> {
    lower_bound: f64,
    width: f64,
    split_axis: usize,
    bounds: [Interval<f64>; D],
}

impl<const D: usize> PartialEq for QueueItem<D> {
    fn eq(&self, other: &Self) -> bool {
        self.lower_bound.to_bits() == other.lower_bound.to_bits()
            && self.width.to_bits() == other.width.to_bits()
    }
}

impl<const D: usize> Eq for QueueItem<D> {}

impl<const D: usize> PartialOrd for QueueItem<D> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<const D: usize> Ord for QueueItem<D> {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by lower_bound, breaking ties by larger width first.
        other
            .lower_bound
            .total_cmp(&self.lower_bound)
            .then_with(|| self.width.total_cmp(&other.width))
    }
}

fn validate_box<const D: usize>(domain: &[Interval<f64>; D]) -> Result<(), EnclosureError> {
    if D == 0 {
        return Err(EnclosureError::OutsideDomain);
    }

    for iv in domain {
        if iv.is_empty() {
            return Err(EnclosureError::Empty);
        }

        if !iv.is_bounded() {
            return Err(EnclosureError::OutsideDomain);
        }
    }

    Ok(())
}

fn box_max_width_and_axis<const D: usize>(b: &[Interval<f64>; D]) -> (f64, usize) {
    let mut best_w = 0.0_f64;
    let mut best_axis = 0_usize;

    for (axis, iv) in b.iter().enumerate() {
        let w = iv.width().unwrap_or(0.0);

        if w > best_w {
            best_w = w;
            best_axis = axis;
        }
    }

    (best_w, best_axis)
}

/// Choose the bisection axis maximizing Taylor-model smear `|c_{e_j}| + |c_{2 e_j}|`,
/// falling back to the widest bisectable axis when smear is zero or equal.
fn choose_smear_split_axis<const D: usize, const ORD: usize>(
    b: &[Interval<f64>; D],
    parts: Option<&SeparableQuadratic<f64, D>>,
) -> usize {
    let (_, widest_axis) = box_max_width_and_axis(b);

    let Some(parts) = parts else {
        return widest_axis;
    };

    if ORD == 0 {
        return widest_axis;
    }

    let mut best_axis = widest_axis;
    let mut best_smear = -1.0_f64;
    let mut best_width = -1.0_f64;

    for axis in 0..D {
        if b[axis].bisect().is_none() {
            continue;
        }

        let w = b[axis].width().unwrap_or(0.0);
        let c1 = parts.c1[axis].abs();
        let c2 = if ORD >= 2 { parts.c2[axis].abs() } else { 0.0 };
        let smear = c1 + c2;

        if smear.is_finite() && (smear > best_smear || (smear == best_smear && w > best_width)) {
            best_smear = smear;
            best_width = w;
            best_axis = axis;
        }
    }

    if best_smear > 0.0 {
        best_axis
    } else {
        widest_axis
    }
}

/// Evaluate `f_tm` at an exact singleton point `pt` using constant-TM point intervals
/// (hitting `MultiTaylorModel`'s $O(1)$ constant fast path) for a certified point enclosure.
fn eval_point_tm<const D: usize, const ORD: usize, F>(
    pt: &[f64; D],
    f_tm: &mut F,
) -> Result<Interval<f64>, EnclosureError>
where
    F: FnMut(
        &[MultiTaylorModel<f64, D, ORD>; D],
    ) -> Result<MultiTaylorModel<f64, D, ORD>, EnclosureError>,
{
    let mut vars: Vec<MultiTaylorModel<f64, D, ORD>> = Vec::with_capacity(D);

    for &coord in pt {
        vars.push(MultiTaylorModel::from_interval(Interval::point(coord)?));
    }

    let vars_arr: [MultiTaylorModel<f64, D, ORD>; D] =
        vars.try_into().map_err(|_| EnclosureError::OutsideDomain)?;
    let tm = f_tm(&vars_arr)?;

    Ok(tm.enclosure())
}

/// Extract a fast candidate minimizer `(t_star, x_star)` inside `b` from the diagonal
/// linear+quadratic coefficients of `parts` to tighten the certified upper incumbent early.
fn candidate_from_parts<const D: usize, const ORD: usize>(
    b: &[Interval<f64>; D],
    parts: &SeparableQuadratic<f64, D>,
) -> Option<([f64; D], [f64; D])> {
    if ORD < 1 {
        return None;
    }

    let mut t_star = [0.0_f64; D];
    let mut x_star = [0.0_f64; D];

    for axis in 0..D {
        let (lo, hi) = b[axis].bounds()?;
        let mid = b[axis].midpoint()?;
        let rad = 0.5 * (hi - lo);

        if rad <= 0.0 {
            t_star[axis] = 0.0;
            x_star[axis] = mid;
            continue;
        }

        let c1 = parts.c1[axis];

        let t_ax = if ORD >= 2 {
            let c2 = parts.c2[axis];

            if c2 > 1e-14 {
                (-c1 / (2.0 * c2)).clamp(-1.0, 1.0)
            } else if c1 > 0.0 {
                -1.0
            } else if c1 < 0.0 {
                1.0
            } else {
                0.0
            }
        } else if c1 > 0.0 {
            -1.0
        } else if c1 < 0.0 {
            1.0
        } else {
            0.0
        };

        t_star[axis] = t_ax;
        x_star[axis] = (mid + rad * t_ax).clamp(lo, hi);
    }

    Some((t_star, x_star))
}

/// Core certified branch-and-bound global minimizer using `MultiTaylorModel`
/// range enclosures, smear-guided bisection, Baumann/Hansen 1D quadratic domain
/// reduction, and optional interval gradient / Hessian Hansen–Sengupta Krawczyk pruning.
#[allow(clippy::too_many_arguments)]
fn branch_and_bound_min<const D: usize, const ORD: usize, F, P>(
    domain: [Interval<f64>; D],
    options: GlobalOptOptions,
    f_tm: &mut F,
    mut prune_box: P,
) -> Result<GlobalOptimum<D>, EnclosureError>
where
    F: FnMut(
        &[MultiTaylorModel<f64, D, ORD>; D],
    ) -> Result<MultiTaylorModel<f64, D, ORD>, EnclosureError>,
    P: FnMut(&[Interval<f64>; D], [Interval<f64>; D]) -> PruneOutcome<D>,
{
    validate_box(&domain)?;
    options.validate()?;

    let mut best_upper = f64::INFINITY;
    let mut witness_point = box_midpoint(&domain).ok_or(EnclosureError::OutsideDomain)?;
    let mut boxes_evaluated = 0_usize;

    let update_incumbent = |pt: [f64; D], f_tm: &mut F, best_u: &mut f64, wit: &mut [f64; D]| {
        if let Ok(iv) = eval_point_tm(&pt, f_tm)
            && let Some(hi) = iv.upper()
            && hi.is_finite()
            && hi < *best_u
        {
            *best_u = hi;
            *wit = pt;
        }
    };

    // Seed incumbent with root midpoint so pruning starts immediately.
    update_incumbent(witness_point, f_tm, &mut best_upper, &mut witness_point);

    let mut heap: BinaryHeap<QueueItem<D>> = BinaryHeap::new();
    let mut finished: Vec<QueueItem<D>> = Vec::new();
    let mut min_finished_lb = f64::INFINITY;

    let push_finished = |finished: &mut Vec<QueueItem<D>>, min_lb: &mut f64, item: QueueItem<D>| {
        *min_lb = (*min_lb).min(item.lower_bound);
        finished.push(item);
    };

    // Evaluate root box (single O(T) pass yields both enclosure and separable quadratic parts).
    let root_vars = MultiTaylorModel::<f64, D, ORD>::variables(domain)?;
    let root_tm = f_tm(&root_vars)?;
    let root_parts = root_tm.separable_quadratic_parts();
    let root_enc = root_parts
        .as_ref()
        .map_or_else(|| root_tm.enclosure(), |p| p.enclosure);
    boxes_evaluated += 1;

    if let Some(parts) = root_parts.as_ref()
        && let Some((t_star, x_star)) = candidate_from_parts::<D, ORD>(&domain, parts)
    {
        // Fast O(T) pre-filter via zero-alloc `tm.eval_point(t_star)` before invoking `eval_point_tm`.
        let promising = root_tm
            .eval_point(t_star)
            .ok()
            .and_then(Interval::lower)
            .is_none_or(|lo| lo < best_upper);

        if promising {
            update_incumbent(x_star, f_tm, &mut best_upper, &mut witness_point);
        }
    }

    let root_lb = root_enc.lower().ok_or(EnclosureError::Empty)?;
    let root_reduced = match root_parts.as_ref() {
        Some(parts) => quadratic_domain_reduce::<D, ORD>(&domain, parts, best_upper),
        None => Some(domain),
    };

    if let Some(root_box) = root_reduced {
        let (root_w, _) = box_max_width_and_axis(&root_box);
        let root_axis = choose_smear_split_axis::<D, ORD>(&root_box, root_parts.as_ref());

        heap.push(QueueItem {
            lower_bound: root_lb,
            width: root_w,
            split_axis: root_axis,
            bounds: root_box,
        });
    }

    let mut pending_children: Vec<[Interval<f64>; D]> = Vec::new();

    while let Some(item) = heap.pop() {
        // Cutoff test: discard any box strictly above certified incumbent.
        if item.lower_bound > best_upper {
            continue;
        }

        // O(1) incremental global lower bound check before splitting further.
        let global_lb = min_finished_lb.min(item.lower_bound);

        if best_upper - global_lb <= options.value_tol {
            push_finished(&mut finished, &mut min_finished_lb, item);
            break;
        }

        if item.width <= options.box_tol || boxes_evaluated >= options.max_boxes {
            push_finished(&mut finished, &mut min_finished_lb, item);
            continue;
        }

        // Bisect along Taylor-model smear axis (falling back to widest bisectable axis).
        let split_axis = if item.bounds[item.split_axis].bisect().is_some() {
            item.split_axis
        } else {
            box_max_width_and_axis(&item.bounds).1
        };

        let Some((lo_half, hi_half)) = item.bounds[split_axis].bisect() else {
            push_finished(&mut finished, &mut min_finished_lb, item);
            continue;
        };

        let mut left = item.bounds;
        left[split_axis] = lo_half;
        let mut right = item.bounds;
        right[split_axis] = hi_half;

        for child_raw in [left, right] {
            if boxes_evaluated >= options.max_boxes {
                let (w, axis) = box_max_width_and_axis(&child_raw);
                push_finished(
                    &mut finished,
                    &mut min_finished_lb,
                    QueueItem {
                        lower_bound: item.lower_bound,
                        width: w,
                        split_axis: axis,
                        bounds: child_raw,
                    },
                );
                continue;
            }

            pending_children.clear();

            match prune_box(&domain, child_raw) {
                PruneOutcome::Empty => continue,
                PruneOutcome::One(b) => pending_children.push(b),
                PruneOutcome::Many(bs) => pending_children.extend(bs),
            }

            for child in pending_children.drain(..) {
                if boxes_evaluated >= options.max_boxes {
                    let (w, axis) = box_max_width_and_axis(&child);
                    push_finished(
                        &mut finished,
                        &mut min_finished_lb,
                        QueueItem {
                            lower_bound: item.lower_bound,
                            width: w,
                            split_axis: axis,
                            bounds: child,
                        },
                    );
                    continue;
                }

                let vars = MultiTaylorModel::<f64, D, ORD>::variables(child)?;
                let tm = f_tm(&vars)?;
                let parts = tm.separable_quadratic_parts();
                let enc = parts
                    .as_ref()
                    .map_or_else(|| tm.enclosure(), |p| p.enclosure);
                boxes_evaluated += 1;

                let Some(lb) = enc.lower() else {
                    continue;
                };

                // Certified midpoint incumbent directly from Taylor Model constant + remainder,
                // plus fast O(T) pre-filtered candidate evaluation when promising.
                if let Some(mid) = box_midpoint(&child) {
                    let mid_encl = Interval::point(tm.coeffs()[0])
                        .map(|c0| c0 + tm.remainder())
                        .unwrap_or(enc);

                    if let Some(mid_hi) = mid_encl.upper()
                        && mid_hi.is_finite()
                        && mid_hi < best_upper
                    {
                        best_upper = mid_hi;
                        witness_point = mid;
                    }

                    if lb <= best_upper
                        && let Some(parts_ref) = parts.as_ref()
                        && let Some((t_star, x_star)) =
                            candidate_from_parts::<D, ORD>(&child, parts_ref)
                    {
                        let promising = tm
                            .eval_point(t_star)
                            .ok()
                            .and_then(Interval::lower)
                            .is_none_or(|lo| lo < best_upper);

                        if promising {
                            update_incumbent(x_star, f_tm, &mut best_upper, &mut witness_point);
                        }
                    }
                }

                if lb > best_upper {
                    continue;
                }

                // Baumann/Hansen 1D quadratic domain reduction on the Taylor Model polynomial.
                let reduced = match parts.as_ref() {
                    Some(parts_ref) => {
                        quadratic_domain_reduce::<D, ORD>(&child, parts_ref, best_upper)
                    }
                    None => Some(child),
                };

                let Some(child_reduced) = reduced else {
                    continue;
                };

                let (w, _) = box_max_width_and_axis(&child_reduced);
                let next_axis = choose_smear_split_axis::<D, ORD>(&child_reduced, parts.as_ref());

                if w <= options.box_tol {
                    push_finished(
                        &mut finished,
                        &mut min_finished_lb,
                        QueueItem {
                            lower_bound: lb,
                            width: w,
                            split_axis: next_axis,
                            bounds: child_reduced,
                        },
                    );
                } else {
                    heap.push(QueueItem {
                        lower_bound: lb,
                        width: w,
                        split_axis: next_axis,
                        bounds: child_reduced,
                    });
                }
            }
        }
    }

    // Drain any remaining heap items still at or below best_upper to preserve completeness.
    while let Some(item) = heap.pop() {
        if item.lower_bound <= best_upper {
            finished.push(item);
        }
    }

    finished.retain(|item| item.lower_bound <= best_upper);

    let global_lower = finished
        .iter()
        .map(|item| item.lower_bound)
        .fold(best_upper, f64::min);

    let value_enclosure = Interval::from_bounds(global_lower, best_upper)?;
    let all_small = finished.iter().all(|item| item.width <= options.box_tol);
    let converged = (best_upper - global_lower) <= options.value_tol || all_small;

    let optimizer_boxes: Vec<[Interval<f64>; D]> =
        finished.into_iter().map(|item| item.bounds).collect();

    Ok(GlobalOptimum {
        value_enclosure,
        witness_point,
        optimizer_boxes,
        boxes_evaluated,
        converged,
    })
}

/// Certify the exact continuous global minimum $\min_{\mathbf{x} \in \mathbf{B}} f(\mathbf{x})$
/// over a $D$-dimensional box `domain` using [`MultiTaylorModel`] branch-and-bound.
///
/// Guarantees that the exact continuous minimum lies inside
/// `result.value_enclosure` and every global minimizer lies inside the union
/// of `result.optimizer_boxes` (`0` missed global minima).
///
/// # Errors
///
/// Rejects `D == 0`, empty/unbounded boxes, invalid options, or evaluator domain errors.
pub fn certified_global_min<const D: usize, const ORD: usize, F>(
    domain: [Interval<f64>; D],
    options: GlobalOptOptions,
    mut f_tm: F,
) -> Result<GlobalOptimum<D>, EnclosureError>
where
    F: FnMut(
        &[MultiTaylorModel<f64, D, ORD>; D],
    ) -> Result<MultiTaylorModel<f64, D, ORD>, EnclosureError>,
{
    branch_and_bound_min(domain, options, &mut f_tm, |_, b| PruneOutcome::One(b))
}

/// Certify the exact continuous global maximum $\max_{\mathbf{x} \in \mathbf{B}} f(\mathbf{x})$
/// over a $D$-dimensional box `domain` using [`MultiTaylorModel`] branch-and-bound.
///
/// # Errors
///
/// Rejects `D == 0`, empty/unbounded boxes, invalid options, or evaluator domain errors.
pub fn certified_global_max<const D: usize, const ORD: usize, F>(
    domain: [Interval<f64>; D],
    options: GlobalOptOptions,
    mut f_tm: F,
) -> Result<GlobalOptimum<D>, EnclosureError>
where
    F: FnMut(
        &[MultiTaylorModel<f64, D, ORD>; D],
    ) -> Result<MultiTaylorModel<f64, D, ORD>, EnclosureError>,
{
    let neg_min = branch_and_bound_min(domain, options, &mut |vars| Ok(-f_tm(vars)?), |_, b| {
        PruneOutcome::One(b)
    })?;

    Ok(GlobalOptimum {
        value_enclosure: -neg_min.value_enclosure,
        witness_point: neg_min.witness_point,
        optimizer_boxes: neg_min.optimizer_boxes,
        boxes_evaluated: neg_min.boxes_evaluated,
        converged: neg_min.converged,
    })
}

/// Certify BOTH the exact continuous global minimum and global maximum over
/// `domain` (`certified_global_extrema`), proving no hidden interior worst-case
/// corner exists anywhere in continuous space.
///
/// # Errors
///
/// Rejects `D == 0`, empty/unbounded boxes, invalid options, or evaluator domain errors.
pub fn certified_global_extrema<const D: usize, const ORD: usize, F>(
    domain: [Interval<f64>; D],
    options: GlobalOptOptions,
    mut f_tm: F,
) -> Result<GlobalExtrema<D>, EnclosureError>
where
    F: FnMut(
        &[MultiTaylorModel<f64, D, ORD>; D],
    ) -> Result<MultiTaylorModel<f64, D, ORD>, EnclosureError>,
{
    let min = certified_global_min(domain, options, &mut f_tm)?;
    let max = certified_global_max(domain, options, &mut f_tm)?;
    let range = min.value_enclosure.hull(max.value_enclosure);

    Ok(GlobalExtrema { min, max, range })
}

/// Certify the exact continuous global minimum using [`MultiTaylorModel`]
/// enclosures accelerated by **first-order monotonicity face-pruning**,
/// **second-order non-convexity rejection** (1×1 diagonal and 2×2 principal minors),
/// and **reduced-dimension Hansen–Sengupta Krawczyk stationary-point contraction**
/// on free interior axes (including boundary faces produced by monotonicity pruning).
///
/// `grad_iv` must return a sound interval enclosure of $\nabla f(\mathbf{X})$,
/// and `hess_iv` must return a sound interval enclosure of the Hessian
/// $\nabla^2 f(\mathbf{X})$.
///
/// # Errors
///
/// Rejects `D == 0`, empty/unbounded boxes, invalid options, or evaluator domain errors.
pub fn certified_global_min_krawczyk<const D: usize, const ORD: usize, F, G, H>(
    domain: [Interval<f64>; D],
    options: GlobalOptOptions,
    mut f_tm: F,
    mut grad_iv: G,
    mut hess_iv: H,
) -> Result<GlobalOptimum<D>, EnclosureError>
where
    F: FnMut(
        &[MultiTaylorModel<f64, D, ORD>; D],
    ) -> Result<MultiTaylorModel<f64, D, ORD>, EnclosureError>,
    G: FnMut(&[Interval<f64>; D]) -> [Interval<f64>; D],
    H: FnMut(&[Interval<f64>; D]) -> [[Interval<f64>; D]; D],
{
    branch_and_bound_min(domain, options, &mut f_tm, |root, b| {
        krawczyk_stationary_prune(root, b, &mut grad_iv, &mut hess_iv)
    })
}
