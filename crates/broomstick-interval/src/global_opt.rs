//! Certified continuous-box global optimization (`certified_global_min`,
//! `certified_global_max`, `certified_global_extrema`, `certified_global_min_krawczyk`)
//! combining [`MultiTaylorModel`] tight range enclosures, certified midpoint /
//! quadratic-vertex incumbents, strict monotonicity face-pruning, non-convexity
//! rejection, and N-D Krawczyk stationary-point contraction.
//!
//! Guarantees that **zero** global minimizers or maximizers can ever be missed
//! anywhere in a continuous $D$-dimensional parameter box $\mathbf{B} \subset \mathbb{R}^D$
//! ($D \in 1..=6$).
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use alloc::collections::BinaryHeap;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::{EnclosureError, Interval, MultiTaylorModel};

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

fn box_midpoint<const D: usize>(b: &[Interval<f64>; D]) -> Option<[f64; D]> {
    let mut mid = [0.0_f64; D];

    for (axis, iv) in b.iter().enumerate() {
        mid[axis] = iv.midpoint()?;
    }

    Some(mid)
}

/// Evaluate `f_tm` at an exact singleton point `pt` to obtain a certified point enclosure.
fn eval_point_tm<const D: usize, const ORD: usize, F>(
    pt: &[f64; D],
    f_tm: &mut F,
) -> Result<Interval<f64>, EnclosureError>
where
    F: FnMut(
        &[MultiTaylorModel<f64, D, ORD>; D],
    ) -> Result<MultiTaylorModel<f64, D, ORD>, EnclosureError>,
{
    let mut point_box = [Interval::ZERO; D];

    for axis in 0..D {
        point_box[axis] = Interval::point(pt[axis])?;
    }

    let vars = MultiTaylorModel::<f64, D, ORD>::variables(point_box)?;
    let tm = f_tm(&vars)?;

    Ok(tm.enclosure())
}

/// Extract a fast candidate minimizer inside `b` from the diagonal linear+quadratic
/// terms of `tm` (clamped strictly inside `b`) to tighten the certified upper incumbent early.
fn candidate_from_tm<const D: usize, const ORD: usize>(
    b: &[Interval<f64>; D],
    tm: &MultiTaylorModel<f64, D, ORD>,
) -> Option<[f64; D]> {
    if ORD < 1 {
        return None;
    }

    let mut pt = [0.0_f64; D];

    for axis in 0..D {
        let (lo, hi) = b[axis].bounds()?;
        let mid = b[axis].midpoint()?;
        let rad = 0.5 * (hi - lo);

        if rad <= 0.0 {
            pt[axis] = mid;
            continue;
        }

        let mut e1 = [0_u8; D];
        e1[axis] = 1;
        let c1 = tm.coeff(e1);

        let t_star = if ORD >= 2 {
            let mut e2 = [0_u8; D];
            e2[axis] = 2;
            let c2 = tm.coeff(e2);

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

        pt[axis] = (mid + rad * t_star).clamp(lo, hi);
    }

    Some(pt)
}

/// Invert a small dense $D \times D$ matrix in `f64` for Krawczyk preconditioning.
fn invert_matrix_f64<const D: usize>(mat: &[[f64; D]; D]) -> Option<[[f64; D]; D]> {
    let mut a = *mat;
    let mut inv = [[0.0_f64; D]; D];
    let mut max_entry = 0.0_f64;

    for (i, row) in a.iter().enumerate() {
        inv[i][i] = 1.0;

        for &entry in row {
            let v = entry.abs();

            if !v.is_finite() {
                return None;
            }

            if v > max_entry {
                max_entry = v;
            }
        }
    }

    if max_entry == 0.0 {
        return None;
    }

    let piv_thresh = 1e-14 * max_entry;

    for col in 0..D {
        let mut piv_row = col;
        let mut piv_val = a[col][col].abs();

        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();

            if v > piv_val {
                piv_val = v;
                piv_row = r;
            }
        }

        if piv_val <= piv_thresh {
            return None;
        }

        if piv_row != col {
            a.swap(col, piv_row);
            inv.swap(col, piv_row);
        }

        let inv_piv = 1.0 / a[col][col];

        for entry in &mut a[col][col..] {
            *entry *= inv_piv;
        }

        for entry in &mut inv[col] {
            *entry *= inv_piv;
        }

        for r in 0..D {
            if r == col {
                continue;
            }

            let factor = a[r][col];

            if factor == 0.0 {
                continue;
            }

            for c in col..D {
                a[r][c] -= factor * a[col][c];
            }

            for c in 0..D {
                inv[r][c] -= factor * inv[col][c];
            }
        }
    }

    Some(inv)
}

/// Certified Krawczyk contraction step on the stationary condition $\nabla f(\mathbf{x}) = \mathbf{0}$
/// for a strictly interior sub-box $\mathbf{X} \subset \operatorname{int}(\mathbf{B})$.
///
/// Returns `Ok(None)` if $\mathbf{X}$ is mathematically proved to contain NO stationary point,
/// or `Ok(Some(tightened_box))` with $K(\mathbf{X}) \cap \mathbf{X}$.
fn krawczyk_stationary_step<const D: usize, G, H>(
    b: &[Interval<f64>; D],
    grad_iv: &mut G,
    hess_iv: &mut H,
) -> Option<[Interval<f64>; D]>
where
    G: FnMut(&[Interval<f64>; D]) -> [Interval<f64>; D],
    H: FnMut(&[Interval<f64>; D]) -> [[Interval<f64>; D]; D],
{
    let mid = box_midpoint(b)?;
    let mut mid_box = [Interval::ZERO; D];

    for i in 0..D {
        mid_box[i] = Interval::point(mid[i]).ok()?;
    }

    let g_mid = grad_iv(&mid_box);
    let h_box = hess_iv(b);

    // Non-convexity rejection: if H_{ii}(X) < 0 strictly on any axis, X cannot
    // contain an interior local minimizer (which requires H(x*) >= 0 PSD)!
    for (i, row) in h_box.iter().enumerate() {
        if let Some(hi) = row[i].upper()
            && hi < 0.0
        {
            return None;
        }
    }

    let mut h_mid_f64 = [[0.0_f64; D]; D];

    for i in 0..D {
        for j in 0..D {
            let Some(m) = h_box[i][j].midpoint() else {
                return Some(*b);
            };
            h_mid_f64[i][j] = m;
        }
    }

    let Some(y_f64) = invert_matrix_f64(&h_mid_f64) else {
        return Some(*b);
    };

    let mut y_iv = [[Interval::ZERO; D]; D];

    for i in 0..D {
        for j in 0..D {
            let Ok(pt) = Interval::point(y_f64[i][j]) else {
                return Some(*b);
            };
            y_iv[i][j] = pt;
        }
    }

    let mut dx = [Interval::ZERO; D];

    for i in 0..D {
        dx[i] = b[i] - mid_box[i];
    }

    let mut out = *b;

    for i in 0..D {
        let mut yg = Interval::ZERO;

        for j in 0..D {
            yg += y_iv[i][j] * g_mid[j];
        }

        let mut corr = Interval::ZERO;

        for j in 0..D {
            let mut yh = Interval::ZERO;

            for k in 0..D {
                yh += y_iv[i][k] * h_box[k][j];
            }

            let entry = if i == j { Interval::ONE - yh } else { -yh };
            corr += entry * dx[j];
        }

        let k_i = mid_box[i] - yg + corr;
        let inter = b[i].intersection(k_i);

        if inter.is_empty() {
            return None;
        }

        out[i] = inter;
    }

    Some(out)
}

/// Apply rigorous first-order monotonicity pruning to `b` against the outer domain `root`.
/// Returns `None` if `b` is proved to contain NO global minimizer of `root`, or
/// `Some(pruned_box)` (possibly reduced to a boundary face).
fn monotonicity_prune_min<const D: usize>(
    root: &[Interval<f64>; D],
    mut b: [Interval<f64>; D],
    grad: &[Interval<f64>; D],
) -> Option<[Interval<f64>; D]> {
    for axis in 0..D {
        let (Some(g_lo), Some(g_hi)) = (grad[axis].lower(), grad[axis].upper()) else {
            return None;
        };
        let (Some(b_lo), Some(b_hi)) = (b[axis].lower(), b[axis].upper()) else {
            return None;
        };
        let (Some(r_lo), Some(r_hi)) = (root[axis].lower(), root[axis].upper()) else {
            return None;
        };

        if g_lo > 0.0 {
            // Strictly increasing in x_axis: minimizer can only lie on lower boundary of root.
            if b_lo > r_lo {
                return None;
            }

            b[axis] = Interval::point(r_lo).ok()?;
        } else if g_hi < 0.0 {
            // Strictly decreasing in x_axis: minimizer can only lie on upper boundary of root.
            if b_hi < r_hi {
                return None;
            }

            b[axis] = Interval::point(r_hi).ok()?;
        }
    }

    Some(b)
}

/// Check whether `b` lies strictly in the interior of `root` along every coordinate.
fn is_strict_interior<const D: usize>(b: &[Interval<f64>; D], root: &[Interval<f64>; D]) -> bool {
    for axis in 0..D {
        let (Some(bl), Some(bu), Some(rl), Some(ru)) = (
            b[axis].lower(),
            b[axis].upper(),
            root[axis].lower(),
            root[axis].upper(),
        ) else {
            return false;
        };

        if !(rl < bl && bu < ru) {
            return false;
        }
    }

    true
}

/// Core certified branch-and-bound global minimizer using `MultiTaylorModel`
/// range enclosures and optional interval gradient / Hessian Krawczyk pruning.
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
    P: FnMut(&[Interval<f64>; D], [Interval<f64>; D]) -> Option<[Interval<f64>; D]>,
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

    // Evaluate root box.
    let root_vars = MultiTaylorModel::<f64, D, ORD>::variables(domain)?;
    let root_tm = f_tm(&root_vars)?;
    let root_enc = root_tm.enclosure();
    boxes_evaluated += 1;

    if let Some(cand) = candidate_from_tm(&domain, &root_tm) {
        update_incumbent(cand, f_tm, &mut best_upper, &mut witness_point);
    }

    let root_lb = root_enc.lower().ok_or(EnclosureError::Empty)?;
    let (root_w, _) = box_max_width_and_axis(&domain);

    heap.push(QueueItem {
        lower_bound: root_lb,
        width: root_w,
        bounds: domain,
    });

    while let Some(item) = heap.pop() {
        // Cutoff test: discard any box strictly above certified incumbent.
        if item.lower_bound > best_upper {
            continue;
        }

        // Check global value convergence before splitting further.
        let global_lb = finished
            .iter()
            .map(|x| x.lower_bound)
            .fold(item.lower_bound, f64::min);

        if best_upper - global_lb <= options.value_tol {
            finished.push(item);
            break;
        }

        if item.width <= options.box_tol || boxes_evaluated >= options.max_boxes {
            finished.push(item);
            continue;
        }

        // Bisect along widest axis.
        let (_, split_axis) = box_max_width_and_axis(&item.bounds);
        let Some((lo_half, hi_half)) = item.bounds[split_axis].bisect() else {
            finished.push(item);
            continue;
        };

        let mut left = item.bounds;
        left[split_axis] = lo_half;
        let mut right = item.bounds;
        right[split_axis] = hi_half;

        for child_raw in [left, right] {
            if boxes_evaluated >= options.max_boxes {
                let (w, _) = box_max_width_and_axis(&child_raw);
                finished.push(QueueItem {
                    lower_bound: item.lower_bound,
                    width: w,
                    bounds: child_raw,
                });
                continue;
            }

            let Some(child) = prune_box(&domain, child_raw) else {
                continue;
            };

            let vars = MultiTaylorModel::<f64, D, ORD>::variables(child)?;
            let tm = f_tm(&vars)?;
            let enc = tm.enclosure();
            boxes_evaluated += 1;

            let Some(lb) = enc.lower() else {
                continue;
            };

            // Certified midpoint incumbent directly from Taylor Model constant + remainder
            // AND exact singleton evaluation if promising.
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
                    && let Some(cand) = candidate_from_tm(&child, &tm)
                {
                    update_incumbent(cand, f_tm, &mut best_upper, &mut witness_point);
                }
            }

            if lb > best_upper {
                continue;
            }

            let (w, _) = box_max_width_and_axis(&child);

            if w <= options.box_tol {
                finished.push(QueueItem {
                    lower_bound: lb,
                    width: w,
                    bounds: child,
                });
            } else {
                heap.push(QueueItem {
                    lower_bound: lb,
                    width: w,
                    bounds: child,
                });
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
    branch_and_bound_min(domain, options, &mut f_tm, |_, b| Some(b))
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
        Some(b)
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
/// **second-order non-convexity rejection**, and **N-D Krawczyk stationary-point
/// contraction** on strictly interior boxes.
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
        let g = grad_iv(&b);
        let pruned = monotonicity_prune_min(root, b, &g)?;

        if is_strict_interior(&pruned, root) {
            krawczyk_stationary_step(&pruned, &mut grad_iv, &mut hess_iv)
        } else {
            Some(pruned)
        }
    })
}

#[cfg(test)]
mod tests {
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

        let eval_camel =
            |v: &[MultiTaylorModel<f64, 2, 3>; 2]| -> Result<MultiTaylorModel<f64, 2, 3>, EnclosureError> {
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

        // Now run with Krawczyk + monotonicity + non-convexity pruning and verify massive speedup!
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

        let eval_branin =
            |v: &[MultiTaylorModel<f64, 2, 3>; 2]| -> Result<MultiTaylorModel<f64, 2, 3>, EnclosureError> {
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

        let eval_rosen =
            |v: &[MultiTaylorModel<f64, 3, 2>; 3]| -> Result<MultiTaylorModel<f64, 3, 2>, EnclosureError> {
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
}
