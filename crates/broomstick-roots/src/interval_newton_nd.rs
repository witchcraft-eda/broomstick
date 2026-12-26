//! Certified multivariate Interval Newton / Krawczyk root isolation and
//! uniqueness verification for nonlinear systems $\mathbf{f}(\mathbf{x}) = \mathbf{0}$
//! over compact boxes $\mathbf{X} \subset \mathbb{R}^D$ ($D \in 2..=6$).
//!
//! Given outward-rounded interval evaluators for $\mathbf{f}(\mathbf{X})$ and its
//! Jacobian matrix $J(\mathbf{X})$, [`interval_newton_nd_all`] applies the
//! **Krawczyk operator**:
//!
//! $$K(\mathbf{X}) = \mathbf{m} - Y \cdot F(\mathbf{m}) + (I - Y \cdot J(\mathbf{X})) \cdot (\mathbf{X} - \mathbf{m})$$
//!
//! where $\mathbf{m} = \operatorname{mid}(\mathbf{X})$ and $Y \approx J(\mathbf{m})^{-1}$
//! is an approximate floating-point inverse preconditioner (any finite $Y$ preserves
//! mathematical soundness). By the **Krawczyk–Moore–Brouwer–Banach Theorem**:
//!
//! - If $0 \notin F_i(\mathbf{X})$ for any $i$ or $K(\mathbf{X}) \cap \mathbf{X} = \emptyset$,
//!   then $\mathbf{X}$ is **mathematically proved root-free** and discarded.
//! - If $K(\mathbf{X}) \subset \operatorname{int}(\mathbf{X})$ and
//!   $\|I - Y J(\mathbf{X})\|_\infty < 1$, then $Y$ and every real matrix in $J(\mathbf{X})$
//!   are nonsingular, and $K(\mathbf{X}) \cap \mathbf{X}$ is **mathematically certified**
//!   to contain a **unique simple zero** of $\mathbf{f}$ ([`RootBoxStatus::Unique`]).
//! - Remaining boxes (e.g., multiple roots or roots straddling a bisection face) are
//!   coalesced and re-tested with $\epsilon$-inflation Krawczyk certification so even
//!   roots lying directly on bisection hyperplanes (such as the symmetric origin of a
//!   bistable CMOS latch) are certified uniquely without duplicates.
//!
//! Pure `#![no_std]` (`alloc` + `interval`) with `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use alloc::vec::Vec;

use broomstick_core::Float;
use broomstick_interval::{EnclosureScalar, Interval, MultiTaylorModel, Split};

use crate::interval_newton::{IntervalNewtonError, IntervalNewtonOptions};

/// Certification status of a $D$-dimensional root enclosure returned by
/// [`interval_newton_nd_all`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootBoxStatus<F: EnclosureScalar, const D: usize> {
    /// Mathematically certified via the Krawczyk–Moore–Brouwer theorem
    /// ($K(\mathbf{X}) \subset \operatorname{int}(\mathbf{X})$ and
    /// $\|I - Y J(\mathbf{X})\|_\infty < 1$) to contain a **unique** simple
    /// zero of $\mathbf{f}$.
    Unique([Interval<F>; D]),
    /// Cannot be ruled out as root-free (e.g. singular Jacobian at a multiple
    /// or fold root, or stopped at `x_tolerance`).
    Possible([Interval<F>; D]),
}

impl<F: EnclosureScalar, const D: usize> RootBoxStatus<F, D> {
    /// Borrow the enclosing coordinate intervals.
    #[inline]
    #[must_use]
    pub const fn bounds(&self) -> &[Interval<F>; D] {
        match self {
            Self::Unique(b) | Self::Possible(b) => b,
        }
    }

    /// Whether existence and uniqueness of a single root inside this box are certified.
    #[inline]
    #[must_use]
    pub const fn is_unique(&self) -> bool {
        matches!(self, Self::Unique(_))
    }

    /// Maximum coordinate width across all $D$ dimensions.
    #[inline]
    #[must_use]
    pub fn max_width(&self) -> Option<F>
    where
        F: Float,
    {
        box_max_width(self.bounds())
    }
}

/// Maximum coordinate width of a $D$-dimensional interval box.
#[inline]
pub(crate) fn box_max_width<F: Float + EnclosureScalar, const D: usize>(
    b: &[Interval<F>; D],
) -> Option<F> {
    let mut best = F::ZERO;

    for iv in b {
        let w = iv.width()?;

        if w > best {
            best = w;
        }
    }

    Some(best)
}

/// Coordinate-wise box intersection, returning `None` if any coordinate is empty.
#[inline]
pub(crate) fn box_intersection<F: EnclosureScalar, const D: usize>(
    a: &[Interval<F>; D],
    b: &[Interval<F>; D],
) -> Option<[Interval<F>; D]> {
    let mut out = *a;

    for i in 0..D {
        let inter = a[i].intersection(b[i]);

        if inter.is_empty() {
            return None;
        }

        out[i] = inter;
    }

    Some(out)
}

/// Whether `a` and `b` overlap (share at least one point) in every coordinate.
#[inline]
fn boxes_overlap<F: EnclosureScalar, const D: usize>(
    a: &[Interval<F>; D],
    b: &[Interval<F>; D],
) -> bool {
    (0..D).all(|i| a[i].overlaps(b[i]))
}

/// Coordinate-wise interval hull of two boxes.
#[inline]
fn box_hull<F: EnclosureScalar, const D: usize>(
    a: &[Interval<F>; D],
    b: &[Interval<F>; D],
) -> [Interval<F>; D] {
    core::array::from_fn(|i| a[i].hull(b[i]))
}

/// Whether `inner` lies strictly inside the topological interior of `outer`
/// ($\underline{X}_i < \underline{K}_i$ and $\overline{K}_i < \overline{X}_i$ for all $i$).
#[inline]
pub(crate) fn box_strict_interior_subset<F: Float + EnclosureScalar, const D: usize>(
    inner: &[Interval<F>; D],
    outer: &[Interval<F>; D],
) -> bool {
    for i in 0..D {
        let (Some(il), Some(iu), Some(ol), Some(ou)) = (
            inner[i].lower(),
            inner[i].upper(),
            outer[i].lower(),
            outer[i].upper(),
        ) else {
            return false;
        };

        if !il.is_finite() || !iu.is_finite() || !(ol < il && iu < ou) {
            return false;
        }
    }

    true
}

/// Invert a small dense $D \times D$ (`D <= 6`) real matrix in `f64` via Gaussian
/// elimination with partial pivoting, returning `None` if numerically singular.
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

        let diag = a[col][col];
        let inv_diag = 1.0 / diag;

        for entry in &mut a[col][col..] {
            *entry *= inv_diag;
        }

        for entry in &mut inv[col] {
            *entry *= inv_diag;
        }

        for r in 0..D {
            if r == col {
                continue;
            }

            let factor = a[r][col];

            if factor == 0.0 {
                continue;
            }

            a[r][col] = 0.0;

            for j in (col + 1)..D {
                a[r][j] -= factor * a[col][j];
            }

            for j in 0..D {
                inv[r][j] -= factor * inv[col][j];
            }
        }
    }

    for row in &inv {
        if row.iter().any(|v| !v.is_finite()) {
            return None;
        }
    }

    Some(inv)
}

#[derive(Clone, Copy)]
enum EvalKind {
    Box,
    Point,
}

enum KrawczykOutcome<F: EnclosureScalar, const D: usize> {
    /// Proved no zero exists in the box.
    Empty,
    /// Primary branch became empty after a Hansen–Sengupta extended-division split,
    /// leaving one or more disjoint narrower sub-boxes to enqueue.
    SplitOnly { splits: Vec<[Interval<F>; D]> },
    /// Box contracted or retained, with certification flag, optional disjoint split
    /// boxes from `Interval::div_split`, and Jacobian for smear bisection.
    Box {
        next: [Interval<F>; D],
        splits: Vec<[Interval<F>; D]>,
        certified_unique: bool,
        contracted: bool,
        jac_box: [[Interval<F>; D]; D],
    },
}

/// Perform one mathematically sound Krawczyk + Hansen–Sengupta Gauss–Seidel step on box `x`.
fn krawczyk_step<F: Float + EnclosureScalar, const D: usize>(
    x: &[Interval<F>; D],
    already_unique: bool,
    f: &mut impl FnMut(&[Interval<F>; D], EvalKind) -> [Interval<F>; D],
    jac: &mut impl FnMut(&[Interval<F>; D]) -> [[Interval<F>; D]; D],
) -> KrawczykOutcome<F, D> {
    // Step 1: Outward-rounded zero-inclusion check 0 ∈ F(X).
    // Skip when `already_unique == true` because existence of a zero in `x` is already certified.
    if !already_unique {
        let fx = f(x, EvalKind::Box);

        for iv in &fx {
            if !iv.contains_zero() {
                return KrawczykOutcome::Empty;
            }
        }
    }

    let jac_box = jac(x);

    // Step 2: Build midpoint vector M and real midpoint Jacobian J_m.
    let mut mid_box = [Interval::<F>::ZERO; D];
    let mut j_mid = [[0.0_f64; D]; D];

    for i in 0..D {
        let Some(m) = x[i].midpoint() else {
            return KrawczykOutcome::Box {
                next: *x,
                splits: Vec::new(),
                certified_unique: already_unique,
                contracted: false,
                jac_box,
            };
        };

        let Ok(m_iv) = Interval::point(m) else {
            return KrawczykOutcome::Box {
                next: *x,
                splits: Vec::new(),
                certified_unique: already_unique,
                contracted: false,
                jac_box,
            };
        };

        mid_box[i] = m_iv;

        for j in 0..D {
            let Some(jm) = jac_box[i][j].midpoint() else {
                return KrawczykOutcome::Box {
                    next: *x,
                    splits: Vec::new(),
                    certified_unique: already_unique,
                    contracted: false,
                    jac_box,
                };
            };

            j_mid[i][j] = jm.to_f64();
        }
    }

    // Step 3: Invert midpoint Jacobian in f64 for preconditioner Y ≈ J(m)^{-1}.
    // If J(m) is singular, fall back to Y = I (still 100% sound and allows Hansen–Sengupta
    // extended division to split zero-straddling diagonals!).
    let mut y_iv = [[Interval::<F>::ZERO; D]; D];

    if let Some(y_real) = invert_matrix_f64(&j_mid) {
        for i in 0..D {
            for j in 0..D {
                let Ok(pt) = Interval::point(F::from_f64(y_real[i][j])) else {
                    return KrawczykOutcome::Box {
                        next: *x,
                        splits: Vec::new(),
                        certified_unique: already_unique,
                        contracted: false,
                        jac_box,
                    };
                };

                y_iv[i][j] = pt;
            }
        }
    } else {
        for (i, row) in y_iv.iter_mut().enumerate() {
            row[i] = Interval::ONE;
        }
    }

    // Step 4: Evaluate F(m) at the point midpoint, form b = Y * F(m) and M = Y * J(X),
    // and check the contraction norm ||I - M||_∞ < 1.
    let fm = f(&mid_box, EvalKind::Point);
    let mut b_vec = [Interval::<F>::ZERO; D];
    let mut m_mat = [[Interval::<F>::ZERO; D]; D];
    let mut norm_strictly_lt_one = true;

    for i in 0..D {
        let mut yf = Interval::<F>::ZERO;

        for k in 0..D {
            yf += y_iv[i][k] * fm[k];
        }

        b_vec[i] = yf;

        let mut row_mag_sum = Interval::<F>::ZERO;

        for j in 0..D {
            let mut prod_sum = Interval::<F>::ZERO;

            for k in 0..D {
                prod_sum += y_iv[i][k] * jac_box[k][j];
            }

            m_mat[i][j] = prod_sum;

            let r_ij = if i == j {
                Interval::ONE - prod_sum
            } else {
                -prod_sum
            };

            row_mag_sum += r_ij.abs();
        }

        norm_strictly_lt_one &= row_mag_sum
            .upper()
            .is_some_and(|u| u.is_finite() && u < F::ONE);
    }

    // Step 5: Compute K(X) = m - Y * F(m) + (I - M) * (X - m) for the Krawczyk uniqueness test.
    let delta: [Interval<F>; D] = core::array::from_fn(|j| x[j] - mid_box[j]);
    let mut k_box = [Interval::<F>::ZERO; D];

    for i in 0..D {
        let mut r_delta = Interval::<F>::ZERO;

        for j in 0..D {
            let r_ij = if i == j {
                Interval::ONE - m_mat[i][j]
            } else {
                -m_mat[i][j]
            };

            r_delta += r_ij * delta[j];
        }

        k_box[i] = (mid_box[i] - b_vec[i]) + r_delta;
    }

    // Intersect K(X) ∩ X; empty intersection immediately certifies X is root-free!
    let Some(mut cur) = box_intersection(x, &k_box) else {
        return KrawczykOutcome::Empty;
    };

    // Krawczyk–Moore–Brouwer–Banach uniqueness criterion on original X:
    // K(X) ⊂ int(X) AND outward-rounded upper bound on ||I - Y J(X)||_∞ < 1.
    let newly_unique = norm_strictly_lt_one && box_strict_interior_subset(&k_box, x);
    let certified_unique = already_unique || newly_unique;

    // Step 6: Hansen–Sengupta Gauss–Seidel contraction using M = Y * J(X):
    // update `cur[i]` in-place as each row narrows, and apply `Interval::div_split`
    // when `0 ∈ M_{ii}` to produce up to two disjoint narrower sub-boxes.
    let mut splits: Vec<[Interval<F>; D]> = Vec::new();
    let mut cur_alive = true;

    for i in 0..D {
        let mut sum = b_vec[i];

        for j in 0..D {
            if j == i {
                continue;
            }

            sum += m_mat[i][j] * (cur[j] - mid_box[j]);
        }

        let rhs = -sum;

        match rhs.div_split(m_mat[i][i]) {
            Split::Empty => {
                cur_alive = false;
                break;
            }
            Split::One(q) => {
                let inter = cur[i].intersection(mid_box[i] + q);

                if inter.is_empty() {
                    cur_alive = false;
                    break;
                }

                cur[i] = inter;
            }
            Split::Two(q_lo, q_hi) => {
                let left = cur[i].intersection(mid_box[i] + q_lo);
                let right = cur[i].intersection(mid_box[i] + q_hi);

                match (!left.is_empty(), !right.is_empty()) {
                    (false, false) => {
                        cur_alive = false;
                        break;
                    }
                    (true, false) => cur[i] = left,
                    (false, true) => cur[i] = right,
                    (true, true) => {
                        let mut second = cur;
                        second[i] = right;
                        splits.push(second);
                        cur[i] = left;
                    }
                }
            }
        }
    }

    if !cur_alive {
        return if splits.is_empty() {
            KrawczykOutcome::Empty
        } else {
            KrawczykOutcome::SplitOnly { splits }
        };
    }

    let contracted = cur != *x || !splits.is_empty();

    KrawczykOutcome::Box {
        next: cur,
        splits,
        certified_unique,
        contracted,
        jac_box,
    }
}

/// Select the coordinate axis to bisect using Kearfott's maximal-smear rule:
/// $\arg\max_j \operatorname{width}(X_j) \cdot \max_i \operatorname{mag}(J_{ij}(\mathbf{X}))$,
/// falling back to the widest coordinate when Jacobian entries are zero or unbounded.
fn choose_bisect_axis<F: Float + EnclosureScalar, const D: usize>(
    x: &[Interval<F>; D],
    jac_box: &[[Interval<F>; D]; D],
) -> Option<usize> {
    let mut best_axis = None;
    let mut best_smear = -1.0_f64;
    let mut widest_axis = None;
    let mut best_width = F::ZERO;

    for j in 0..D {
        let Some(w) = x[j].width() else {
            continue;
        };

        if w <= F::ZERO || x[j].bisect().is_none() {
            continue;
        }

        if w > best_width {
            best_width = w;
            widest_axis = Some(j);
        }

        let mut col_mag = 0.0_f64;

        for row in jac_box {
            if let Some(m) = row[j].abs().upper()
                && m.is_finite()
            {
                col_mag = col_mag.max(m.to_f64());
            }
        }

        let smear = w.to_f64() * col_mag;

        if smear.is_finite() && smear > best_smear {
            best_smear = smear;
            best_axis = Some(j);
        }
    }

    if best_smear > 0.0 {
        best_axis
    } else {
        widest_axis
    }
}

/// Slightly inflate a coalesced `Possible` box around its midpoint (clipped to
/// `domain`) to test Krawczyk certification for roots that straddled a bisection face.
fn inflate_box_clipped<F: Float + EnclosureScalar, const D: usize>(
    b: &[Interval<F>; D],
    domain: &[Interval<F>; D],
    tol: F,
) -> Option<[Interval<F>; D]> {
    let mut out = *b;
    let eps = F::from_f64(1e-2);
    let min_half = tol.max(F::from_f64(1e-11));

    for i in 0..D {
        let m = b[i].midpoint()?;
        let w = b[i].width()?;
        let half = (w * F::from_f64(0.5) * (F::ONE + eps)).max(min_half);
        let lo = (m - half).max(domain[i].lower()?);
        let hi = (m + half).min(domain[i].upper()?);
        out[i] = Interval::from_bounds(lo, hi).ok()?;
    }

    Some(out)
}

/// Certified branch-and-bound **Multivariate Interval Newton / Krawczyk** solver
/// isolating and certifying **all** zeros of $\mathbf{f}(\mathbf{x}) = \mathbf{0}$
/// inside a compact $D$-dimensional box `domain` ($D \in 2..=6$).
///
/// - An empty returned `Vec` mathematically certifies that **no zero exists**
///   anywhere in `domain`.
/// - Each [`RootBoxStatus::Unique`] entry mathematically certifies (via the
///   Krawczyk–Moore–Brouwer theorem) the existence and uniqueness of a single
///   simple root inside its box.
/// - Each [`RootBoxStatus::Possible`] entry encloses a candidate root where the
///   Jacobian is singular (e.g., fold/multiple root) or where `x_tolerance`
///   halted subdivision before certification.
///
/// # Errors
///
/// Rejects unsupported dimensions (`D < 2` or `D > 6`), empty/unbounded domains,
/// invalid [`IntervalNewtonOptions`], or exhausted box/iteration budgets.
pub fn interval_newton_nd_all<F: Float + EnclosureScalar, const D: usize>(
    domain: [Interval<F>; D],
    options: IntervalNewtonOptions<F>,
    mut f: impl FnMut(&[Interval<F>; D]) -> [Interval<F>; D],
    jac: impl FnMut(&[Interval<F>; D]) -> [[Interval<F>; D]; D],
) -> Result<Vec<RootBoxStatus<F, D>>, IntervalNewtonError> {
    interval_newton_nd_core(domain, options, |x, _| f(x), jac)
}

fn interval_newton_nd_core<F: Float + EnclosureScalar, const D: usize>(
    domain: [Interval<F>; D],
    options: IntervalNewtonOptions<F>,
    mut f: impl FnMut(&[Interval<F>; D], EvalKind) -> [Interval<F>; D],
    mut jac: impl FnMut(&[Interval<F>; D]) -> [[Interval<F>; D]; D],
) -> Result<Vec<RootBoxStatus<F, D>>, IntervalNewtonError> {
    if !(2..=6).contains(&D) {
        return Err(IntervalNewtonError::InvalidDomain);
    }

    for iv in &domain {
        if !iv.is_bounded() {
            return Err(IntervalNewtonError::InvalidDomain);
        }
    }

    if !options.x_tolerance.is_finite()
        || options.x_tolerance < F::ZERO
        || options.max_iterations == 0
        || options.max_boxes == 0
    {
        return Err(IntervalNewtonError::InvalidOptions);
    }

    let mut stack: Vec<([Interval<F>; D], bool)> = Vec::new();
    let mut raw_results: Vec<RootBoxStatus<F, D>> = Vec::new();
    let mut steps = 0_usize;
    let total_step_budget = options
        .max_iterations
        .saturating_mul(options.max_boxes.max(1));

    stack.push((domain, false));

    while let Some((mut x, mut unique)) = stack.pop() {
        let mut local_iters = 0_usize;

        loop {
            if steps >= total_step_budget {
                return Err(IntervalNewtonError::IterationLimitExceeded {
                    limit: options.max_iterations,
                });
            }

            steps += 1;
            local_iters += 1;

            let prev_width = box_max_width(&x).unwrap_or(F::INFINITY);

            match krawczyk_step(&x, unique, &mut f, &mut jac) {
                KrawczykOutcome::Empty => break,
                KrawczykOutcome::SplitOnly { splits } => {
                    if stack.len() + raw_results.len() + splits.len() > options.max_boxes {
                        return Err(IntervalNewtonError::BoxLimitExceeded {
                            limit: options.max_boxes,
                        });
                    }

                    for s in splits {
                        stack.push((s, false));
                    }

                    break;
                }
                KrawczykOutcome::Box {
                    next,
                    splits,
                    certified_unique,
                    contracted,
                    jac_box,
                } => {
                    if !splits.is_empty() {
                        if stack.len() + raw_results.len() + splits.len() + 1 > options.max_boxes {
                            return Err(IntervalNewtonError::BoxLimitExceeded {
                                limit: options.max_boxes,
                            });
                        }

                        for s in splits {
                            stack.push((s, false));
                        }
                    }

                    x = next;
                    unique = certified_unique;
                    let cur_width = box_max_width(&x).unwrap_or(F::INFINITY);

                    if unique && (!contracted || cur_width <= options.x_tolerance) {
                        raw_results.push(RootBoxStatus::Unique(x));
                        break;
                    }

                    if !unique && cur_width <= options.x_tolerance {
                        raw_results.push(RootBoxStatus::Possible(x));
                        break;
                    }

                    // If certified unique, continue contracting quadratically until tolerance/fixed-point.
                    if unique {
                        if local_iters >= options.max_iterations {
                            raw_results.push(RootBoxStatus::Unique(x));
                            break;
                        }

                        continue;
                    }

                    // If contraction stalled (less than 25% width reduction), bisect along maximal smear axis.
                    let slow_progress = cur_width > prev_width * F::from_f64(0.75);

                    if !contracted || slow_progress || local_iters >= options.max_iterations {
                        if let Some(axis) = choose_bisect_axis(&x, &jac_box)
                            && let Some((left_iv, right_iv)) = x[axis].bisect()
                        {
                            if stack.len() + raw_results.len() + 2 > options.max_boxes {
                                return Err(IntervalNewtonError::BoxLimitExceeded {
                                    limit: options.max_boxes,
                                });
                            }

                            let mut left = x;
                            let mut right = x;
                            left[axis] = left_iv;
                            right[axis] = right_iv;

                            stack.push((right, false));
                            stack.push((left, false));
                        } else {
                            raw_results.push(RootBoxStatus::Possible(x));
                        }

                        break;
                    }
                }
            }
        }
    }

    // Post-processing: coalesce overlapping/touching Possible boxes (such as a root
    // straddling a bisection hyperplane), then attempt ε-inflation Krawczyk certification
    // to upgrade simple boundary roots to certified Unique boxes!
    let mut uniques: Vec<[Interval<F>; D]> = Vec::new();
    let mut possibles: Vec<[Interval<F>; D]> = Vec::new();

    for status in raw_results {
        match status {
            RootBoxStatus::Unique(b) => uniques.push(b),
            RootBoxStatus::Possible(b) => possibles.push(b),
        }
    }

    // Union-merge any overlapping Possible boxes until disjoint.
    let mut coalesced: Vec<[Interval<F>; D]> = Vec::new();

    for p in possibles {
        let mut cur = p;
        let mut merged_any = true;

        while merged_any {
            merged_any = false;
            let mut i = 0;

            while i < coalesced.len() {
                if boxes_overlap(&cur, &coalesced[i]) {
                    cur = box_hull(&cur, &coalesced[i]);
                    coalesced.swap_remove(i);
                    merged_any = true;
                } else {
                    i += 1;
                }
            }
        }

        coalesced.push(cur);
    }

    // Discard any coalesced Possible box that overlaps an already certified Unique box,
    // and attempt ε-inflation Krawczyk certification on the rest.
    let mut final_possibles: Vec<[Interval<F>; D]> = Vec::new();

    for cand in coalesced {
        if uniques.iter().any(|u| boxes_overlap(u, &cand)) {
            continue;
        }

        let mut certified = None;

        if let Some(inflated) = inflate_box_clipped(&cand, &domain, options.x_tolerance)
            && let KrawczykOutcome::Box {
                mut next,
                certified_unique: true,
                ..
            } = krawczyk_step(&inflated, false, &mut f, &mut jac)
        {
            // Contract the newly certified unique root quadratically down to x_tolerance.
            for _ in 0..options.max_iterations {
                if box_max_width(&next).is_some_and(|w| w <= options.x_tolerance) {
                    break;
                }

                match krawczyk_step(&next, true, &mut f, &mut jac) {
                    KrawczykOutcome::Box {
                        next: tightened,
                        contracted: true,
                        ..
                    } => next = tightened,
                    _ => break,
                }
            }

            certified = Some(next);
        }

        if let Some(u_box) = certified {
            uniques.push(u_box);
        } else {
            final_possibles.push(cand);
        }
    }

    // Deduplicate overlapping certified Unique boxes (keeping the tighter intersection).
    let mut dedup_uniques: Vec<[Interval<F>; D]> = Vec::new();

    for u in uniques {
        if let Some(existing) = dedup_uniques.iter_mut().find(|e| boxes_overlap(e, &u)) {
            if let Some(inter) = box_intersection(existing, &u) {
                *existing = inter;
            }
        } else {
            dedup_uniques.push(u);
        }
    }

    let mut out: Vec<RootBoxStatus<F, D>> =
        Vec::with_capacity(dedup_uniques.len() + final_possibles.len());

    for u in dedup_uniques {
        out.push(RootBoxStatus::Unique(u));
    }

    for p in final_possibles {
        out.push(RootBoxStatus::Possible(p));
    }

    // Sort deterministically by lexicographic lower endpoints.
    out.sort_by(|a, b| {
        for i in 0..D {
            let la = a.bounds()[i].lower().unwrap_or(F::NEG_INFINITY);
            let lb = b.bounds()[i].lower().unwrap_or(F::NEG_INFINITY);

            match la.partial_cmp(&lb) {
                Some(core::cmp::Ordering::Equal) | None => {}
                Some(ord) => return ord,
            }
        }

        core::cmp::Ordering::Equal
    });

    Ok(out)
}

/// Convenience wrapper running [`interval_newton_nd_all`] where $\mathbf{f}(\mathbf{X})$
/// is enclosed via certified [`MultiTaylorModel<F, D, ORD>`] to eliminate interval
/// dependency blow-up on tightly coupled nonlinear expressions, while evaluating
/// midpoint residuals $F(\mathbf{m})$ via $O(1)$ point-interval evaluation.
///
/// # Errors
///
/// Propagates any [`IntervalNewtonError`] from [`interval_newton_nd_all`].
pub fn interval_newton_nd_taylor<F: Float + EnclosureScalar, const D: usize, const ORD: usize>(
    domain: [Interval<F>; D],
    options: IntervalNewtonOptions<F>,
    mut f_tm: impl FnMut(&[MultiTaylorModel<F, D, ORD>; D]) -> [MultiTaylorModel<F, D, ORD>; D],
    jac: impl FnMut(&[Interval<F>; D]) -> [[Interval<F>; D]; D],
) -> Result<Vec<RootBoxStatus<F, D>>, IntervalNewtonError> {
    interval_newton_nd_core(
        domain,
        options,
        |x, kind| match kind {
            EvalKind::Box => {
                let Ok(vars) = MultiTaylorModel::<F, D, ORD>::variables(*x) else {
                    return [Interval::entire(); D];
                };
                let models = f_tm(&vars);

                core::array::from_fn(|i| models[i].enclosure())
            }
            EvalKind::Point => {
                let vars: [MultiTaylorModel<F, D, ORD>; D] =
                    core::array::from_fn(|i| MultiTaylorModel::from_interval(x[i]));
                let models = f_tm(&vars);

                core::array::from_fn(|i| models[i].enclosure())
            }
        },
        jac,
    )
}

#[cfg(test)]
mod tests {
    use broomstick_interval::Interval;

    use super::*;

    /// Certified enclosure of `tanh(x)` over an interval `x` using exact monotonicity
    /// of `tanh` (and outward rounding via `f64::next_down`/`next_up` or `exact::exp`).
    fn interval_tanh(x: Interval<f64>) -> Interval<f64> {
        let lo = x.lower().unwrap();
        let hi = x.upper().unwrap();
        let t_lo = lo.tanh().next_down();
        let t_hi = hi.tanh().next_up();

        Interval::from_bounds(t_lo.max(-1.0), t_hi.min(1.0)).unwrap()
    }

    #[test]
    fn certifies_all_3_dc_operating_points_of_bistable_cmos_latch() {
        // Classic cross-coupled CMOS inverter / SRAM latch:
        //   f_0(v1, v2) = v1 - tanh(3 * v2) = 0
        //   f_1(v1, v2) = v2 - tanh(3 * v1) = 0
        // Has 3 DC operating points: (-v*, -v*), (0, 0), (+v*, +v*) where v* ≈ 0.9950547536867305.
        let gain = Interval::point(3.0_f64).unwrap();

        let f = |x: &[Interval<f64>; 2]| -> [Interval<f64>; 2] {
            [
                x[0] - interval_tanh(gain * x[1]),
                x[1] - interval_tanh(gain * x[0]),
            ]
        };

        let jac = |x: &[Interval<f64>; 2]| -> [[Interval<f64>; 2]; 2] {
            let t0 = interval_tanh(gain * x[0]);
            let t1 = interval_tanh(gain * x[1]);
            // d/dv tanh(3v) = 3 * (1 - tanh^2(3v))
            let d0 = gain * (Interval::ONE - t0.square());
            let d1 = gain * (Interval::ONE - t1.square());

            [[Interval::ONE, -d1], [-d0, Interval::ONE]]
        };

        let domain = [
            Interval::from_bounds(-1.5, 1.5).unwrap(),
            Interval::from_bounds(-1.5, 1.5).unwrap(),
        ];
        let opts = IntervalNewtonOptions::default()
            .with_x_tolerance(1e-12)
            .with_max_boxes(2048);

        let roots = interval_newton_nd_all(domain, opts, f, jac).unwrap();

        assert_eq!(roots.len(), 3, "expected all 3 latch roots, got: {roots:?}");
        assert!(
            roots.iter().all(RootBoxStatus::is_unique),
            "all 3 latch operating points must be certified Unique: {roots:?}"
        );

        // Verify symmetric high/low states and exact metastable origin (0, 0)!
        let mut v_star = 0.995_f64;

        for _ in 0..30 {
            v_star = (3.0 * v_star).tanh();
        }

        assert!(roots[0].bounds()[0].contains(-v_star));
        assert!(roots[0].bounds()[1].contains(-v_star));
        assert!(roots[1].bounds()[0].contains(0.0));
        assert!(roots[1].bounds()[1].contains(0.0));
        assert!(roots[2].bounds()[0].contains(v_star));
        assert!(roots[2].bounds()[1].contains(v_star));

        for r in &roots {
            assert!(r.max_width().unwrap() <= 1e-11);
        }
    }

    #[test]
    fn certifies_all_4_circle_hyperbola_roots_and_empty_root_free_system() {
        // x^2 + y^2 - 4 = 0, x * y - 1 = 0
        // 4 roots: (±a, ±b) where a = (sqrt(6) + sqrt(2))/2, b = (sqrt(6) - sqrt(2))/2.
        let c4 = Interval::point(4.0_f64).unwrap();
        let c2 = Interval::point(2.0_f64).unwrap();

        let f = |x: &[Interval<f64>; 2]| -> [Interval<f64>; 2] {
            [
                x[0].square() + x[1].square() - c4,
                x[0] * x[1] - Interval::ONE,
            ]
        };
        let jac = |x: &[Interval<f64>; 2]| -> [[Interval<f64>; 2]; 2] {
            [[c2 * x[0], c2 * x[1]], [x[1], x[0]]]
        };

        let domain = [
            Interval::from_bounds(-3.0, 3.0).unwrap(),
            Interval::from_bounds(-3.0, 3.0).unwrap(),
        ];
        let opts = IntervalNewtonOptions::default().with_x_tolerance(1e-12);
        let roots = interval_newton_nd_all(domain, opts, f, jac).unwrap();

        assert_eq!(roots.len(), 4, "got roots: {roots:?}");
        assert!(roots.iter().all(RootBoxStatus::is_unique));

        let a = f64::midpoint(6.0_f64.sqrt(), 2.0_f64.sqrt());
        let b = (6.0_f64.sqrt() - 2.0_f64.sqrt()) * 0.5;
        let expected = [(-a, -b), (-b, -a), (b, a), (a, b)];

        for (r, &(ex, ey)) in roots.iter().zip(&expected) {
            assert!(
                r.bounds()[0].contains(ex),
                "missed x={ex} in {:?}",
                r.bounds()
            );
            assert!(
                r.bounds()[1].contains(ey),
                "missed y={ey} in {:?}",
                r.bounds()
            );
        }

        // Also test TaylorModel wrapper on the exact same coupled system!
        let tm_roots = interval_newton_nd_taylor::<f64, 2, 2>(
            domain,
            opts,
            |v| {
                let c4_tm = MultiTaylorModel::constant(4.0).unwrap();
                let c1_tm = MultiTaylorModel::constant(1.0).unwrap();
                [
                    &(&(&v[0] * &v[0]) + &(&v[1] * &v[1])) - &c4_tm,
                    &(&v[0] * &v[1]) - &c1_tm,
                ]
            },
            jac,
        )
        .unwrap();

        assert_eq!(tm_roots.len(), 4);
        assert!(tm_roots.iter().all(RootBoxStatus::is_unique));

        // Root-free system x^2 + y^2 + 1 = 0, x - y = 0 -> certified empty!
        let empty = interval_newton_nd_all(
            domain,
            opts,
            |x| [x[0].square() + x[1].square() + Interval::ONE, x[0] - x[1]],
            |x| [[c2 * x[0], c2 * x[1]], [Interval::ONE, -Interval::ONE]],
        )
        .unwrap();

        assert!(empty.is_empty());
    }

    #[test]
    fn certifies_all_8_roots_of_3d_coupled_nonlinear_system() {
        // 3D coupled polynomial system:
        //   x0^2 - 1 + 0.1 * x1 = 0
        //   x1^2 - 1 + 0.1 * x2 = 0
        //   x2^2 - 1 + 0.1 * x0 = 0
        // Has exactly 8 isolated simple roots near (±1, ±1, ±1).
        let eps = Interval::point(0.1_f64).unwrap();
        let c2 = Interval::point(2.0_f64).unwrap();

        let f = |x: &[Interval<f64>; 3]| -> [Interval<f64>; 3] {
            [
                x[0].square() - Interval::ONE + eps * x[1],
                x[1].square() - Interval::ONE + eps * x[2],
                x[2].square() - Interval::ONE + eps * x[0],
            ]
        };
        let jac = |x: &[Interval<f64>; 3]| -> [[Interval<f64>; 3]; 3] {
            [
                [c2 * x[0], eps, Interval::ZERO],
                [Interval::ZERO, c2 * x[1], eps],
                [eps, Interval::ZERO, c2 * x[2]],
            ]
        };

        let domain = [Interval::from_bounds(-2.0, 2.0).unwrap(); 3];
        let opts = IntervalNewtonOptions::default()
            .with_x_tolerance(1e-11)
            .with_max_boxes(4096);
        let roots = interval_newton_nd_all(domain, opts, f, jac).unwrap();

        assert_eq!(roots.len(), 8, "expected 8 3D roots, got {}", roots.len());
        assert!(roots.iter().all(RootBoxStatus::is_unique));

        // Verify every certified box's midpoint has residual < 1e-10.
        for r in &roots {
            let m = [
                r.bounds()[0].midpoint().unwrap(),
                r.bounds()[1].midpoint().unwrap(),
                r.bounds()[2].midpoint().unwrap(),
            ];
            assert!((m[0] * m[0] - 1.0 + 0.1 * m[1]).abs() < 1e-10);
            assert!((m[1] * m[1] - 1.0 + 0.1 * m[2]).abs() < 1e-10);
            assert!((m[2] * m[2] - 1.0 + 0.1 * m[0]).abs() < 1e-10);
        }
    }

    #[test]
    fn hansen_sengupta_div_split_and_unique_skip_work_cleanly() {
        // Decoupled quadratic system on [-2, 2]^2 where 0 ∈ M_ii on the initial box
        // (m = (0, 0), F(m) = (-1, -1), J(X) = diag(2*[-2,2], 2*[-2,2])):
        // Hansen–Sengupta `div_split` immediately splits BOTH axes in a single sweep
        // into disjoint quadrants and isolates all 4 roots (±1, ±1) without misses!
        let c2 = Interval::point(2.0_f64).unwrap();
        let domain = [
            Interval::from_bounds(-2.0, 2.0).unwrap(),
            Interval::from_bounds(-2.0, 2.0).unwrap(),
        ];

        let mut box_evals_after_unique_box = 0_usize;
        let single_root_dom = [
            Interval::from_bounds(0.95, 1.05).unwrap(),
            Interval::from_bounds(0.95, 1.05).unwrap(),
        ];
        let opts = IntervalNewtonOptions::default().with_x_tolerance(1e-14);

        // On a small box around (1, 1), step 1 certifies Unique (1 box eval), and all
        // subsequent quadratic refinement steps MUST skip f(x) box evaluation!
        let one_root = interval_newton_nd_core(
            single_root_dom,
            opts,
            |x, kind| {
                if matches!(kind, EvalKind::Box) {
                    box_evals_after_unique_box += 1;
                }
                [x[0].square() - Interval::ONE, x[1].square() - Interval::ONE]
            },
            |x| [[c2 * x[0], Interval::ZERO], [Interval::ZERO, c2 * x[1]]],
        )
        .unwrap();

        assert_eq!(one_root.len(), 1);
        assert!(one_root[0].is_unique());
        assert_eq!(
            box_evals_after_unique_box, 1,
            "expected exactly 1 box eval of f(x) before uniqueness skips subsequent f(x) evals"
        );

        // Verify full [-2, 2]^2 split produces all 4 unique roots (±1, ±1).
        let four_roots = interval_newton_nd_all(
            domain,
            opts,
            |x| [x[0].square() - Interval::ONE, x[1].square() - Interval::ONE],
            |x| [[c2 * x[0], Interval::ZERO], [Interval::ZERO, c2 * x[1]]],
        )
        .unwrap();

        assert_eq!(four_roots.len(), 4);
        assert!(four_roots.iter().all(RootBoxStatus::is_unique));

        for (r, &(ex, ey)) in
            four_roots
                .iter()
                .zip(&[(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)])
        {
            assert!(r.bounds()[0].contains(ex) && r.bounds()[1].contains(ey));
        }
    }
}
