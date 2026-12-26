//! Certified domain-reduction and second-order pruning kernels for [`super`]:
//! - Baumann/Hansen 1D quadratic domain reduction on [`MultiTaylorModel`] polynomials,
//! - First-order monotonicity face-pruning against outer domain bounds,
//! - Second-order non-convexity rejection (1×1 diagonal and 2×2 Hessian principal minors),
//! - Reduced-dimension Hansen–Sengupta Gauss–Seidel Krawczyk contraction on free
//!   interior axes (both full-interior boxes and pinned boundary faces).
#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::multi_taylor::SeparableQuadratic;
use crate::{Interval, Split};

/// Outcome of pruning a candidate sub-box (zero, one, or multiple disjoint sub-boxes).
pub(super) enum PruneOutcome<const D: usize> {
    Empty,
    One([Interval<f64>; D]),
    Many(Vec<[Interval<f64>; D]>),
}

/// Extract box midpoint coordinates.
pub(super) fn box_midpoint<const D: usize>(b: &[Interval<f64>; D]) -> Option<[f64; D]> {
    let mut mid = [0.0_f64; D];

    for (axis, iv) in b.iter().enumerate() {
        mid[axis] = iv.midpoint()?;
    }

    Some(mid)
}

/// Baumann / Hansen 1D quadratic domain reduction on the separable linear and
/// pure-quadratic terms of a [`crate::MultiTaylorModel`] over `b`, discarding
/// any sub-region of `t_j in [-1, 1]` certified to satisfy `f(x) > best_upper`.
///
/// Returns `None` if the entire box `b` is mathematically proved to lie strictly
/// above `best_upper`, or `Some(reduced)` with `reduced ⊆ b` containing every
/// point in `b` where `f(x) <= best_upper`.
pub(super) fn quadratic_domain_reduce<const D: usize, const ORD: usize>(
    b: &[Interval<f64>; D],
    parts: &SeparableQuadratic<f64, D>,
    best_upper: f64,
) -> Option<[Interval<f64>; D]> {
    if ORD == 0 || !best_upper.is_finite() {
        return Some(*b);
    }

    let (Ok(c0_iv), Ok(best_iv)) = (Interval::point(parts.c0), Interval::point(best_upper)) else {
        return Some(*b);
    };
    let Ok(two) = Interval::point(2.0_f64) else {
        return Some(*b);
    };
    let Ok(four) = Interval::point(4.0_f64) else {
        return Some(*b);
    };

    let mut out = *b;

    for axis in 0..D {
        let (Some(b_lo), Some(b_hi)) = (b[axis].lower(), b[axis].upper()) else {
            return None;
        };

        if b_lo == b_hi {
            continue;
        }

        let Some(mid) = b[axis].midpoint() else {
            continue;
        };
        let Ok(mid_iv) = Interval::point(mid) else {
            continue;
        };
        let centered = b[axis] - mid_iv;
        let Some(rad) = centered.magnitude() else {
            continue;
        };

        if rad <= 0.0 || !rad.is_finite() {
            continue;
        }

        let Ok(rad_iv) = Interval::point(rad) else {
            continue;
        };

        // Certified enclosure of all terms other than c0 + c1[axis] * t + c2[axis] * t^2.
        let mut rest_j = parts.rest_iv;

        for (k, &iv_k) in parts.axis_iv.iter().enumerate() {
            if k != axis {
                rest_j += iv_k;
            }
        }

        let r_lo = rest_j.lower()?;

        if !r_lo.is_finite() {
            continue;
        }

        let Ok(r_lo_iv) = Interval::point(r_lo) else {
            continue;
        };
        let c_full = (c0_iv + r_lo_iv) - best_iv;
        let c_lo = c_full.lower()?;

        if !c_lo.is_finite() {
            continue;
        }

        let a = if ORD >= 2 { parts.c2[axis] } else { 0.0 };
        let b_lin = parts.c1[axis];

        let (Ok(a_iv), Ok(b_iv), Ok(c_iv)) = (
            Interval::point(a),
            Interval::point(b_lin),
            Interval::point(c_lo),
        ) else {
            continue;
        };

        let (t_lo, t_hi) = if a == 0.0 {
            if b_lin == 0.0 {
                if c_lo > 0.0 {
                    return None;
                }

                continue;
            } else if b_lin > 0.0 {
                let Ok(q) = (-c_iv).checked_div(b_iv) else {
                    continue;
                };
                let Some(hi) = q.upper() else {
                    continue;
                };

                if hi < -1.0 {
                    return None;
                }

                (-1.0, hi.min(1.0))
            } else {
                let Ok(q) = (-c_iv).checked_div(b_iv) else {
                    continue;
                };
                let Some(lo) = q.lower() else {
                    continue;
                };

                if lo > 1.0 {
                    return None;
                }

                (lo.max(-1.0), 1.0)
            }
        } else if a > 0.0 {
            // Convex quadratic a t^2 + b t + c <= 0 -> closed interval [r1, r2].
            let disc = b_iv.square() - four * a_iv * c_iv;
            let Some(d_hi) = disc.upper() else {
                continue;
            };

            if d_hi < 0.0 {
                return None;
            }

            if !d_hi.is_finite() {
                continue;
            }

            let Ok(d_hi_iv) = Interval::point(d_hi.max(0.0)) else {
                continue;
            };
            let Ok(s_iv) = d_hi_iv.sqrt() else {
                continue;
            };
            let Some(s_hi_val) = s_iv.upper() else {
                continue;
            };
            let Ok(s_hi) = Interval::point(s_hi_val) else {
                continue;
            };
            let two_a = two * a_iv;
            let Ok(r1_iv) = (-b_iv - s_hi).checked_div(two_a) else {
                continue;
            };
            let Ok(r2_iv) = (-b_iv + s_hi).checked_div(two_a) else {
                continue;
            };
            let (Some(r1), Some(r2)) = (r1_iv.lower(), r2_iv.upper()) else {
                continue;
            };

            if r2 < -1.0 || r1 > 1.0 {
                return None;
            }

            let lo = r1.max(-1.0);
            let hi = r2.min(1.0);

            if lo > hi {
                return None;
            }

            (lo, hi)
        } else {
            // Concave quadratic a t^2 + b t + c <= 0 -> exterior (-inf, r1] U [r2, +inf).
            let disc = b_iv.square() - four * a_iv * c_iv;
            let Some(d_lo) = disc.lower() else {
                continue;
            };

            if d_lo <= 0.0 || !d_lo.is_finite() {
                continue;
            }

            let Ok(d_lo_iv) = Interval::point(d_lo) else {
                continue;
            };
            let Ok(s_iv) = d_lo_iv.sqrt() else {
                continue;
            };
            let Some(s_lo_val) = s_iv.lower() else {
                continue;
            };
            let Ok(s_lo) = Interval::point(s_lo_val) else {
                continue;
            };
            let two_a = two * a_iv;
            let Ok(r1_iv) = (-b_iv + s_lo).checked_div(two_a) else {
                continue;
            };
            let Ok(r2_iv) = (-b_iv - s_lo).checked_div(two_a) else {
                continue;
            };
            let (Some(r1_hi), Some(r2_lo)) = (r1_iv.upper(), r2_iv.lower()) else {
                continue;
            };

            if r1_hi >= r2_lo {
                continue;
            }

            if r1_hi < -1.0 && r2_lo > 1.0 {
                return None;
            } else if r1_hi < -1.0 {
                (r2_lo.max(-1.0), 1.0)
            } else if r2_lo > 1.0 {
                (-1.0, r1_hi.min(1.0))
            } else {
                continue;
            }
        };

        if t_lo > -1.0 || t_hi < 1.0 {
            let Ok(t_iv) = Interval::from_bounds(t_lo, t_hi) else {
                continue;
            };
            let mapped = mid_iv + rad_iv * t_iv;
            let inter = out[axis].intersection(mapped);

            if inter.is_empty() {
                return None;
            }

            out[axis] = inter;
        }
    }

    Some(out)
}

/// Invert the leading `k × k` (`1 <= k <= D`) submatrix of `mat` in `f64`
/// for reduced-dimension Krawczyk preconditioning without heap allocations.
fn invert_submatrix_f64<const D: usize>(mat: &[[f64; D]; D], k: usize) -> Option<[[f64; D]; D]> {
    if k == 0 || k > D {
        return None;
    }

    let mut a = *mat;
    let mut inv = [[0.0_f64; D]; D];
    let mut max_entry = 0.0_f64;

    for (i, row) in a.iter().enumerate().take(k) {
        inv[i][i] = 1.0;

        for &entry in row.iter().take(k) {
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

    for col in 0..k {
        let mut piv_row = col;
        let mut piv_val = a[col][col].abs();

        for (r, row) in a.iter().enumerate().take(k).skip(col + 1) {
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

        for entry in &mut a[col][col..k] {
            *entry *= inv_piv;
        }

        for entry in &mut inv[col][..k] {
            *entry *= inv_piv;
        }

        for r in 0..k {
            if r == col {
                continue;
            }

            let factor = a[r][col];

            if factor == 0.0 {
                continue;
            }

            for c in col..k {
                a[r][c] -= factor * a[col][c];
            }

            for c in 0..k {
                inv[r][c] -= factor * inv[col][c];
            }
        }
    }

    for row in inv.iter().take(k) {
        if row.iter().take(k).any(|v| !v.is_finite()) {
            return None;
        }
    }

    Some(inv)
}

/// Apply rigorous first-order monotonicity pruning to `b` against the outer domain `root`.
/// Returns `None` if `b` is proved to contain NO global minimizer of `root`, or
/// `Some(pruned_box)` (possibly collapsed onto one or more boundary faces).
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

/// Whether `b_iv` lies strictly inside the topological interior of `root_iv`.
#[inline]
fn is_axis_strict_interior(b_iv: Interval<f64>, root_iv: Interval<f64>) -> bool {
    let (Some(bl), Some(bu), Some(rl), Some(ru)) =
        (b_iv.lower(), b_iv.upper(), root_iv.lower(), root_iv.upper())
    else {
        return false;
    };

    rl < bl && bu < ru
}

/// Combined first-order monotonicity face-pruning, second-order PSD non-convexity
/// rejection (1×1 diagonal and 2×2 principal minors), and reduced-dimension
/// Hansen–Sengupta Gauss–Seidel Krawczyk contraction on free strictly-interior axes.
pub(super) fn krawczyk_stationary_prune<const D: usize, G, H>(
    root: &[Interval<f64>; D],
    b: [Interval<f64>; D],
    grad_iv: &mut G,
    hess_iv: &mut H,
) -> PruneOutcome<D>
where
    G: FnMut(&[Interval<f64>; D]) -> [Interval<f64>; D],
    H: FnMut(&[Interval<f64>; D]) -> [[Interval<f64>; D]; D],
{
    let g = grad_iv(&b);

    let Some(mut pruned) = monotonicity_prune_min(root, b, &g) else {
        return PruneOutcome::Empty;
    };

    // If monotonicity collapsed one or more axes onto boundary faces, re-evaluate
    // the gradient on the lower-dimensional face to cascade further face/corner collapses.
    if pruned != b {
        let g2 = grad_iv(&pruned);

        let Some(p2) = monotonicity_prune_min(root, pruned, &g2) else {
            return PruneOutcome::Empty;
        };

        pruned = p2;
    }

    let mut free_axes = [0_usize; D];
    let mut is_free = [false; D];
    let mut num_free = 0_usize;

    for axis in 0..D {
        if is_axis_strict_interior(pruned[axis], root[axis]) {
            free_axes[num_free] = axis;
            is_free[axis] = true;
            num_free += 1;
        }
    }

    if num_free == 0 {
        return PruneOutcome::One(pruned);
    }

    let h_box = hess_iv(&pruned);

    // 1×1 principal-minor non-convexity check on every free interior axis: H_ii >= 0 required.
    for &i in &free_axes[..num_free] {
        if let Some(hi) = h_box[i][i].upper()
            && hi < 0.0
        {
            return PruneOutcome::Empty;
        }
    }

    // 2×2 principal-minor non-convexity check on every pair of free axes:
    // H_ii * H_jj - H_ij^2 >= 0 required for PSD reduced Hessian (rejects saddle regions!).
    for a in 0..num_free {
        let i = free_axes[a];

        for &j in &free_axes[(a + 1)..num_free] {
            let hij_inter = h_box[i][j].intersection(h_box[j][i]);
            let hij_sq = if hij_inter.is_empty() {
                h_box[i][j] * h_box[j][i]
            } else {
                hij_inter.square()
            };
            let minor2 = h_box[i][i] * h_box[j][j] - hij_sq;

            if let Some(hi) = minor2.upper()
                && hi < 0.0
            {
                return PruneOutcome::Empty;
            }
        }
    }

    // Reduced-dimension Hansen–Sengupta Gauss–Seidel contraction on free axes.
    let Some(mid) = box_midpoint(&pruned) else {
        return PruneOutcome::One(pruned);
    };
    let mut mid_box = [Interval::ZERO; D];

    for i in 0..D {
        let Ok(pt) = Interval::point(mid[i]) else {
            return PruneOutcome::One(pruned);
        };
        mid_box[i] = pt;
    }

    let g_mid = grad_iv(&mid_box);

    // Effective gradient at mid accounting for any unpinned non-free boundary axes:
    // g_eff[a] = g_i(m) + sum_{k not free} H_{i,k}(X) * (X_k - m_k).
    // For pinned boundary faces produced by monotonicity pruning, X_k == m_k so dx_k == 0.
    let mut g_eff = [Interval::ZERO; D];

    for (a, &i) in free_axes[..num_free].iter().enumerate() {
        let mut acc = g_mid[i];

        for k in 0..D {
            if !is_free[k] {
                let dx_k = pruned[k] - mid_box[k];

                if dx_k != Interval::ZERO {
                    acc += h_box[i][k] * dx_k;
                }
            }
        }

        g_eff[a] = acc;
    }

    // Build preconditioner Y ≈ H_{S, S}(m)^{-1} on the reduced free-axis submatrix.
    let mut y_iv = [[Interval::ZERO; D]; D];

    if num_free == 1 {
        let i = free_axes[0];
        let h0 = h_box[i][i].midpoint().unwrap_or(0.0);
        let y0 = if h0.abs() > 1e-14 && h0.is_finite() {
            1.0 / h0
        } else {
            1.0
        };
        let Ok(pt) = Interval::point(y0) else {
            return PruneOutcome::One(pruned);
        };
        y_iv[0][0] = pt;
    } else {
        let mut h_mid_sub = [[0.0_f64; D]; D];

        for (a, &i) in free_axes[..num_free].iter().enumerate() {
            for (b_idx, &j) in free_axes[..num_free].iter().enumerate() {
                let Some(m) = h_box[i][j].midpoint() else {
                    return PruneOutcome::One(pruned);
                };
                h_mid_sub[a][b_idx] = m;
            }
        }

        let Some(y_f64) = invert_submatrix_f64(&h_mid_sub, num_free) else {
            return PruneOutcome::One(pruned);
        };

        for a in 0..num_free {
            for b_idx in 0..num_free {
                let Ok(pt) = Interval::point(y_f64[a][b_idx]) else {
                    return PruneOutcome::One(pruned);
                };
                y_iv[a][b_idx] = pt;
            }
        }
    }

    // Form preconditioned reduced system: b_rhs = Y * g_eff, M = Y * H_{S, S}(X).
    let mut b_rhs = [Interval::ZERO; D];
    let mut m_mat = [[Interval::ZERO; D]; D];

    for a in 0..num_free {
        let mut yg = Interval::ZERO;

        for c in 0..num_free {
            yg += y_iv[a][c] * g_eff[c];
        }

        b_rhs[a] = yg;

        for (b_idx, &j) in free_axes[..num_free].iter().enumerate() {
            let mut yh = Interval::ZERO;

            for (c, &k_ax) in free_axes[..num_free].iter().enumerate() {
                yh += y_iv[a][c] * h_box[k_ax][j];
            }

            m_mat[a][b_idx] = yh;
        }
    }

    // Hansen–Sengupta Gauss–Seidel contraction updating `cur` in-place and splitting
    // via `Interval::div_split` when `0 ∈ M_{aa}`.
    let mut cur = pruned;
    let mut splits: Vec<[Interval<f64>; D]> = Vec::new();
    let mut cur_alive = true;

    for (a, &i) in free_axes[..num_free].iter().enumerate() {
        let mut sum = b_rhs[a];

        for (b_idx, &j) in free_axes[..num_free].iter().enumerate() {
            if b_idx == a {
                continue;
            }

            sum += m_mat[a][b_idx] * (cur[j] - mid_box[j]);
        }

        let rhs = -sum;

        match rhs.div_split(m_mat[a][a]) {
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

    if splits.is_empty() {
        if cur_alive {
            PruneOutcome::One(cur)
        } else {
            PruneOutcome::Empty
        }
    } else {
        if cur_alive {
            splits.push(cur);
        }

        PruneOutcome::Many(splits)
    }
}
