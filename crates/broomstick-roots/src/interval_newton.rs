//! Certified 1D Interval Newton root finding and branch-and-bound isolation.
//!
//! Uses outward-rounded interval enclosures and extended IEEE 1788 division
//! ([`Interval::div_split`]) to mathematically certify:
//! - **Non-existence** (empty result): proved that no zero exists in `domain`.
//! - **Existence & uniqueness** ([`RootStatus::Unique`]): proved via the
//!   Interval Newton / Brouwer–Miranda theorem ($0 \notin F'(X)$ and
//!   $N(X) \subseteq X$) that `box` contains a unique simple zero of $f$.
//! - **Possible root** ([`RootStatus::Possible`]): zero cannot be ruled out
//!   (for example at a multiple/touching root or when the tolerance stops
//!   subdivision).

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use broomstick_core::Float;
use broomstick_interval::{EnclosureScalar, Interval, Split};

/// Certification status of a root enclosure returned by Interval Newton.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootStatus<F: EnclosureScalar> {
    /// Mathematically certified (via $0 \notin F'(X)$ and $N(X) \subseteq X$)
    /// to contain a unique simple zero of $f$.
    Unique(Interval<F>),
    /// Cannot be excluded as root-free (e.g., multiple root, zero derivative
    /// at the root, or stopped at the width tolerance).
    Possible(Interval<F>),
}

impl<F: EnclosureScalar> RootStatus<F> {
    /// Return the enclosing interval.
    #[inline]
    pub const fn interval(&self) -> Interval<F> {
        match *self {
            Self::Unique(iv) | Self::Possible(iv) => iv,
        }
    }

    /// Whether existence and uniqueness of the root inside this box are certified.
    #[inline]
    #[must_use]
    pub const fn is_unique(&self) -> bool {
        matches!(self, Self::Unique(_))
    }
}

/// Configuration for [`interval_newton`] and [`interval_newton_all`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntervalNewtonOptions<F> {
    /// Stop contracting or bisecting a box once its width is at most `x_tolerance`.
    /// Defaults to `0.0` (contract down to machine-adjacent bounds).
    pub x_tolerance: F,
    /// Maximum number of Newton contraction iterations per call (single-root)
    /// or per branch-and-bound loop step.
    pub max_iterations: usize,
    /// Maximum number of active/output boxes allowed during branch-and-bound
    /// in [`interval_newton_all`].
    pub max_boxes: usize,
}

impl<F: Float> Default for IntervalNewtonOptions<F> {
    fn default() -> Self {
        Self {
            x_tolerance: F::ZERO,
            max_iterations: 200,
            max_boxes: 4096,
        }
    }
}

impl<F: Float> IntervalNewtonOptions<F> {
    /// Set the width stopping tolerance.
    #[must_use]
    pub fn with_x_tolerance(mut self, tolerance: F) -> Self {
        self.x_tolerance = tolerance;
        self
    }

    /// Set the iteration limit.
    #[must_use]
    pub fn with_max_iterations(mut self, limit: usize) -> Self {
        self.max_iterations = limit;
        self
    }

    /// Set the maximum number of worklist/output boxes in [`interval_newton_all`].
    #[must_use]
    pub fn with_max_boxes(mut self, limit: usize) -> Self {
        self.max_boxes = limit;
        self
    }
}

/// Failure modes for certified Interval Newton solvers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum IntervalNewtonError {
    /// The initial search interval was empty or unbounded.
    #[error("interval Newton requires a nonempty bounded search interval")]
    InvalidDomain,
    /// Options contained a negative/non-finite tolerance or zero limit.
    #[error(
        "interval Newton options must specify a finite nonnegative tolerance and nonzero limits"
    )]
    InvalidOptions,
    /// The branch-and-bound worklist exceeded `max_boxes`.
    #[error("interval Newton exceeded the box limit ({limit})")]
    BoxLimitExceeded {
        /// Configured box limit.
        limit: usize,
    },
    /// The iteration budget ended before reaching the requested tolerance.
    #[error("interval Newton exceeded the iteration limit ({limit})")]
    IterationLimitExceeded {
        /// Configured iteration limit.
        limit: usize,
    },
}

fn validate<F: Float + EnclosureScalar>(
    domain: Interval<F>,
    options: IntervalNewtonOptions<F>,
) -> Result<(), IntervalNewtonError> {
    if !domain.is_bounded() {
        return Err(IntervalNewtonError::InvalidDomain);
    }

    if !options.x_tolerance.is_finite()
        || options.x_tolerance < F::ZERO
        || options.max_iterations == 0
        || options.max_boxes == 0
    {
        return Err(IntervalNewtonError::InvalidOptions);
    }

    Ok(())
}

enum StepOutcome<F: EnclosureScalar> {
    /// Proved no zero exists in the box.
    Empty,
    /// Single narrowed (or unchanged) box, with updated uniqueness certification.
    One {
        next: Interval<F>,
        certified_unique: bool,
        contracted: bool,
    },
    /// Extended division split the box into two disjoint candidate boxes.
    Two(Interval<F>, Interval<F>),
}

fn newton_step<F: Float + EnclosureScalar>(
    x: Interval<F>,
    already_unique: bool,
    f: &mut impl FnMut(Interval<F>) -> Interval<F>,
    df: &mut impl FnMut(Interval<F>) -> Interval<F>,
) -> StepOutcome<F> {
    let fx = f(x);

    if !fx.contains_zero() {
        return StepOutcome::Empty;
    }

    let Some(mid) = x.midpoint() else {
        return StepOutcome::One {
            next: x,
            certified_unique: already_unique,
            contracted: false,
        };
    };

    let Ok(m_iv) = Interval::point(mid) else {
        return StepOutcome::One {
            next: x,
            certified_unique: already_unique,
            contracted: false,
        };
    };

    let fm = f(m_iv);
    let dfx = df(x);

    match fm.div_split(dfx) {
        Split::Empty => StepOutcome::Empty,
        Split::One(q) => {
            let n_box = m_iv - q;
            let next = x.intersection(n_box);

            if next.is_empty() {
                return StepOutcome::Empty;
            }

            // Brouwer/Miranda/Alefeld-Herzberger criterion: if 0 ∉ F'(X) and
            // N(X) ⊆ X (with N(X) bounded), then X contains a unique zero of f.
            let newly_unique = !dfx.contains_zero() && n_box.is_bounded() && n_box.is_subset_of(x);
            let contracted = next != x;

            StepOutcome::One {
                next,
                certified_unique: already_unique || newly_unique,
                contracted,
            }
        }
        Split::Two(q1, q2) => {
            let left = x.intersection(m_iv - q1);
            let right = x.intersection(m_iv - q2);

            match (!left.is_empty(), !right.is_empty()) {
                (false, false) => StepOutcome::Empty,
                (true, false) => StepOutcome::One {
                    next: left,
                    certified_unique: already_unique,
                    contracted: left != x,
                },
                (false, true) => StepOutcome::One {
                    next: right,
                    certified_unique: already_unique,
                    contracted: right != x,
                },
                (true, true) => StepOutcome::Two(left, right),
            }
        }
    }
}

fn within_tolerance<F: Float + EnclosureScalar>(x: Interval<F>, tol: F) -> bool {
    x.width().is_some_and(|w| w <= tol)
}

/// Zero-allocation certified 1D Interval Newton solver on a single bounded box.
///
/// Repeatedly applies $X_{k+1} = X_k \cap (m_k - F(m_k) \oslash F'(X_k))$
/// without branching:
/// - Returns `Ok(None)` when `domain` is mathematically proved to contain no zero.
/// - Returns `Ok(Some(RootStatus::Unique(box)))` when $0 \notin F'(X)$ and
///   $N(X) \subseteq X$ certifies existence and uniqueness of a single root in `box`.
/// - Returns `Ok(Some(RootStatus::Possible(box)))` when contraction stops at a
///   multi-branch split (`0 ∈ F'(X)` with two non-empty sub-boxes), fixed point,
///   or tolerance without certifying uniqueness. Use [`interval_newton_all`] to
///   isolate all roots across multi-root boxes.
///
/// # Errors
///
/// Returns [`IntervalNewtonError::InvalidDomain`] if `domain` is empty or
/// unbounded, [`IntervalNewtonError::InvalidOptions`] if options are invalid,
/// or [`IntervalNewtonError::IterationLimitExceeded`] if `max_iterations` is
/// exhausted before contraction stabilizes or reaches `x_tolerance`.
pub fn interval_newton<F: Float + EnclosureScalar>(
    domain: Interval<F>,
    options: IntervalNewtonOptions<F>,
    mut f: impl FnMut(Interval<F>) -> Interval<F>,
    mut df: impl FnMut(Interval<F>) -> Interval<F>,
) -> Result<Option<RootStatus<F>>, IntervalNewtonError> {
    validate(domain, options)?;

    let mut x = domain;
    let mut unique = false;

    for _ in 0..options.max_iterations {
        match newton_step(x, unique, &mut f, &mut df) {
            StepOutcome::Empty => return Ok(None),
            StepOutcome::Two(_, _) => {
                return Ok(Some(if unique {
                    RootStatus::Unique(x)
                } else {
                    RootStatus::Possible(x)
                }));
            }
            StepOutcome::One {
                next,
                certified_unique,
                contracted,
            } => {
                x = next;
                unique = certified_unique;

                if !contracted || within_tolerance(x, options.x_tolerance) {
                    return Ok(Some(if unique {
                        RootStatus::Unique(x)
                    } else {
                        RootStatus::Possible(x)
                    }));
                }
            }
        }
    }

    Err(IntervalNewtonError::IterationLimitExceeded {
        limit: options.max_iterations,
    })
}

/// Branch-and-bound certified 1D Interval Newton solver isolating **all** zeros
/// of `f` inside a compact box `domain`.
///
/// Uses [`Interval::div_split`] whenever $0 \in F'(X)$ splits the Newton image
/// into two disjoint sub-boxes, and [`Interval::bisect`] when contraction stalls.
///
/// - An empty returned `Vec` mathematically certifies that **no zero exists**
///   in `domain`.
/// - Each [`RootStatus::Unique`] entry certifies a unique simple zero inside
///   its interval.
/// - Each [`RootStatus::Possible`] entry encloses any multiple, touching, or
///   tolerance-limited candidate root; overlapping `Possible` boxes (such as a
///   double root straddling a bisection midpoint) are coalesced into their hull.
///
/// Returned boxes are sorted in ascending order of their lower endpoints.
///
/// # Errors
///
/// Rejects invalid domains/options and fails with
/// [`IntervalNewtonError::BoxLimitExceeded`] or
/// [`IntervalNewtonError::IterationLimitExceeded`] if the search budget is
/// exhausted.
#[cfg(feature = "alloc")]
pub fn interval_newton_all<F: Float + EnclosureScalar>(
    domain: Interval<F>,
    options: IntervalNewtonOptions<F>,
    mut f: impl FnMut(Interval<F>) -> Interval<F>,
    mut df: impl FnMut(Interval<F>) -> Interval<F>,
) -> Result<Vec<RootStatus<F>>, IntervalNewtonError> {
    validate(domain, options)?;

    let mut stack: Vec<(Interval<F>, bool)> = Vec::new();
    let mut results: Vec<RootStatus<F>> = Vec::new();
    let mut steps = 0usize;
    let total_step_budget = options
        .max_iterations
        .saturating_mul(options.max_boxes.max(1));

    stack.push((domain, false));

    while let Some((mut x, mut unique)) = stack.pop() {
        let mut local_iters = 0usize;

        loop {
            if steps >= total_step_budget {
                return Err(IntervalNewtonError::IterationLimitExceeded {
                    limit: options.max_iterations,
                });
            }

            steps += 1;
            local_iters += 1;

            match newton_step(x, unique, &mut f, &mut df) {
                StepOutcome::Empty => break,
                StepOutcome::Two(left, right) => {
                    if stack.len() + results.len() + 2 > options.max_boxes {
                        return Err(IntervalNewtonError::BoxLimitExceeded {
                            limit: options.max_boxes,
                        });
                    }

                    // Push right first so LIFO pops left first (ascending order).
                    stack.push((right, false));
                    stack.push((left, false));
                    break;
                }
                StepOutcome::One {
                    next,
                    certified_unique,
                    contracted,
                } => {
                    x = next;
                    unique = certified_unique;

                    // If certified unique, finish contracting until tolerance or fixed point.
                    if unique && (!contracted || within_tolerance(x, options.x_tolerance)) {
                        results.push(RootStatus::Unique(x));
                        break;
                    }

                    if !unique && within_tolerance(x, options.x_tolerance) {
                        results.push(RootStatus::Possible(x));
                        break;
                    }

                    // If contraction stalled (or local Newton loop made slow progress
                    // without certifying uniqueness), bisect to separate roots.
                    if !contracted || (!unique && local_iters >= options.max_iterations) {
                        if let Some((left, right)) = x.bisect() {
                            if stack.len() + results.len() + 2 > options.max_boxes {
                                return Err(IntervalNewtonError::BoxLimitExceeded {
                                    limit: options.max_boxes,
                                });
                            }

                            stack.push((right, false));
                            stack.push((left, false));
                        } else {
                            results.push(if unique {
                                RootStatus::Unique(x)
                            } else {
                                RootStatus::Possible(x)
                            });
                        }

                        break;
                    }
                }
            }
        }
    }

    results.sort_by(|a, b| {
        let la = a.interval().lower().unwrap_or(F::NEG_INFINITY);
        let lb = b.interval().lower().unwrap_or(F::NEG_INFINITY);

        la.partial_cmp(&lb).unwrap_or(core::cmp::Ordering::Equal)
    });

    // Coalesce overlapping Possible boxes (e.g. a double root at a bisection midpoint)
    // and drop a Possible box that sits entirely inside an adjacent Unique box.
    let mut merged: Vec<RootStatus<F>> = Vec::with_capacity(results.len());

    for item in results {
        if let Some(last) = merged.last_mut() {
            let a = last.interval();
            let b = item.interval();

            if a.overlaps(b) {
                match (*last, item) {
                    (RootStatus::Possible(_), RootStatus::Possible(_)) => {
                        *last = RootStatus::Possible(a.hull(b));
                        continue;
                    }
                    (RootStatus::Unique(_), RootStatus::Possible(_)) if b.is_subset_of(a) => {
                        continue;
                    }
                    (RootStatus::Possible(_), RootStatus::Unique(_)) if a.is_subset_of(b) => {
                        *last = item;
                        continue;
                    }
                    _ => {}
                }
            }
        }

        merged.push(item);
    }

    Ok(merged)
}

#[cfg(test)]
mod tests {
    use broomstick_interval::Interval;

    use super::*;

    #[test]
    fn certifies_unique_root_and_empty_root_free_domain() {
        let f = |x: Interval<f64>| x.square() - Interval::from_bounds(2.0, 2.0).unwrap();
        let df = |x: Interval<f64>| Interval::from_bounds(2.0, 2.0).unwrap() * x;

        let domain = Interval::from_bounds(1.0, 2.0).unwrap();
        let opts = IntervalNewtonOptions::default().with_x_tolerance(1e-14);
        let root = interval_newton(domain, opts, f, df).unwrap().unwrap();

        assert!(root.is_unique());
        assert!(root.interval().contains(2.0_f64.sqrt()));
        assert!(root.interval().width().unwrap() <= 1e-14);

        // Root-free domain [2, 3] is certified empty.
        let empty = interval_newton(Interval::from_bounds(2.0, 3.0).unwrap(), opts, f, df).unwrap();

        assert!(empty.is_none());

        // Single-box solver returns Possible when domain straddles x = 0 with two roots.
        let both = interval_newton(Interval::from_bounds(-2.0, 2.0).unwrap(), opts, f, df)
            .unwrap()
            .unwrap();

        assert!(!both.is_unique());
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn interval_newton_all_isolates_multiple_simple_and_double_roots() {
        // (x + 2)(x - 1)(x - 3) = x^3 - 2x^2 - 5x + 6
        let f = |x: Interval<f64>| {
            let x2 = x.square();
            let c2 = Interval::point(2.0).unwrap();
            let c5 = Interval::point(5.0).unwrap();
            let c6 = Interval::point(6.0).unwrap();

            x * x2 - c2 * x2 - c5 * x + c6
        };
        let df = |x: Interval<f64>| {
            let c3 = Interval::point(3.0).unwrap();
            let c4 = Interval::point(4.0).unwrap();
            let c5 = Interval::point(5.0).unwrap();

            c3 * x.square() - c4 * x - c5
        };

        let opts = IntervalNewtonOptions::default().with_x_tolerance(1e-12);
        let roots =
            interval_newton_all(Interval::from_bounds(-4.0, 5.0).unwrap(), opts, f, df).unwrap();

        assert_eq!(roots.len(), 3, "got roots: {roots:?}");
        assert!(roots.iter().all(RootStatus::is_unique));
        assert!(roots[0].interval().contains(-2.0));
        assert!(roots[1].interval().contains(1.0));
        assert!(roots[2].interval().contains(3.0));

        // Double root (x - 1.5)^2: cannot certify Unique (f'(1.5) = 0), yields tight Possible box.
        let f_dbl = |x: Interval<f64>| (x - Interval::point(1.5).unwrap()).square();
        let df_dbl =
            |x: Interval<f64>| Interval::point(2.0).unwrap() * (x - Interval::point(1.5).unwrap());

        let dbl_opts = IntervalNewtonOptions::default().with_x_tolerance(1e-6);
        let dbl_roots = interval_newton_all(
            Interval::from_bounds(0.0, 3.0).unwrap(),
            dbl_opts,
            f_dbl,
            df_dbl,
        )
        .unwrap();

        assert_eq!(dbl_roots.len(), 1, "got double roots: {dbl_roots:?}");
        assert!(!dbl_roots[0].is_unique());
        assert!(dbl_roots[0].interval().contains(1.5));
        assert!(dbl_roots[0].interval().width().unwrap() <= 4e-6);

        // Strictly positive function x^2 + 1 is proved root-free.
        let no_roots = interval_newton_all(
            Interval::from_bounds(-10.0, 10.0).unwrap(),
            opts,
            |x| x.square() + Interval::ONE,
            |x| Interval::point(2.0).unwrap() * x,
        )
        .unwrap();

        assert!(no_roots.is_empty());

        // Works in f32 as well.
        let roots32 = interval_newton_all(
            Interval::from_bounds(-3.0_f32, 3.0).unwrap(),
            IntervalNewtonOptions::default().with_x_tolerance(1e-5_f32),
            |x| x.square() - Interval::point(2.0_f32).unwrap(),
            |x| Interval::point(2.0_f32).unwrap() * x,
        )
        .unwrap();

        assert_eq!(roots32.len(), 2);
        assert!(roots32.iter().all(RootStatus::is_unique));
        assert!(roots32[0].interval().contains(-2.0_f32.sqrt()));
        assert!(roots32[1].interval().contains(2.0_f32.sqrt()));
    }
}
