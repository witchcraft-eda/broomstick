//! Locate a segment and apply its boundary policy for curves and grids.

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Magnitude as _};

use super::cubic::evaluate_hermite;
use super::{Boundary, Error, Samples, lerp, secant};

#[derive(Copy, Clone, Default)]
pub(super) struct Cell {
    pub(super) i: usize,
    pub(super) h: f64,
    pub(super) clamped: bool,
    // Relative distance from the nearer endpoint, in [0, 0.5].
    t: f64,
    from_right: bool,
    extension: Option<Extension>,
}

// Outside the domain, keep the query and the nearest endpoint. A relative
// coordinate can overflow even when extending the identity function.
#[derive(Copy, Clone)]
struct Extension {
    x: f64,
    endpoint: f64,
}

impl Extension {
    fn evaluate(self, value: f64, slope: f64) -> f64 {
        let offset = self.x - self.endpoint;

        if offset.is_finite() {
            offset.mul_add(slope, value)
        } else {
            // The terms have the same sign, so accumulate into the
            // endpoint value before adding the second contribution.
            self.x
                .mul_add(slope, (-self.endpoint).mul_add(slope, value))
        }
    }
}

impl Cell {
    fn interior(i: usize, start: f64, end: f64, x: f64) -> Self {
        let h = end - start;
        let left = x - start;
        let right = end - x;

        // Computing 1 - t after division can turn an interior point into a knot.
        Self {
            i,
            t: left.min(right) / h,
            from_right: right < left,
            h,
            clamped: false,
            extension: None,
        }
    }

    pub(super) fn linear(self, a: f64, b: f64) -> f64 {
        let (near, far) = if self.from_right { (b, a) } else { (a, b) };
        let Some(extension) = self.extension else {
            return lerp(near, far, self.t);
        };

        if a == b {
            return a;
        }

        let slope = secant(a, b, self.h);

        if !slope.is_normal() {
            // The value may be representable even when the slope isn't.
            let distance = (extension.x - extension.endpoint).abs() / self.h;

            if distance.is_finite() {
                return lerp(near, far, -distance);
            }
        }

        extension.evaluate(near, slope)
    }

    #[inline]
    pub(super) fn unit_pair(self) -> (f64, f64) {
        if self.from_right {
            (1. - self.t, self.t)
        } else {
            (self.t, 1. - self.t)
        }
    }

    #[inline]
    pub(super) fn extension_offset(self) -> Option<f64> {
        self.extension.map(|ext| ext.x - ext.endpoint)
    }

    #[inline]
    pub(super) fn cubic<const SLOPE: bool, const CLAMP: bool>(
        self,
        a: f64,
        b: f64,
        m: f64,
        k: f64,
    ) -> (f64, f64) {
        if let Some(extension) = self.extension {
            let (value, slope) = if self.from_right { (b, k) } else { (a, m) };
            return (extension.evaluate(value, slope), slope);
        }

        let (value, slope) = if self.from_right {
            // Reversing the parameter reverses both tangents and the derivative.
            let (value, slope) = evaluate_hermite::<SLOPE>(self.t, self.h, b, a, -k, -m);
            (value, -slope)
        } else {
            evaluate_hermite::<SLOPE>(self.t, self.h, a, b, m, k)
        };

        // A shape-preserving segment stays between its endpoint values.
        // Unconstrained splines (CLAMP = false) may legitimately overshoot.
        let value = if CLAMP {
            value.clamp(a.min(b), a.max(b))
        } else {
            value
        };

        (value, if self.clamped { 0. } else { slope })
    }
}

#[inline]
pub(super) fn locate<const N: usize>(
    source: &impl Samples<N>,
    axis: usize,
    x: f64,
    hint: &mut usize,
) -> Result<Cell, Error> {
    if !x.is_finite() {
        return Err(Error::NonFinite);
    }

    // A hit on the half-open segment needs no boundary handling. The
    // right endpoint stays open so periodic seams and knot slopes work.
    let last = source.count(axis) - 1;
    let i = *hint;

    if i < last {
        let start = source.knot(axis, i);
        let end = source.knot(axis, i + 1);

        if x >= start && x < end {
            return Ok(Cell::interior(i, start, end, x));
        }

        // Sequential sampling often advances or retreats by just one segment.
        if x >= end && i + 1 < last {
            let next = source.knot(axis, i + 2);

            if x < next {
                *hint = i + 1;
                return Ok(Cell::interior(i + 1, end, next, x));
            }
        } else if x < start && i > 0 {
            let prev = source.knot(axis, i - 1);

            if x >= prev {
                *hint = i - 1;
                return Ok(Cell::interior(i - 1, prev, start, x));
            }
        }
    }

    let cell = find_cell(source, axis, x, last)?;
    *hint = cell.i;
    Ok(cell)
}

fn find_cell<const N: usize>(
    source: &impl Samples<N>,
    axis: usize,
    mut x: f64,
    last: usize,
) -> Result<Cell, Error> {
    let boundary = source.boundary(axis);
    let at = |i| source.knot(axis, i);
    let (lo, hi) = (at(0), at(last));
    let mut clamped = false;
    let mut extension = None;

    if x < lo || x > hi || (x == hi && boundary == Boundary::Periodic) {
        match boundary {
            Boundary::Reject => return Err(Error::Outside),
            Boundary::Clamp => {
                x = x.clamp(lo, hi);
                clamped = true;
            }
            Boundary::Linear => {
                let endpoint = x.clamp(lo, hi);
                extension = Some(Extension { x, endpoint });
                x = endpoint;
            }
            Boundary::Periodic => {
                // Reducing x - lo directly can erase the origin even if the
                // subtraction is finite. The upper seam always maps to lo.
                let span = hi - lo;
                x = if x == hi {
                    lo
                } else {
                    let phase = rem_euclid_positive(x, span) - rem_euclid_positive(lo, span);
                    lo + rem_euclid_positive(phase, span)
                };

                if !x.is_finite() {
                    return Err(Error::NonFinite);
                }

                if x >= hi {
                    x = lo;
                }
            }
        }
    }

    // Keep the iteration count independent of the query. If the range
    // has odd length, the two halves share their middle candidate.
    let mut left = 0;
    let mut count = last;

    while count > 1 {
        let half = count / 2;
        let mid = left + half;

        if at(mid) <= x {
            left = mid;
        }

        count -= half;
    }

    Ok(Cell {
        clamped,
        extension,
        ..Cell::interior(left, at(left), at(left + 1), x)
    })
}

#[inline]
fn rem_euclid_positive(x: f64, span: f64) -> f64 {
    let r = x % span;

    if r < 0.0 { r + span } else { r }
}
