#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]
#![deny(missing_docs)]
#![forbid(unsafe_code)]

//! Owned curves and grids keep their original samples. Cubic curves allocate
//! one slope per knot during construction. Sampling uses no heap storage.
//! For typed or externally owned tables, implement [`Samples`] and use
//! [`Curve::from_data`] or [`Grid::from_data`].

extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

use alloc::vec::Vec;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Arithmetic as _;

mod bicubic;
mod bspline;
mod cell;
pub mod chebfun;
mod chebyshev;
#[cfg(feature = "complex")]
mod complex;
mod cubic;
mod curve;
mod dense_output;
pub mod gp;
mod grid;
mod logarithmic;
mod monotone_nd;
pub mod rational;
mod spline;
mod surrogate;
mod trig;
#[cfg(feature = "complex")]
mod vector_aaa;

pub use bicubic::BicubicGrid;
pub use bspline::{BSplineCurve, BSplineSurface, NurbsCurve};
pub use chebfun::{
    ChebFun1D, ChebFun2D, RobinBc, solve_bvp_1d, solve_bvp_2d, solve_nonlinear_bvp_1d,
};
pub use chebyshev::ChebyshevCurve;
#[cfg(feature = "complex")]
pub use complex::{ComplexCurve, ComplexInterpolation};
pub use cubic::{clamp_hermite_slopes, hermite, makima_slopes, pchip_slopes};
pub use curve::{Curve, Segment};
pub use dense_output::{CrossingDirection, DenseOutputPoly};
pub use gp::{
    FidelityObservations, GaussianProcess, GpFitOptions, GpKernel, GpLmlGradient, GpPrediction,
    GpPredictionWithGradient, GpWorkspace, GradientEnhancedGp, MultiFidelityFitOptions,
    MultiFidelityGek, MultiFidelityLmlGradient, SparseGp, SparseGpMethod, SparseGpWorkspace,
    select_inducing_farthest,
};
pub use grid::Grid;
pub use logarithmic::{LogCurve, LogScale, log_linear, log_log, log_ratio};
pub use monotone_nd::{
    MonotoneBicubicGrid, MonotoneQuadricubicGrid, MonotoneTricubicGrid, SparseChebyshevGrid,
};
pub use rational::{AaaApproximant, AaaOptions, PoleResidue, PoleResidueModel, StabilityPolicy};
#[cfg(feature = "complex")]
pub use rational::{
    ComplexAaaApproximant, PoleInit, StateSpaceModel, VectorFitting, VectorFittingOptions,
    VectorFittingWorkspace,
};
pub use spline::SplineBoundary;
pub use surrogate::{RbfInterpolator, RbfKernel};
pub use trig::{FourierDiff, TrigCurve};
#[cfg(feature = "complex")]
pub use vector_aaa::{
    MatrixPoleResidueModel, PassivityMode, PassivityReport, VectorAaaApproximant,
};

/// An invalid table or a failed lookup. Axis and sample indices start at zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// An axis has too few knots to form a segment.
    #[error("axis {axis} needs at least two knots, got {count}")]
    TooFewKnots {
        /// Axis being validated.
        axis: usize,
        /// Number of supplied knots.
        count: usize,
    },
    /// A knot is infinite or NaN.
    #[error("knot {index} on axis {axis} is not finite")]
    NonFiniteKnot {
        /// Axis being validated.
        axis: usize,
        /// Offending knot.
        index: usize,
    },
    /// A knot repeats or precedes its predecessor.
    #[error("knot {index} on axis {axis} must exceed the preceding knot")]
    NonIncreasing {
        /// Axis being validated.
        axis: usize,
        /// Second knot of the invalid pair.
        index: usize,
    },
    /// Subtracting the first knot from the last overflows.
    #[error("span of axis {axis} exceeds the finite f64 range")]
    AxisTooWide {
        /// Axis being validated.
        axis: usize,
    },
    /// A logarithmic coordinate must be positive.
    #[error("logarithmic interpolation requires a positive first knot")]
    NonPositiveKnot,
    /// The number of dimensions or their product is unrepresentable.
    #[error("invalid grid dimensions or sample count overflow")]
    Shape,
    /// The flattened buffer does not match the grid.
    #[error("expected {expected} samples, got {actual}")]
    SampleCount {
        /// Product of the axis lengths.
        expected: usize,
        /// Number of supplied samples.
        actual: usize,
    },
    /// A stored value is infinite or NaN.
    #[error("sample {index} is not finite")]
    NonFiniteSample {
        /// Index in the flattened buffer.
        index: usize,
    },
    /// An argument or computed result was infinite or NaN.
    #[error("non-finite argument or result")]
    NonFinite,
    /// The argument lies outside the permitted domain.
    #[error("argument outside table domain")]
    Outside,
    /// Opposite faces of a periodic axis disagree.
    #[error("periodic axis {axis} requires equal samples at indices {first} and {last}")]
    OpenSeam {
        /// Periodic axis.
        axis: usize,
        /// Index on its first face.
        first: usize,
        /// Corresponding index on its last face.
        last: usize,
    },
}

/// How to handle coordinates outside the sampled axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Boundary {
    /// Report an error outside the sampled range.
    Reject,
    /// Hold the endpoint value constant beyond each end.
    Clamp,
    /// Extend the endpoint tangent linearly.
    Linear,
    /// Wrap over the full axis span. The two endpoint samples must agree.
    Periodic,
}

/// Interpolation between adjacent knots on a curve.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Interpolation {
    /// Join knots with straight line segments.
    Linear,
    /// Use piecewise cubic Hermite polynomials with shape-preserving PCHIP slopes ($C^1$).
    MonotoneCubic,
    /// Use piecewise cubic Hermite polynomials with Modified Akima (`makima`) slopes ($C^1$).
    ///
    /// Smoothly blends local secants while suppressing overshoot near flat plateaus
    /// and sharp transitions.
    Makima,
    /// Use a global $C^2$ cubic spline with the requested endpoint boundary condition.
    ///
    /// On a [`Boundary::Periodic`] axis, periodic $C^2$ continuity is enforced
    /// automatically (nonfinite clamped slopes are still rejected).
    CubicSpline(SplineBoundary),
}

/// Reusable hint. All indices are checked against the current grid on use.
#[derive(Clone, Copy, Debug)]
pub struct Cursor<const N: usize = 1>([usize; N]);

impl<const N: usize> Default for Cursor<N> {
    fn default() -> Self {
        Self([0; N])
    }
}

/// A rectilinear axis. Construction of a curve or grid validates its knots.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Axis {
    /// Finite coordinates in strictly increasing order.
    pub knots: Vec<f64>,
    /// Lookup behavior outside the axis.
    pub boundary: Boundary,
}

impl Axis {
    /// Collect knots and a boundary policy. The interpolant validates both.
    pub fn new(knots: Vec<f64>, boundary: Boundary) -> Self {
        Self { knots, boundary }
    }
}

/// An immutable sample source. The last axis varies fastest. Implement this
/// for typed data to keep a single copy of the input and convert on access.
/// Counts, knots and values must stay fixed for the lifetime of the interpolant.
pub trait Samples<const N: usize> {
    /// Number of knots on one axis.
    fn count(&self, axis: usize) -> usize;

    /// Boundary policy for one axis.
    fn boundary(&self, axis: usize) -> Boundary;

    /// Coordinate of the indexed knot.
    fn knot(&self, axis: usize, index: usize) -> f64;

    /// Length of the flattened value buffer.
    fn sample_count(&self) -> usize;

    /// Sample at a flattened index, with the last axis varying fastest.
    fn value(&self, index: usize) -> f64;
}

/// A borrowed rectilinear axis. Construction of a curve or grid validates its knots.
#[derive(Clone, Copy, Debug)]
pub struct SliceAxis<'a> {
    /// Finite coordinates in strictly increasing order.
    pub knots: &'a [f64],
    /// Lookup behavior outside the axis.
    pub boundary: Boundary,
}

impl<'a> SliceAxis<'a> {
    /// Pair borrowed knots with a boundary policy. The interpolant validates both.
    pub const fn new(knots: &'a [f64], boundary: Boundary) -> Self {
        Self { knots, boundary }
    }
}

/// Borrowed samples for a curve or grid without copying the backing slices.
#[derive(Clone, Copy, Debug)]
pub struct SliceData<'a, const N: usize> {
    /// One borrowed knot sequence per coordinate.
    pub axes: [SliceAxis<'a>; N],
    /// Borrowed sample values, with the last axis varying fastest.
    pub values: &'a [f64],
}

impl<const N: usize> Samples<N> for SliceData<'_, N> {
    fn count(&self, a: usize) -> usize {
        self.axes[a].knots.len()
    }

    fn boundary(&self, a: usize) -> Boundary {
        self.axes[a].boundary
    }

    fn knot(&self, a: usize, i: usize) -> f64 {
        self.axes[a].knots[i]
    }

    fn sample_count(&self) -> usize {
        self.values.len()
    }

    fn value(&self, i: usize) -> f64 {
        self.values[i]
    }
}

#[cfg(feature = "serde")]
mod axes_serde {
    use core::fmt;

    use serde::de::{IgnoredAny, SeqAccess, Visitor};
    use serde::ser::SerializeSeq;
    use serde::{Deserializer, Serializer};

    use super::Axis;

    pub(super) fn serialize<S: Serializer, const N: usize>(
        axes: &[Axis; N],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(N))?;

        for axis in axes {
            seq.serialize_element(axis)?;
        }

        seq.end()
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>, const N: usize>(
        deserializer: D,
    ) -> Result<[Axis; N], D::Error> {
        struct AxesVisitor<const N: usize>;

        impl<'de, const N: usize> Visitor<'de> for AxesVisitor<N> {
            type Value = [Axis; N];

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "an array of {N} axes")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut items: [Option<Axis>; N] = core::array::from_fn(|_| None);

                for (index, slot) in items.iter_mut().enumerate() {
                    let Some(value) = seq.next_element()? else {
                        return Err(serde::de::Error::invalid_length(index, &self));
                    };

                    *slot = Some(value);
                }

                if seq.next_element::<IgnoredAny>()?.is_some() {
                    return Err(serde::de::Error::invalid_length(N + 1, &self));
                }

                Ok(items.map(|slot| slot.expect("every slot populated above")))
            }
        }

        deserializer.deserialize_seq(AxesVisitor::<N>)
    }
}

/// Owned samples for a curve or grid.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Data<const N: usize> {
    /// One knot sequence per coordinate.
    #[cfg_attr(feature = "serde", serde(with = "axes_serde"))]
    pub axes: [Axis; N],
    /// Sample values, with the last axis varying fastest.
    pub values: Vec<f64>,
}

impl<const N: usize> Samples<N> for Data<N> {
    fn count(&self, a: usize) -> usize {
        self.axes[a].knots.len()
    }

    fn boundary(&self, a: usize) -> Boundary {
        self.axes[a].boundary
    }

    fn knot(&self, a: usize, i: usize) -> f64 {
        self.axes[a].knots[i]
    }

    fn sample_count(&self) -> usize {
        self.values.len()
    }

    fn value(&self, i: usize) -> f64 {
        self.values[i]
    }
}

fn validate_knots(axis: usize, count: usize, knot: impl Fn(usize) -> f64) -> Result<(), Error> {
    if count < 2 {
        return Err(Error::TooFewKnots { axis, count });
    }

    let first = knot(0);
    if !first.is_finite() {
        return Err(Error::NonFiniteKnot { axis, index: 0 });
    }

    let mut previous = first;

    for index in 1..count {
        let current = knot(index);
        if !current.is_finite() {
            return Err(Error::NonFiniteKnot { axis, index });
        }

        if current <= previous {
            return Err(Error::NonIncreasing { axis, index });
        }

        previous = current;
    }

    if !(previous - first).is_finite() {
        return Err(Error::AxisTooWide { axis });
    }

    Ok(())
}

fn validate_values(
    expected: usize,
    actual: usize,
    value: impl Fn(usize) -> f64,
) -> Result<(), Error> {
    if actual != expected {
        return Err(Error::SampleCount { expected, actual });
    }

    if let Some(index) = (0..actual).find(|&i| !value(i).is_finite()) {
        return Err(Error::NonFiniteSample { index });
    }

    Ok(())
}

fn validate<const N: usize>(data: &impl Samples<N>) -> Result<(), Error> {
    if N == 0 || N >= usize::BITS as usize {
        return Err(Error::Shape);
    }

    let mut expected = 1usize;

    for axis in 0..N {
        let count = data.count(axis);
        validate_knots(axis, count, |i| data.knot(axis, i))?;
        expected = expected.checked_mul(count).ok_or(Error::Shape)?;
    }

    validate_values(expected, data.sample_count(), |i| data.value(i))?;

    // Check seams only after validating the flattened buffer and its values.
    let mut stride = 1;
    for axis in (0..N).rev() {
        let size = stride * data.count(axis);

        if data.boundary(axis) == Boundary::Periodic {
            for start in (0..expected).step_by(size) {
                for j in 0..stride {
                    let first = start + j;
                    let last = first + (size - stride);

                    if data.value(first) != data.value(last) {
                        return Err(Error::OpenSeam { axis, first, last });
                    }
                }
            }
        }

        stride = size;
    }

    Ok(())
}

fn finite(value: f64) -> Result<f64, Error> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Error::NonFinite)
    }
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    if t == 0. || a == b {
        return a;
    }

    if t == 1. {
        return b;
    }

    if a.is_sign_negative() != b.is_sign_negative() {
        (1. - t) * a + t * b
    } else if t <= 0.5 {
        t.mul_add(b - a, a)
    } else {
        (t - 1.).mul_add(b - a, b)
    }
}

fn secant(a: f64, b: f64, h: f64) -> f64 {
    let delta = b - a;

    if delta.is_finite() {
        delta / h
    } else {
        b / h - a / h
    }
}
