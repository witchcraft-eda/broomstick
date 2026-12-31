#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

#[cfg(feature = "compress")]
#[doc = include_str!("../docs/compress.md")]
pub mod compress {
    #[doc(inline)]
    pub use broomstick_compress::*;
}

#[cfg(feature = "core")]
#[doc = include_str!("../docs/core.md")]
pub mod core {
    #[doc(inline)]
    pub use broomstick_core::*;
}

#[cfg(feature = "complex")]
#[doc = include_str!("../docs/complex.md")]
pub mod complex {
    #[doc(inline)]
    pub use broomstick_complex::*;
}

#[cfg(feature = "differentiation")]
#[doc = include_str!("../docs/differentiation.md")]
pub mod differentiation {
    #[doc(inline)]
    pub use broomstick_differentiation::*;
}

#[cfg(feature = "exact")]
#[doc = include_str!("../docs/exact.md")]
pub mod exact {
    #[doc(inline)]
    pub use broomstick_exact::*;
}

#[cfg(feature = "interpolation")]
#[doc = include_str!("../docs/interpolation.md")]
pub mod interpolation {
    #[doc(inline)]
    pub use broomstick_interpolation::*;
}

#[cfg(feature = "interval")]
#[doc = include_str!("../docs/interval.md")]
pub mod interval {
    #[doc(inline)]
    pub use broomstick_interval::*;
}

#[cfg(feature = "quadrature")]
#[doc = include_str!("../docs/quadrature.md")]
pub mod quadrature {
    #[doc(inline)]
    pub use broomstick_quadrature::*;
}

#[cfg(feature = "roots")]
#[doc = include_str!("../docs/roots.md")]
pub mod roots {
    #[doc(inline)]
    pub use broomstick_roots::*;
}

#[cfg(feature = "simd")]
#[doc = include_str!("../docs/simd.md")]
pub mod simd {
    #[doc(inline)]
    pub use broomstick_simd::*;
}

#[cfg(feature = "stats")]
#[doc = include_str!("../docs/stats.md")]
pub mod stats {
    #[doc(inline)]
    pub use broomstick_stats::*;
}

#[cfg(feature = "sum")]
#[doc = include_str!("../docs/sum.md")]
pub mod sum {
    #[doc(inline)]
    pub use broomstick_sum::*;
}

#[cfg(feature = "views")]
#[doc = include_str!("../docs/views.md")]
pub mod views {
    #[doc(inline)]
    pub use broomstick_views::*;
}

#[cfg(feature = "core")]
pub use self::core::*;

#[cfg(feature = "complex")]
pub use complex::{Complex, Complex32, Complex64};

#[cfg(feature = "interval")]
pub use interval::Interval;

/// Commonly used traits and core types for convenient glob imports.
pub mod prelude {
    #[cfg(feature = "core")]
    pub use crate::core::{
        Arithmetic, BranchlessMask, BranchlessReal, Conjugate, DoubleDouble, DoubleSingle,
        Elementary, Field, Float, Magnitude, One, Real, Scalar, Scaled, Zero,
    };

    #[cfg(feature = "exact")]
    pub use crate::exact::QuadDouble;

    #[cfg(feature = "sum")]
    pub use crate::sum::SumExt;

    #[cfg(feature = "complex")]
    pub use crate::complex::{Complex, Complex32, Complex64};

    #[cfg(feature = "differentiation")]
    pub use crate::differentiation::{Dual, HyperDual, Jet, ReverseTape, Taylor};

    #[cfg(feature = "interval")]
    pub use crate::interval::{Interval, TaylorModel};

    #[cfg(all(feature = "interval", feature = "alloc"))]
    pub use crate::interval::MultiTaylorModel;

    #[cfg(feature = "views")]
    pub use crate::views::{MatrixView, MatrixViewMut, VectorView, VectorViewMut};
}
