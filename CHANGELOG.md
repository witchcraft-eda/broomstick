# Changelog

All notable changes to the Broomstick workspace are documented in this file.

## [0.2.0]

### Added
- **Facade (`broomstick`)**:
  - Added `#![no_std]` support with `default = ["std", "core"]` and optional `alloc` feature forwarding across all 10 component crates.
  - Added `broomstick::prelude` for common traits and types (`Float`, `DoubleDouble`, `Scaled`, `SumExt`, `Complex`, `Dual`, `Jet`, `HyperDual`, `Interval`, `MatrixView`, `VectorView`).
  - Wired workspace `serde` across `core`, `sum`, `complex`, `differentiation`, `interpolation`, `interval`, and `views`.
  - Added cross-crate differential verification suite (`tests/differential.rs`).
- **`broomstick-core`**:
  - Added `#![no_std]` support (`default = ["std"]`, optional `alloc` and `serde` for `DoubleDouble`/`Scaled`) with modular pure-Rust IEEE-754 math fallbacks (`no_std_math/`), prescaled Dekker `mul_add`, Payne-Hanek large-angle trig reduction up to `f64::MAX`, and comprehensive `f32`/`f64`/IEEE-special ULP verification suites.
  - Added `poly` module with `horner`, `horner_with_deriv`, `compensated_horner`, `quadratic_roots`, and `cubic_roots`.
  - Added `ProductBounds` for branch-free safe-band detection in product reductions.
  - Added `DoubleDouble` assignment operators, ordering, `abs`, `sqrt`, `Display`/`LowerExp`/`UpperExp` formatting, and `Real`/`Field` trait implementations.
- **`broomstick-sum`**:
  - Added `#![no_std]` support (`default = ["std"]`), optional `serde` for `OnlineStats`/`OnlineCovariance`/`ScaledSum`, and derived `Clone`/`Copy` on summation state types.
  - Added mergeable extended-range `OnlineStats` and `OnlineCovariance`.
  - Added `Accumulator::merge`, `Extend`, `add_product`, and `ProductAccumulator::merge`.
- **`broomstick-complex`**:
  - Added `#![no_std]` support with zero-allocation `Display`/`LowerExp`/`UpperExp` formatting.
  - Added `Complex::new`, assignment operators, borrowed reference ops, `Product` impls, and extended-precision `powf`/`powc`.
- **`broomstick-differentiation`**:
  - Added `#![no_std]` support (`default = ["std"]`, optional `alloc`) and `serde` support for `Dual`, `Jet`, and `HyperDual`.
  - Added forward-mode automatic differentiation: generic `Dual<V, D>`, multi-tangent `Jet<F, N>`, second-order `HyperDual<F>`, `derivative`, `second_derivative`, `gradient`, `jacobian_forward`, `hessian_forward`, and runtime-sized `gradient_into`/`jacobian_forward_into`/`hessian_forward_into`, with overflow/underflow tangent recovery.
  - Generalized finite-difference APIs over `Float`, adding fallible `try_*`, auto-step helpers, and slice/view `directional_into`/`jacobian_into`.
- **`broomstick-interpolation`**:
  - Added `#![no_std]` + `alloc` support (`default = ["std"]`) and validated `serde` support for `Axis`, `Data`, `Curve`, `Grid`, `BicubicGrid`, `LogCurve`, and `ComplexCurve`.
  - Added C² cubic splines (`Interpolation::CubicSpline` with `SplineBoundary::{Natural, NotAKnot, Clamped}`, plus automatic periodic C² continuity on `Boundary::Periodic`).
  - Added `LogCurve`, `ComplexCurve` (under feature `complex`), `BicubicGrid`, `sample_many`, and root crossings (`crossings`, `first_crossing`, `for_each_crossing`).
- **`broomstick-interval`**:
  - Added `#![no_std]` support for core interval arithmetic (`default = ["std", "exact"]`, `no_std` without `exact`), `Error` alias (`EnclosureError`), `Eq`, `Hash`, `Sum`, and `serde`.
  - Added certified elementary functions (`exp`, `exp2`, `ln`, `log2`, `log10`, `powf`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`) verified to 0-ULP exact directed rounding against 1200-digit independent reference fixtures, plus `powi`, `hypot`, `recip`, `abs`, `min`, `max`, `mignitude`, `magnitude`, `radius`, `mul_add`, and extended `div_split`.
  - Added `with_nearest` hardware FP-environment scopes on `aarch64` (`fpcr`) and `x86_64` (`MXCSR`), with cross-architecture register restore and thread-environment tests.
- **`broomstick-quadrature`**:
  - Added `#![no_std]` + `alloc` support (`default = ["std"]`).
  - Added adaptive Gauss-Kronrod (`gauss_kronrod`, `gauss_kronrod_with`, `try_gauss_kronrod`), double-exponential tanh-sinh (`tanh_sinh`, `tanh_sinh_with`, `try_tanh_sinh`), `AdaptiveOptions` builder entry points, and composite Simpson (`simpson`).
- **`broomstick-roots`**:
  - Added `#![no_std]` support (`default = ["std"]`, optional `alloc`), `PartialEq` on options/reports/brackets, and `with_abs_tol`/`with_rel_tol` builder aliases.
  - Added Alefeld-Potra-Shi (`toms748`), auto-bracketing (`bracket_outward`, `scan_brackets`), relative tolerance (`x_rtol`), `Report::bracket`, endpoint-derivative reuse in safeguarded Newton, and bounded 1D minimization (`minimize_brent`, `minimize_brent_with`, `MinimizeOptions::minimize_brent`).
- **`broomstick-simd`** & **`broomstick-views`**:
  - Added `#![no_std]` support (`broomstick-views` with optional `alloc` and validated `serde` for `MatrixLayout`/`MatrixStorage`).
  - Added `MatrixLayout::packed_row_major`/`packed_col_major` and `From<&[T]>`/`From<&mut [T]>` for `VectorView`/`VectorViewMut`.
- **Workspace**:
  - Centralized `[workspace.lints]` in root `Cargo.toml`, added `docs.rs` metadata across feature-gated crates, refreshed all component crate READMEs, added the `sensitivities` differentiation example, and expanded `scripts/check.py` and CI with full `no_std`/`alloc` coverage across the facade and all 10 component crates, `x86_64` release checks, and expanded Miri coverage.

## [0.1.0]

- Initial workspace release with `broomstick-core`, `broomstick-sum`, `broomstick-complex`, `broomstick-views`, `broomstick-interpolation`, `broomstick-interval`, `broomstick-quadrature`, `broomstick-roots`, `broomstick-simd`, `broomstick-differentiation`, and the `broomstick` facade crate.
