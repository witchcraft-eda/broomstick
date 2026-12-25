# Changelog

All notable changes to the Broomstick workspace are documented in this file.

## [0.2.0]

### Added
- **Facade (`broomstick`)**:
  - Added `#![no_std]` support with `default = ["std", "core"]` and optional `alloc` / `exact` feature forwarding across all 10 component crates.
  - Added `broomstick::prelude` for common traits and types (`Float`, `DoubleDouble`, `DoubleSingle`, `Scaled`, `SumExt`, `Complex`, `Dual`, `Jet`, `HyperDual`, `Interval`, `MatrixView`, `VectorView`).
  - Wired workspace `serde` across `core`, `sum`, `complex`, `differentiation`, `interpolation`, `interval`, and `views`, plus cross-feature forwarding (`roots` + `interval`/`complex`, `differentiation` + `complex`, `interpolation` + `complex`).
  - Added complete `crates.io` package metadata (`readme`, `categories`, `keywords`, `exclude`) across all 11 manifests.
  - Added external verification & conformance suites (`tests/differential.rs`, `tests/ulp_audit.rs`, `tests/c99_annex_g.rs`, `tests/interval_ieee1788.rs`, `tests/quadpack_toms748.rs`), reproducible 100-digit oracle generator (`scripts/generate_oracles.py`), and mathematical proof notes under `docs/proofs/`.
- **`broomstick-core`**:
  - Added `#![no_std]` support (`default = ["std"]`, optional `alloc` and `serde`) with modular pure-Rust IEEE-754 math fallbacks (`no_std_math/`), prescaled Dekker `mul_add`, and 119-bit Cody–Waite / 128-bit Payne–Hanek trig reduction audited to 0–2 ULP (`f64`) / 0 ULP (`f32`) up to `f64::MAX`.
  - Fixed `Elementary::atanh` under `std` to fold odd symmetry, eliminating `std::f64::atanh`'s `0.5 * ln(2)` accuracy loss near `-1`.
  - Added `special` module (`erf`, `erfc`, `erfcx`, `erfinv`, `erfcinv`, `lgamma`, `tgamma`, `ln_beta`, `normal_cdf`, `normal_inv_cdf`), audited to 0–1 ULP (`f64`) and 0 ULP (`f32`).
  - Added `DoubleDouble` ~105-bit elementary functions (`sqrt`, `exp`, `exp_m1`, `ln`, `ln_1p`, `sin_cos`, `sin`, `cos`, `atan`, `atan2`, `hypot`, `powi`) with `ieee_add` and subnormal preservation, plus `DoubleSingle` (`f32` pair, ~48-bit EFTs).
  - Added `poly` module with `horner`, `horner_with_deriv`, `compensated_horner`, `eval_with_deriv`, `chebyshev_eval`, `chebyshev_eval_with_deriv`, `chebyshev_eval_on`, `chebyshev_eval_with_deriv_on`, `quadratic_roots`, and `cubic_roots`.
  - Added `ProductBounds` for branch-free safe-band detection in product reductions.
- **`broomstick-sum`**:
  - Added `#![no_std]` support (`default = ["std"]`), optional `serde`, `pub type Error = LengthMismatch`, and `ExactSum` (`DoubleDouble`-backed `SumAlgorithm`) + zero-alloc Ogita–Rump–Oishi `dot2`.
  - Added mergeable extended-range `OnlineStats` and `OnlineCovariance`, plus `Accumulator::merge`, `Extend`, `add_product`, and `ProductAccumulator::merge`.
- **`broomstick-complex`**:
  - Added `#![no_std]` support with zero-allocation `Display`/`LowerExp`/`UpperExp` formatting, safe zero-copy interleaved slice helpers (`as_interleaved_iter`, `write_interleaved`, `read_interleaved`), and full C99 Annex G.5/G.6 conformance (including division by `(±0, ±0)`, `exp(±∞ + i*(±∞|NaN))`, and `tan`/`tanh` edge tables).
  - Added `Complex::new`, assignment operators, borrowed reference ops, `Product` impls, and extended-precision `powf`/`powc`.
- **`broomstick-differentiation`**:
  - Added `#![no_std]` support (`default = ["std"]`, optional `alloc`, `complex`, and `serde`).
  - Added forward-mode automatic differentiation (`Dual<V, D>`, `Jet<F, N>`, `HyperDual<F>`, including `erf`/`erfc`, `atan2`, `hypot`, `gradient`, `jacobian_forward`, `hessian_forward`, and `*_into` variants).
  - Added `complex_step` / `try_complex_step` (under `complex`) and zero-alloc adaptive `richardson` / `try_richardson` extrapolation, alongside generalized finite-difference APIs.
- **`broomstick-interpolation`**:
  - Added `#![no_std]` + `alloc` support and validated `serde` support.
  - Added Modified Akima (`Interpolation::Makima`), C² cubic splines (`Interpolation::CubicSpline` with `Natural`/`NotAKnot`/`Clamped` and periodic C² continuity), spectral barycentric `ChebyshevCurve`, `LogCurve`, `ComplexCurve`, `BicubicGrid`, cursor-accelerated `sample_many_into` (replacing `sample_many` uniformly across all interpolants with ascending & descending O(1) cursor stepping), and root crossings.
- **`broomstick-interval`**:
  - Unlocked `#![no_std]` + `alloc` for `exact` transcendentals (no longer requires `std`), added `Error` alias (`EnclosureError`), `Eq`, `Hash`, `Sum`, `serde`, `contains_zero`, `bisect`, `powi`, `hypot`, `recip`, `abs`, `min`, `max`, `mignitude`, `magnitude`, `radius`, `mul_add`, and IEEE 1788.1 extended `div_split`.
  - Completed full certified `Elementary` parity under `exact`: `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `exp`, `exp_m1`, `exp2`, `ln`, `ln_1p`, `log2`, `log10`, `cbrt`, `powf`.
  - Added `with_nearest` hardware FP-environment scopes on `aarch64` (`FPCR`) and `x86_64` (`MXCSR`), verified across all 4 rounding modes + FTZ/DAZ and panic unwinds.
- **`broomstick-quadrature`**:
  - Added `#![no_std]` + `alloc` support.
  - Added zero-allocation fixed rules (`gauss_legendre_7`, `gauss_legendre_15`, `gauss_legendre_31`, `clenshaw_curtis` + `try_*`), adaptive Gauss–Kronrod (`gauss_kronrod`, `AdaptiveOptions::with_breakpoints` for QUADPACK `QAGP` parity), `tanh_sinh`, improper double-exponential integrators (`integrate_semi_infinite_upper`, `integrate_semi_infinite_lower`, `integrate_infinite`), and composite `simpson`.
- **`broomstick-roots`**:
  - Added `#![no_std]` support (`default = ["std"]`, optional `alloc`, `interval`, `complex`).
  - Added Alefeld–Potra–Shi (`toms748`), safeguarded cubic `halley`, certified 1D Interval Newton (`interval_newton` and branch-and-bound `interval_newton_all` with `RootStatus::{Unique, Possible}`), Aberth–Ehrlich complex polynomial root solver (`poly_roots`, `poly_roots_complex`), auto-bracketing (`bracket_outward`, `scan_brackets`), relative tolerance (`x_rtol`), `Report::bracket`, and bounded 1D minimization (`minimize_brent`).
- **`broomstick-simd`** & **`broomstick-views`**:
  - Added `#![no_std]` support and `pub type Error` aliases (`broomstick-simd::LengthMismatch`, `broomstick-views::ShapeError`).
  - Added bit-identical `x86_64` AVX2+FMA and `wasm32` `simd128` backends alongside `aarch64` NEON and `portable`, plus `prefix_sum_into`, `axpy_into`, `axpby_into`, `fma_into`, `abs_into`, `clamp_into`, `sum_abs`, `max_abs`, and overflow/underflow-safe `norm_l2`.
  - Added `MatrixView{,Mut}::split_quadrants`, `MatrixLayout::packed_row_major`/`packed_col_major`, `From<&[T]>`/`From<&mut [T]>` for vector views, and verified `broomstick-views` under Miri `-Zmiri-strict-provenance`.

## [0.1.0]

- Initial workspace release with `broomstick-core`, `broomstick-sum`, `broomstick-complex`, `broomstick-views`, `broomstick-interpolation`, `broomstick-interval`, `broomstick-quadrature`, `broomstick-roots`, `broomstick-simd`, `broomstick-differentiation`, and the `broomstick` facade crate.
