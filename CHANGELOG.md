# Changelog

All notable changes to the Broomstick workspace are documented in this file.

## [0.5.0]

### Added
- **`broomstick-core`** (Phase 6 · `BS22`):
  - Added bit-identical cross-ISA `<= 1 ULP` pure-Rust scalar math facade (`broomstick_core::math`: `exp`, `expm1`, `ln`, `ln_1p`, `sin_cos`, `sin`, `cos`, `tanh`, `pow`, `atan2`, `sqrt`, `recip_sqrt`, `limexp`, `softplus` for `f64`/`f32`), sharing single-source FMA polynomials and Payne–Hanek reduction with `broomstick-simd::elem` and certified via a `1.5M`-vector `SHA-256` golden determinism test (`tests/cross_isa_determinism.rs`).
  - Added `#![no_std]` zero-alloc complex special functions (`broomstick_core::special::complex`: `ComplexF64`, `faddeeva`, `cerf`, `cerfc`, `cgamma`, `cln_gamma`, `bessel_j`, `bessel_y`, `hankel_1`, `hankel_2`, `bessel_i`, `bessel_k`) audited against 100-digit oracles across all four quadrants and branch cuts, with lossless `From` bridges to `broomstick_complex::Complex<f64>`.

## [0.4.0]

### Added
- **`broomstick-stats`** (Phase 3 · `BS11`, Phase 4 · `BS15`, Phase 5 · `BS19`–`BS20`):
  - Added publication statistical visualization & contour kernels (`viz` under `alloc`): 1D Gaussian KDE (`kde_1d`, `kde_1d_at`, `select_kde_bandwidth`) with Scott, Silverman, and Sheather–Jones (1991) plug-in selectors; exact Normal/Student-$t$/GPD `qq_plot_points` & `ecdf_bands` with simultaneous Kolmogorov–Smirnov (DKW) envelopes; and exact sub-cell `marching_squares_contours` with Nielson–Hamann Asymptotic Decider saddle disambiguation and zero-leak topological edge stitching.
  - Added Bayesian optimization & active-learning `6σ` acquisition functions (`acquisition`: `#![no_std]` `expected_improvement`, underflow-safe Laplace-CF `log_expected_improvement`, `probability_of_improvement`, `ucb`, `echard_u`, `bichon_eff` / `bichon_eff_scaled` with exact gradients; under `alloc`, `constrained_expected_improvement` / `log_constrained_expected_improvement`, exact 2D/3D `ehvi_2d` / `ehvi_3d` with exact gradients, QMC `qnehvi`, `hypervolume_2d`/`hypervolume_3d`, and `ak_mcs_status`/`select_ak_mcs_batch`/`ak_ss_select_level`).
  - Added extreme-value tail distributions (`Gpd`, `Gev`) with smooth $\xi \to 0$ limits, cancellation-free `sf_quantile` down to $q = 10^{-12}$, and Peaks-Over-Threshold PWM (`fit_pot_pwm`) & Grimshaw profile MLE (`fit_pot_mle`) fitting (`PotFit`).
  - Added continuous distributions (`Beta`, `Gamma`, `Cauchy`, `Laplace`) and `DiscreteDistribution` (`Binomial`, `Poisson`, `Geometric`, `NegativeBinomial`), all audited to `<= 4 ULP` against 140-digit reference oracles.
  - Added global sensitivity & mismatch-contribution Pareto (`sensitivity`: Saltelli/Jansen `sobol_indices`, `sobol_indices_from_samples`, `src_coefficients`, `srrc_coefficients`, `morris_screening`), non-intrusive Polynomial Chaos Expansion (`pce`: `PceModel` with orthonormal `Hermite`/`Legendre` bases, `TotalDegree`/`HyperbolicCross` truncation, QR OLS + analytical LOO MSE, Gaussian-quadrature spectral projection, and exact analytical Sobol indices), and topology-independent chunked deterministic QMC/MC streams (`qmc::ChunkedSampleStream`).
  - Added exact binomial confidence intervals (`clopper_pearson`, `wilson_interval`, `agresti_coull_interval`) and sample-size calculators (`sample_size_zero_failures`, `sample_size_binomial_margin`, `sample_size_cpk`).
  - Added correlated multivariate & copula samplers (`MultivariateNormal`, `MultivariateStudentT`, `GaussianCopula`, `StudentTCopula`, `CorrelationFactor::{Cholesky, LowRankPca}`, `nearest_psd_correlation`, `spearman_to_pearson`, `kendall_to_pearson`, and zero-warm-alloc `sample_correlated_qmc_into`).
  - Added `6σ` rare-event yield engines (`importance_sampling`, `adaptive_importance_sampling`, Au–Beck `subset_simulation`, and `line_sampling`), plus streaming/exact order statistics & normality tests (`P2Quantile`, `quantile_sorted`, `quantile_unsorted`, `average_ranks`, `spearman_correlation`, `kendall_tau_b`, `ks_test_normal`, `anderson_darling_normal`).
- **`broomstick-simd`** (Phase 4 · `BS16`):
  - Added cross-architecture `<= 1 ULP` vectorized elementary math kernels (`elem`: `exp_into`, `expm1_into`, `ln_into`, `ln_1p_into`, `sin_cos_into`, `tanh_into`, `sqrt_into`, `recip_sqrt_into`, `limexp_into`, `softplus_into`) for `f32` and `f64` across `aarch64` NEON, `x86_64` AVX-512F and AVX2+FMA, `wasm32` `simd128`, and `#![forbid(unsafe_code)]` portable fallback, audited against 100-digit oracles in `tests/ulp_audit.rs`.
  - Completed runtime-detected Zen 5 `AVX-512F` kernels for `min_max`, `max_abs`, `sum_abs`, `norm_l2`, and bit-identical 2×4-lane (`f64`) / 4×4-lane (`f32`) `sum_blocked_neumaier` and `dot_blocked_neumaier`, and 2×-unrolled all `AVX-512F` slice transforms (`linear_scale`, `affine`, `axpy`, `axpby`, `fma`, `abs`, `clamp`, `all_finite`).
- **`broomstick-core` & `broomstick-differentiation`** (Phase 3 · `BS12` & Phase 5 · `BS20`):
  - Added `#![no_std]` + `alloc` Wilkinson–Talbot–Heckbert nice-tick engine (`broomstick_core::ticks`: `extended_wilkinson_ticks`, `si_engineering_ticks`, `log_decade_ticks` with `2, 3, 5` or full minor ticks, `symlog_ticks`, and validated `SiPrefix` `serde` round-tripping).
  - Added `#![no_std]` overflow-safe $C^\infty$/$C^2$ compact-model smoothing primitives (`broomstick_core::smooth`: `smooth_abs`, `smooth_abs_zero`, `smooth_max`, `smooth_min`, `smooth_max_lse`, `smooth_min_lse`, `smooth_clamp`, `smooth_step`, `smoother_step`, `smooth_step_sigmoid`, `smooth_exp_lim`, `smooth_sqrt_pos`, `smooth_hyp_clamp`, plus exact 3-derivative `SmoothJet` evaluators).
  - Implemented `Field`, `Conjugate`, `Magnitude`, `Arithmetic`, and `Elementary` for `Taylor<F, N>` so truncated Taylor arithmetic composes seamlessly with generic `Elementary` primitives including `smooth`.
- **`broomstick-roots`** (Phase 3 · `BS12` & Phase 4 · `BS18`):
  - Added zero-warm-alloc QR-safeguarded Anderson acceleration (`AndersonAccelerator`, `anderson_solve`, `AndersonVariant::{TypeI, TypeII}`), safeguarded multi-dimensional Broyden (`broyden_solve`, `BroydenVariant::{Good, Bad}`) and GLL non-monotone damped Newton with LM regularization (`damped_newton_solve`), and zero-warm-alloc Keller pseudo-arclength continuation (`ContinuationStepper`) with automatic fold traversal.
  - Added certified multivariate Interval Newton / Krawczyk (`interval_newton_nd`: `interval_newton_nd_all`, `interval_newton_nd_taylor`, `RootBoxStatus<F, D>` for `D = 2..=6` under `alloc` + `interval`) certifying root exclusion, existence, and uniqueness across all nonlinear operating points in a box (e.g. multistable CMOS latches).
- **`broomstick-interpolation` & Workspace `serde`** (Phase 3 · `BS13`, Phase 4 · `BS17`, Phase 5 · `BS19`):
  - Added Gradient-Enhanced Kriging (`gp::GradientEnhancedGp`), ARD Matérn-3/2 & ARD Matérn-5/2 kernels (`GpKernel::{ArdMatern32, ArdMatern52}`), exact analytical log-marginal-likelihood gradients (`log_marginal_likelihood_gradient`), bounded L-BFGS MLE hyperparameter fitting (`fit_mle`), exact spatial predictive gradients (`predict_with_gradient`), and validated `serde` deserialization for `GaussianProcess` and `GradientEnhancedGp`.
  - Added Nakatsukasa–Sète–Trefethen AAA barycentric rational approximation (`rational::AaaApproximant` and `ComplexAaaApproximant`) with thin-QR + one-sided Jacobi SVD, Lawson minimax IRLS refinement, exact analytic derivatives, Möbius-safeguarded pole-residue extraction (`PoleResidue`, `PoleResidueModel`), rollback-safeguarded Froissart-doublet cleanup, and LHP pole-stability filtering (`StabilityPolicy::{DiscardUnstable, MirrorToLhp}`).
  - Added Set-Valued / Vector AAA shared-pole multi-port rational fitting (`VectorAaaApproximant`, `MatrixPoleResidueModel`) with simultaneous Cauchy QR residue refitting, Hermitian Jacobi passivity verification (`check_passivity`, `PassivityMode::{Scattering, Admittance}`, `PassivityReport`), and weighted convex half-space passivity enforcement (`enforce_passivity`).
  - Added shape-preserving $C^1$ 2D, 3D, and 4D Bernstein–Bézier monotone Hermite tables (`MonotoneBicubicGrid`, `MonotoneTricubicGrid`, `MonotoneQuadricubicGrid` for 4D `gm/Id` LUTs) with optional strict positivity and exact analytic gradients, plus deduplicated 2D–8D Smolyak sparse-grid Chebyshev interpolation (`SparseChebyshevGrid`).
  - Wired validated `serde` serialization & invariant-checking deserialization across all Phase-3/4 types including `Monotone{Bi,Tri,Quadri}cubicGrid`, `SparseChebyshevGrid`, `AaaApproximant`, `ComplexAaaApproximant`, `VectorAaaApproximant`, `PoleResidueModel`, `MatrixPoleResidueModel`, `Gpd`, `Gev`, `MultivariateNormal`, `MultivariateStudentT`, `GaussianCopula`, `StudentTCopula`, `PceModel`, discrete/continuous distributions, `TaylorModel`, and `MultiTaylorModel` (with `no_std + alloc + serde` support).
- **`broomstick-interval`, Proofs & Formal Verification** (Phase 3 · `BS14`, Phase 4 · `BS18`, Phase 5 · `BS21`):
  - Added certified multivariate Taylor Models (`MultiTaylorModel<F, D, ORD>` under `alloc`) with exact $O(D)$ combinatorial monomial indexing, outward-rounded remainder sweeps, centered Lagrange composition (`recip`, `checked_div`, `sqrt`, and under `exact`: `exp`, `ln`, `sin`, `cos`), and box-subdivided Worst-Case Corner Analysis (`enclosure_subdivided`).
  - Expanded `#[cfg(kani)]` harnesses in `broomstick-core` (`smooth` limiting invariants), `broomstick-interval` (`MultiTaylorModel` dependency cancellation & remainder soundness), and `broomstick-roots` (2D Krawczyk contraction and coordinate-exclusion pruning); added 7 `fuzz/` targets (`interval_decimal`, `aaa_rational`, `pot_mle`, `continuation`, `gek`, `ticks`, `marching_squares`) with the reproducible runner `scripts/verify_formal.py`, plus proof notes `docs/proofs/phase3_yield_smooth_and_rational.md`, `docs/proofs/simd_elem_vector_aaa_and_pce.md`, and `docs/proofs/gek_active_learning_and_kde.md`.

## [0.3.0]

- Published Phase-2 workspace baseline (`BS07`–`BS10`): Tier-2 special functions, `broomstick-stats`, `ReverseTape`/`Taylor<F, N>`/sparse coloring, B-splines/NURBS/RBF/GP surrogates, N-D Genz–Malik/Smolyak/QMC cubature, certified 1D `TaylorModel<F, N>`, `#[cfg(kani)]` harnesses, and `docs/proofs/taylor_models_and_special.md`.

## [0.2.0]

### Added
- **Facade (`broomstick`)**:
  - Added `#![no_std]` support with `default = ["std", "core"]` and optional `alloc` / `exact` feature forwarding across all 10 component crates.
  - Added `broomstick::prelude` for common traits and types (`Float`, `DoubleDouble`, `DoubleSingle`, `Scaled`, `SumExt`, `Complex`, `Dual`, `Jet`, `HyperDual`, `Interval`, `MatrixView`, `VectorView`).
  - Wired workspace `serde` across `core`, `sum`, `complex`, `differentiation`, `interpolation`, `interval`, and `views`, plus cross-feature forwarding (`roots` + `interval`/`complex`, `differentiation` + `complex`, `interpolation` + `complex`).
  - Added complete `crates.io` package metadata (`readme`, `categories`, `keywords`, `exclude`) across all 12 manifests.
  - Added external verification & conformance suites (`tests/differential.rs`, `tests/ulp_audit.rs`, `tests/special_tier2_stats.rs`, `tests/c99_annex_g.rs`, `tests/interval_ieee1788.rs`, `tests/quadpack_toms748.rs`), reproducible 100/140-digit oracle generators (`scripts/generate_oracles.py`, `scripts/generate_tier2_oracles.py`), mathematical proof notes under `docs/proofs/` (including `taylor_models_and_special.md`), and `#[cfg(kani)]` bounded model-checking harnesses across `core`, `interval`, `views`, and `roots`.
- **`broomstick-core`**:
  - Added `#![no_std]` support (`default = ["std"]`, optional `alloc` and `serde`) with modular pure-Rust IEEE-754 math fallbacks (`no_std_math/`), prescaled Dekker `mul_add`, and 119-bit Cody–Waite / 128-bit Payne–Hanek trig reduction audited to 0–2 ULP (`f64`) / 0 ULP (`f32`) up to `f64::MAX`.
  - Fixed `Elementary::atanh` under `std` to fold odd symmetry, eliminating `std::f64::atanh`'s `0.5 * ln(2)` accuracy loss near `-1`.
  - Added Tier-1 & Tier-2 `special` functions (`erf`, `erfc`, `erfcx`, `erfinv`, `erfcinv`, `lgamma`, `tgamma`, `ln_beta`, `normal_cdf`, `normal_inv_cdf`, Bessel `j0`/`j1`/`jn`/`y0`/`y1`/`yn`/`i0`/`i1`/`i_n`/`k0`/`k1`/`kn`/`i0e`/`i1e`/`k0e`/`k1e`, `digamma`, `trigamma`, `gammainc`, `gammaincc`, `betainc`, `betaincinv`, `lambert_w0`, `lambert_wm1`, `carlson_rf`/`rd`/`rj`, `ellipk`, `ellipe`), audited to 0–1 ULP (Tier 1) and 0–4 ULP (Tier 2, 22/29 at 0 ULP).
  - Added `DoubleDouble` ~105-bit elementary functions (`sqrt`, `exp`, `exp_m1`, `ln`, `ln_1p`, `sin_cos`, `sin`, `cos`, `atan`, `atan2`, `hypot`, `powi`) with `ieee_add` and subnormal preservation, plus `DoubleSingle` (`f32` pair, ~48-bit EFTs).
  - Added `poly` module with `horner`, `horner_with_deriv`, `compensated_horner`, `eval_with_deriv`, `chebyshev_eval`, `chebyshev_eval_with_deriv`, `chebyshev_eval_on`, `chebyshev_eval_with_deriv_on`, `quadratic_roots`, and `cubic_roots`.
  - Added `ProductBounds` for branch-free safe-band detection in product reductions.
- **`broomstick-stats`**:
  - Added new `#![no_std]` (`#![forbid(unsafe_code)]`, optional `alloc`/`std`/`serde`) crate with 8 exact continuous distributions (`Normal`, `StudentT`, `ChiSquared`, `FDist`, `LogNormal`, `Uniform`, `Exponential`, `Weibull`) implementing `ContinuousDistribution` (PDF, log-PDF, CDF, SF, quantile, moments) and deterministic QMC low-discrepancy generators (`SobolFixed<D>`, 1,024-D Owen-scrambled `Sobol` with Joe–Kuo direction numbers, 256-D `Halton`, and zero-alloc `lhs_into`).
- **`broomstick-sum`**:
  - Added `#![no_std]` support (`default = ["std"]`), optional `serde`, `pub type Error = LengthMismatch`, and `ExactSum` (`DoubleDouble`-backed `SumAlgorithm`) + zero-alloc Ogita–Rump–Oishi `dot2`.
  - Added mergeable extended-range `OnlineStats` and `OnlineCovariance`, plus `Accumulator::merge`, `Extend`, `add_product`, and `ProductAccumulator::merge`.
- **`broomstick-complex`**:
  - Added `#![no_std]` support with zero-allocation `Display`/`LowerExp`/`UpperExp` formatting, safe zero-copy interleaved slice helpers (`as_interleaved_iter`, `write_interleaved`, `read_interleaved`), and full C99 Annex G.5/G.6 conformance (including division by `(±0, ±0)`, `exp(±∞ + i*(±∞|NaN))`, and `tan`/`tanh` edge tables).
  - Added `Complex::new`, assignment operators, borrowed reference ops, `Product` impls, and extended-precision `powf`/`powc`.
- **`broomstick-differentiation`**:
  - Added `#![no_std]` support (`default = ["std"]`, optional `alloc`, `complex`, and `serde`).
  - Added forward-mode automatic differentiation (`Dual<V, D>`, `Jet<F, N>`, `HyperDual<F>`, including `erf`/`erfc`, `atan2`, `hypot`, `gradient`, `jacobian_forward`, `hessian_forward`, and `*_into` variants).
  - Added zero-alloc Wengert reverse-mode AD (`ReverseTape`/`RevVar`/`TapeCheckpoint` supporting stack-scratch `#![no_std]` and zero-warm-alloc `alloc` reuse), arbitrary-order univariate truncated `Taylor<F, N>` arithmetic, and distance-1 / distance-2 sparse Jacobian & Hessian graph-coloring compression (`SparsityPattern`, `Coloring`, `sparse_jacobian_forward_into`, `sparse_jacobian_reverse_into`, `sparse_hessian_from_gradient_into`, `sparse_hessian_forward_into`).
  - Added `complex_step` / `try_complex_step` (under `complex`) and zero-alloc adaptive `richardson` / `try_richardson` extrapolation, alongside generalized finite-difference APIs.
- **`broomstick-interpolation`**:
  - Added `#![no_std]` + `alloc` support and validated `serde` support.
  - Added Modified Akima (`Interpolation::Makima`), C² cubic splines (`Interpolation::CubicSpline` with `Natural`/`NotAKnot`/`Clamped` and periodic C² continuity), spectral barycentric `ChebyshevCurve`, parametric B-splines & rational NURBS (`BSplineCurve`, `BSplineSurface`, `NurbsCurve` with Cox–de Boor derivatives, Boehm knot insertion, and QR least-squares fitting), scattered-data `RbfInterpolator` & `GaussianProcess` (Kriging mean, predictive variance, and Dubrule analytical LOOCV), `LogCurve`, `ComplexCurve`, `BicubicGrid`, cursor-accelerated `sample_many_into`, and root crossings.
- **`broomstick-interval`**:
  - Unlocked `#![no_std]` + `alloc` for `exact` transcendentals (no longer requires `std`), added certified univariate `TaylorModel<F, N>` (eliminating interval dependency blow-up with outward-rounded remainder sweeps, Lagrange elementary composition, and Picard `integrate`), `Error` alias (`EnclosureError`), `Eq`, `Hash`, `Sum`, `serde`, `contains_zero`, `bisect`, `powi`, `hypot`, `recip`, `abs`, `min`, `max`, `mignitude`, `magnitude`, `radius`, `mul_add`, and IEEE 1788.1 extended `div_split`.
  - Completed full certified `Elementary` parity under `exact`: `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `exp`, `exp_m1`, `exp2`, `ln`, `ln_1p`, `log2`, `log10`, `cbrt`, `powf`.
  - Added `with_nearest` hardware FP-environment scopes on `aarch64` (`FPCR`) and `x86_64` (`MXCSR`), verified across all 4 rounding modes + FTZ/DAZ and panic unwinds.
- **`broomstick-quadrature`**:
  - Added `#![no_std]` + `alloc` support.
  - Added zero-allocation fixed rules (`gauss_legendre_7`, `gauss_legendre_15`, `gauss_legendre_31`, `clenshaw_curtis` + `try_*`), adaptive Gauss–Kronrod (`gauss_kronrod`, `AdaptiveOptions::with_breakpoints` for QUADPACK `QAGP` parity), `tanh_sinh`, improper double-exponential integrators (`integrate_semi_infinite_upper`, `integrate_semi_infinite_lower`, `integrate_infinite`), multivariate integration (`genz_malik` 2D–8D adaptive cubature, `smolyak_clenshaw_curtis` 2D–12D deduplicated sparse grids, and `qmc_integrate` 1D–1024D Owen-scrambled Sobol QMC), and composite `simpson`.
- **`broomstick-roots`**:
  - Added `#![no_std]` support (`default = ["std"]`, optional `alloc`, `interval`, `complex`).
  - Added Alefeld–Potra–Shi (`toms748`), safeguarded cubic `halley`, certified 1D Interval Newton (`interval_newton` and branch-and-bound `interval_newton_all` with `RootStatus::{Unique, Possible}`), Aberth–Ehrlich complex polynomial root solver (`poly_roots`, `poly_roots_complex`), auto-bracketing (`bracket_outward`, `scan_brackets`), relative tolerance (`x_rtol`), `Report::bracket`, and bounded 1D minimization (`minimize_brent`).
- **`broomstick-simd`** & **`broomstick-views`**:
  - Added `#![no_std]` support and `pub type Error` aliases (`broomstick-simd::LengthMismatch`, `broomstick-views::ShapeError`).
  - Added bit-identical runtime-detected `x86_64` AVX-512F + AVX2+FMA, `aarch64` SVE/SVE2 + NEON, and `wasm32` `simd128` backends alongside `portable`, plus `prefix_sum_into`, `axpy_into`, `axpby_into`, `fma_into`, `abs_into`, `clamp_into`, `sum_abs`, `max_abs`, and overflow/underflow-safe `norm_l2`.
  - Added `MatrixView{,Mut}::split_quadrants`, `MatrixLayout::packed_row_major`/`packed_col_major`, `From<&[T]>`/`From<&mut [T]>` for vector views, and verified `broomstick-views` under Miri `-Zmiri-strict-provenance`.

## [0.1.0]

- Initial workspace release with `broomstick-core`, `broomstick-sum`, `broomstick-complex`, `broomstick-views`, `broomstick-interpolation`, `broomstick-interval`, `broomstick-quadrature`, `broomstick-roots`, `broomstick-simd`, `broomstick-differentiation`, and the `broomstick` facade crate.
