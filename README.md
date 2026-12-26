# Broomstick

Broomstick is a set of numerical computing primitives for Rust, and of course it *floats.*

Built `#![no_std]`-first with `#![forbid(unsafe_code)]` across every crate except three audited, quarantined modules (`broomstick-views::borrow`, `broomstick-interval::hardware`, and `broomstick-simd` arch backends), Broomstick provides zero-allocation hot paths, bit-identical cross-platform SIMD (`aarch64` SVE/SVE2 + NEON, `x86_64` AVX-512F + AVX2+FMA, `wasm32` `simd128`, portable), certified Taylor Models, reverse-mode AD, statistical distributions, QMC, and oracle-verified numerical primitives backed by written mathematical proof notes and `#[cfg(kani)]` formal harnesses.

```toml
[dependencies]
broomstick = "0.5"
```

Only `core` and `std` are enabled by default; add `features = ["full"]` for all modules or enable individual features. Disable default features (`default-features = false`) for `#![no_std]` usage (adding `alloc` for allocating APIs like `interpolation`, `quadrature`, `MatrixStorage`, `poly_roots`, `interval_newton_all`, `Sobol`, `sparse_coloring`, and `exact` for `#![no_std]` + `alloc` certified interval transcendentals).

| Feature | What it provides |
| :--- | :--- |
| `core` | Scalar traits, checked scaling, `Scaled`, `DoubleDouble` (~106-bit) & `DoubleSingle` (~48-bit), compensated Horner/Chebyshev polynomials, overflow-safe $C^\infty$/$C^2$ compact-model smoothing primitives (`smooth`: `smooth_max`, `smooth_min`, `smooth_abs`, `smooth_clamp`, `smooth_step`, `smooth_exp_lim`, `smooth_sqrt_pos`, `smooth_hyp_clamp` + 3-derivative `SmoothJet`), Wilkinson–Talbot–Heckbert linear / SI engineering / log-decade / symlog nice-tick engine (`ticks` under `alloc`), bit-identical cross-ISA `<= 1 ULP` deterministic scalar math (`math`), Tier-1 & Tier-2 real and complex `special` (`erf`/`erfc`/`erfcx`/`erfinv`/`erfcinv`/`lgamma`/`tgamma`/`ln_beta`/`normal_cdf`/`normal_inv_cdf`, Bessel `j0`/`j1`/`jn`/`y0`/`y1`/`yn`/`i0`/`i1`/`i_n`/`k0`/`k1`/`kn`/`i0e`/`i1e`/`k0e`/`k1e`, `digamma`/`trigamma`, `gammainc`/`gammaincc`/`betainc`/`betaincinv`, Lambert `W`, Carlson elliptic `rf`/`rd`/`rj` & `ellipk`/`ellipe`, plus `special::complex` Faddeeva $w(z)$, `cerf`/`cerfc`, `cgamma`/`cln_gamma`, complex $J_\nu/Y_\nu/H_\nu^{(1,2)}/I_\nu/K_\nu$), pure-Rust `no_std_math` (`no_std`) |
| `complex` | C99 Annex G complex numbers, scaled `*`/`/`, elementary functions, safe interleaved slice helpers (`no_std`) |
| `differentiation` | Finite differences, complex-step & adaptive Richardson derivatives, forward-mode `Dual`/`Jet`/`HyperDual`, zero-alloc Wengert `ReverseTape`/`RevVar`, arbitrary-order `Taylor<F, N>` (implementing `Elementary`), and distance-1/distance-2 sparse Jacobian & Hessian graph-coloring compression (`no_std`) |
| `interpolation` | Linear, PCHIP, Modified Akima (`Makima`), C² cubic splines, barycentric `ChebyshevCurve`, `Chebfun`-class adaptive 1D/2D spectral calculus (`ChebFun1D`/`ChebFun2D` arithmetic, colleague-matrix global `roots`, linear/nonlinear 1D BVP `solve_bvp_1d`/`solve_nonlinear_bvp_1d`, $O(N^3)$ Bartels–Stewart 2D Helmholtz/Poisson `solve_bvp_2d`), scalar and multi-port Vector AAA rational approximation (`AaaApproximant`/`ComplexAaaApproximant`/`VectorAaaApproximant`/`MatrixPoleResidueModel` with Lawson minimax, shared-pole extraction, Froissart cleanup, LHP stability filtering & convex passivity enforcement), parametric `BSplineCurve`/`BSplineSurface`/`NurbsCurve`, scattered-data `RbfInterpolator`, `GaussianProcess`, Gradient-Enhanced Kriging (`GradientEnhancedGp`) & autoregressive `MultiFidelityGek` Co-Kriging (ARD Matérn-5/2/3/2/RBF kernels, exact LML gradients & MLE fitting), `LogCurve`, `ComplexCurve`, crossings, `BicubicGrid`, shape-preserving `MonotoneBicubicGrid`/`MonotoneTricubicGrid`/`MonotoneQuadricubicGrid`, Smolyak `SparseChebyshevGrid` (`no_std` + `alloc`) |
| `interval` | Outward-rounded closed intervals, certified univariate `TaylorModel<F, N>` and multivariate `MultiTaylorModel<F, D, ORD>` (Worst-Case Corner Analysis), certified continuous-box global optimization (`certified_global_min`/`max`/`extrema`/`min_krawczyk`), verified Taylor-Model IVP ODE flowpipes (`integrate_flowpipe`), IEEE 1788.1 `div_split`, hardware `FPCR`/`MXCSR` batch engine, certified rational/`BigInt` transcendentals & exact decimals (`no_std` core; `no_std` + `alloc` with `exact` / `MultiTaylorModel` / `global_opt` / `ode_flowpipe`) |
| `quadrature` | Sampled/curve integration, power-law spectra, zero-alloc fixed Gauss–Legendre (7/15/31) & Clenshaw–Curtis, adaptive GK15 with explicit breakpoints (`QAGP`), `tanh_sinh`, improper double-exponential integrators, adaptive 2D–8D `genz_malik`, 2D–12D `smolyak_clenshaw_curtis` sparse grids, and 1D–1024D Owen-scrambled Sobol `qmc_integrate` (`no_std` + `alloc`) |
| `roots` | Brent, TOMS 748, bisection, safeguarded Newton & Halley, QR-safeguarded Type-I/Type-II `AndersonAccelerator` (`AA(m)`), safeguarded multi-D Broyden & GLL damped Newton, Keller pseudo-arclength `ContinuationStepper` (automatic fold traversal), certified 1D Interval Newton & multivariate `D = 2..=6` Krawczyk (`interval_newton_nd_all`, `interval_newton_nd_taylor`), Aberth–Ehrlich `poly_roots`, auto-bracketing, 1D minimization (`no_std`; multi-D solvers under `alloc`) |
| `simd` | Bit-identical `aarch64` SVE/SVE2 + NEON, `x86_64` AVX-512F + AVX2+FMA, `wasm32` `simd128`, and portable transforms, `axpy`/`axpby`/`fma`/`abs`/`clamp`, compensated `prefix_sum_into`, L1/L2/L∞/blocked-Neumaier reductions, and `<= 1 ULP` vectorized `elem` kernels (`exp`, `expm1`, `ln`, `ln_1p`, `sin_cos`, `tanh`, `sqrt`, `recip_sqrt`, `limexp`, `softplus`) (`no_std`) |
| `stats` | Continuous (`Normal`, `StudentT`, `ChiSquared`, `FDist`, `LogNormal`, `Uniform`, `Exponential`, `Weibull`, `Beta`, `Gamma`, `Cauchy`, `Laplace`), discrete (`Binomial`, `Poisson`, `Geometric`, `NegativeBinomial`), EVT `Gpd`/`Gev` + POT PWM/MLE fitting, exact Clopper–Pearson/Wilson/Agresti–Coull bounds & `Cpk` sample-size calculators, Multivariate Normal/Student-$t$ & Gaussian/Student-$t$ Copulas with `nearest_psd_correlation`, rare-event `6σ` Importance Sampling / Au–Beck Subset Simulation / Line Sampling, Bayesian optimization & active-learning acquisition (`EI`/`LogEI`/`UCB`/`PI`/`CEI`/`LogCEI`, exact 2D/3D `EHVI`/`qNEHVI`, Echard `U`, Bichon `EFF`, `AK-MCS`/`AK-SS`), `#![no_std]` HMC & multinomial NUTS (`hmc_sample`/`nuts_sample` + zero-warm-alloc `ReverseTape`-wired `hmc_sample_tape`/`nuts_sample_tape`, diagonal/dense mass-matrix warmup, `split_rhat`, `effective_sample_size`), Optimal Transport & change-point detection (`wasserstein_1d`, $\varepsilon$-scaling `sinkhorn_wasserstein`/`sinkhorn_divergence`, exact $O(n)$ `pelt_changepoints`, two-sided `cusum_detect`), publication plotting kernels (`viz`: Scott/Silverman/Sheather–Jones `kde_1d`, Normal/Student-$t$/GPD `qq_plot_points`, `ecdf_bands`, Asymptotic-Decider `marching_squares_contours`), global sensitivity (`sobol_indices`, `src_coefficients`, `srrc_coefficients`, `morris_screening`), non-intrusive `PceModel`, streaming `P2Quantile` / Spearman / Kendall / KS / Anderson–Darling tests, and deterministic / randomized QMC streams (`Sobol`, 53-bit `OwenSobol` + `owen_sobol_integrate`, `Halton`, `lhs_into`, `ChunkedSampleStream`) (`no_std` + optional `alloc`) |
| `sum` | `Neumaier`, `WideNeumaier`, `BlockedNeumaier`, `ExactSum` (`DoubleDouble`), `dot2` (Ogita–Rump–Oishi), `ScaledSum`, `ProductAccumulator`, `ScaledDot`, mergeable extended-range `OnlineStats`/`OnlineCovariance` (`no_std`) |
| `views` | Strided borrowed matrix/vector views (`split_quadrants`, reversals, negative strides) and checked owned `MatrixStorage` (`no_std`) |

Import common traits and types via `broomstick::prelude::*`. Enable `serde` separately to serialize `DoubleDouble`, `DoubleSingle`, `Scaled`, `OnlineStats`/`OnlineCovariance`, `Complex`, `Dual`/`Jet`/`HyperDual`, interpolation curves/splines/surrogates/grids/policies, `Interval`, `broomstick-stats` distributions, and `MatrixStorage`.

## Verification & Proofs

Every numerical guarantee in Broomstick is backed by committed mathematical proof notes, `#[cfg(kani)]` formal harnesses, and independent reference conformance suites:

- **Proof Notes (`docs/proofs/`):**
  - `docs/proofs/compensated_arithmetic.md` — `TwoSum`, `FastTwoSum`, `TwoProd`, `Neumaier`, `Dot2`, `ExactSum`, `DoubleDouble`, and `DoubleSingle` error bounds and preconditions
  - `docs/proofs/interval_soundness.md` — integer outward-rounding kernel, `FPCR`/`MXCSR` barriers & unwind invariants, and 192-bit/1216-bit `BigInt` Taylor remainder bounds
  - `docs/proofs/no_std_math_range_reduction.md` — 119-bit Cody–Waite & 128-bit Payne–Hanek proofs plus full measured ULP tables
  - `docs/proofs/roots_and_quadrature.md` — midpoint termination, Halley RTSAFE, Interval Newton Brouwer–Miranda certification, Aberth–Ehrlich scaling, and GK15 / double-exponential bounds
  - `docs/proofs/taylor_models_and_special.md` — certified `TaylorModel<F, N>` remainder sweep & Lagrange composition proofs, Tier-2 special function & distribution ULP audit tables, and `#[cfg(kani)]` verification harness inventory
  - `docs/proofs/phase3_yield_smooth_and_rational.md` — EVT/rare-event yield estimators, $C^\infty$/$C^2$ smooth compact-model bounds, Anderson `AA(m)` & Keller continuation fold nonsingularity, AAA pole-residue extraction, Bernstein–Bézier 2D/3D monotone Hermite tables, Smolyak sparse grids, and `MultiTaylorModel<F, D, ORD>` proofs
  - `docs/proofs/simd_elem_vector_aaa_and_pce.md` — `broomstick-simd::elem` `<= 1 ULP` range reduction & AVX-512F 2×4-lane bit-identicality, Saltelli/Jansen Sobol & Sudret PCE variance decomposition, Vector AAA convex passivity enforcement, 4D `MonotoneQuadricubicGrid` convex-hull bounds, and multivariate Krawczyk–Moore–Brouwer uniqueness certification
  - `docs/proofs/gek_active_learning_and_kde.md` — `GEK` block-covariance Bochner SPD & analytical LML gradients, positive Laplace-CF `LogEI` & exact 2D/3D `EHVI` box decomposition, `AK-MCS`/`AK-SS` stopping bounds, scale-invariant Wilkinson–Talbot ticks, Sheather–Jones KDE & DKW envelopes, and Nielson–Hamann Asymptotic-Decider marching-squares zero-leak topology
  - `docs/proofs/certified_global_flowpipes_and_chebfun.md` — cross-ISA `<= 1 ULP` determinism & complex special functions, `MultiFidelityGek` SPD & envelope LML gradients, multinomial NUTS detailed balance & coordinate invariance, 53-bit Owen-Sobol & $\varepsilon$-scaling Sinkhorn/PELT proofs, certified branch-and-bound completeness, Picard–Lindelöf Taylor-Model ODE flowpipe soundness, and `ChebFun` colleague-matrix / Bartels–Stewart collocation convergence
- **Independent Conformance Suites (`tests/`):**
  - **100-digit & 140-digit Oracle ULP Audits (`tests/ulp_audit.rs`, `tests/special_tier2_stats.rs`):** 1,770+ vectors across subnormals, binades, deep tails (`p = 1e-300`), Payne–Hanek arguments up to `2^1000` / `f64::MAX`, all 29 Tier-2 special functions, and all 8 statistical distributions:
    - `no_std_math` (`f32`, 24 functions): **0 ULP** max; (`f64`, 24 functions): **0–1 ULP** on 20 functions, **2 ULP** max.
    - `special` Tier 1 (`f32` & `f64`, 10 functions): **0 ULP** (`f32`) and **0–1 ULP** (`f64`); Tier 2 (`f64`, 29 functions): **0 ULP** on 22/29 functions, **$\le 4$ ULP** max.
    - `DoubleDouble` elementaries: **0–1 ULP** after rounding to `f64`.
  - **C99 Annex G Complex Conformance (`tests/c99_annex_g.rs`):** Full `f32`/`f64` Annex G.5/G.6 edge tables, branch cuts, signed zeros, and `1e±308` scaling.
  - **IEEE 1788.1 (ITF1788) & 4-Rounding-Mode Hardware Suite (`tests/interval_ieee1788.rs`):** Actively switches `FPCR`/`MXCSR` across `RNE`, `RTP`, `RTN`, `RTZ`, and `FTZ`/`DAZ`, verifying 100-digit enclosures, Taylor Models, batch kernels, decimal round-trips, and panic-unwind restoration.
  - **QUADPACK, BBJ, Genz & TOMS 748 Suites (`tests/quadpack_toms748.rs`):** Singular, spike, oscillatory, improper, and 2D–6D Genz integrals plus all 15 Alefeld–Potra–Shi problems, Wilkinson's `W_20`, and clustered/even-multiplicity roots.
  - **Cross-ISA `1M`-Vector Bit-Exact Determinism (`tests/cross_isa_determinism.rs`):** Verified bit-for-bit (`to_bits()`) between `broomstick-core::math` and `broomstick-simd::elem` across Apple Silicon ARM64 NEON, AMD Zen 5 `x86_64` AVX-512F (4-way ZMM ILP) & AVX2+FMA (both Linux and Windows MSVC) with golden SHA-256 digest `1d01dc24e12aef027bffd0d088ef70d9e8e62a9758834d9b44a5590a8a935edb`.
  - **Zero-Allocation Hot Loops (`tests/zero_alloc_hot_loops.rs`):** Thread-local counting `GlobalAlloc` regression suite enforcing `alloc_count == 0` post-init across all 20 `simd::elem` kernels (`f64` + `f32`), SIMD transforms/scans/reductions, `dot2`/compensated sums, `Sobol`/`OwenSobol`/`Halton` QMC streams, distributions/acquisitions, `Curve`/`BicubicGrid`/`MonotoneBicubicGrid`, `GaussianProcess`/`GradientEnhancedGp` predictions (stack fast path & reusable `GpWorkspace`), forward & warm-reused `ReverseTape` AD, `core::math`/`special`/`smooth`/`DoubleDouble`, roots, fixed quadrature, intervals/`TaylorModel`, and `Complex64`.
  - **Miri Strict Provenance, Kani & Fuzzing:** `MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test` verified across `broomstick-views`, `broomstick-simd` (portable), `broomstick-core`, `broomstick-sum`, `broomstick-complex`, `broomstick-differentiation`, `broomstick-interpolation`, `broomstick-quadrature`, `broomstick-roots`, and `broomstick-stats`; 17 `#[cfg(kani)]` formal harnesses across `core`, `interval`, `views`, and `roots` plus 10 `cargo-fuzz` targets under `fuzz/` (`interval_decimal`, `aaa_rational`, `pot_mle`, `continuation`, `gek`, `ticks`, `marching_squares`, `chebfun`, `hmc`, `complex_special`) driven by `scripts/verify_formal.py`.

## Benchmarks (`aarch64-macos`, `cargo bench --features full --bench numerics [-- --json]`)

| Benchmark | Throughput / Latency | Notes |
| :--- | ---: | :--- |
| `simd/affine_f64` (4096) | `0.093 ns/item` | NEON 4-lane transform |
| `simd/axpy_f64` (1024) | `0.115 ns/item` | NEON FMA linear combination |
| `simd/fma_f64` (1024) | `0.159 ns/item` | NEON single-rounding FMA |
| `elem/exp_f64` vs `elem/exp_f64_scalar` | `1.093` vs `1.710 ns/item` | 4-way NEON ILP (`<= 1 ULP`; `0.362 ns/item` in `f32`) |
| `elem/ln_f64` / `elem/sin_cos_f64` | `1.353` / `1.674 ns/item` | 4-way NEON ILP (`0.539` / `0.735 ns/item` in `f32`) |
| `elem/tanh_f64` vs `elem/tanh_f64_scalar` | `1.063` vs `2.913 ns/item` | 2.74× speedup (`<= 1 ULP`, NEON) |
| `elem/limexp_f64` | `1.146 ns/item` | SPICE overflow-capped exponential (`<= 1 ULP`) |
| `sum/simd_blocked` vs `sum/neumaier` | `0.345` vs `0.898 ns/item` | 2.6× speedup with 4-lane compensation |
| `sum/dot2_f64` / `sum/dot2_f32` | `0.503` / `0.518 ns/item` | 4-way unrolled Ogita–Rump–Oishi `dot2` (`0` allocs) |
| `qmc/sobol_32d` / `qmc/sobol_fixed_16d` | `4.381` / `2.618 ns/point` | Bit-major Gray-code Sobol (`0` allocs) |
| `gp/predict_mean_8d_64n` / `gp/predict_8d_64n` | `285.5 ns` / `631.6 ns` | Precomputed inv-length-scales + stack fast path (`0` allocs) |
| `gek/predict_mean_8d_32n` / `gek/predict_8d_32n` | `219.6 ns` / `4.73 µs` | Reusable `GpWorkspace` (`0` allocs) |
| `interval/mul_into` vs `interval/multiply` | `2.05` vs `116.6 ns/item` | 57× speedup via NEON `FPCR` batch scope |
| `curve/value_cached` vs `curve/value` | `5.81` vs `21.96 ns/item` | 3.8× speedup via monotone cursor |
| `diff/dual_elem` / `diff/jet_grad4` | `7.77` / `15.77 ns/call` | Zero-alloc forward-mode AD |
| `roots/newton` / `roots/brent` / `roots/toms748` | `31.7` / `76.1` / `170.6 ns` | Bracketed root finding |
| `quadrature/gk15` / `quadrature/tanh_sinh` | `633 ns` / `3.70 µs` | Adaptive finite quadrature |

## Benchmarks (`x86_64-linux` AMD Zen 5 `Ryzen 7 9800X3D`, `cargo bench --features full --bench numerics`)

Verified with golden `1M`-vector cross-ISA SHA-256 `1d01dc24e12aef027bffd0d088ef70d9e8e62a9758834d9b44a5590a8a935edb` (`<= 1 ULP`, bit-identical across AVX-512F, AVX2+FMA, NEON, and scalar `broomstick-core::math`; 4096 items/batch unless noted).

### `broomstick-simd::elem` — Before (1-Way ZMM) vs. After (4-Way ZMM ILP) vs. Scalar `libm`

| Kernel (`4096` items) | Before 1-Way (`ns/item`) | After 4-Way (`ns/item`) | Scalar `libm` (`ns/item`) | Speedup vs. Scalar |
| :--- | ---: | ---: | ---: | ---: |
| `elem/exp_f64` | `0.356` | `0.307` | `2.337` | **7.61×** (`1.16×` vs. 1-way) |
| `elem/exp_f32` | `0.138` | `0.114` | `1.113` | **9.76×** (`1.21×` vs. 1-way) |
| `elem/expm1_f64` | `0.418` | `0.393` | `2.734` | **6.96×** (`1.06×` vs. 1-way) |
| `elem/expm1_f32` | `0.198` | `0.159` | `3.658` | **23.0×** (`1.25×` vs. 1-way) |
| `elem/ln_f64` | `0.488` | `0.398` | `1.974` | **4.96×** (`1.23×` vs. 1-way) |
| `elem/ln_f32` | `0.178` | `0.140` | `1.309` | **9.35×** (`1.27×` vs. 1-way) |
| `elem/ln_1p_f64` | `0.690` | `0.570` | `3.868` | **6.79×** (`1.21×` vs. 1-way) |
| `elem/ln_1p_f32` | `0.275` | `0.229` | `4.671` | **20.4×** (`1.20×` vs. 1-way) |
| `elem/sin_cos_f64` | `0.549` | `0.450` | `7.699` | **17.1×** (`1.22×` vs. 1-way) |
| `elem/sin_cos_f32` | `0.230` | `0.161` | `1.952` | **12.1×** (`1.43×` vs. 1-way) |
| `elem/tanh_f64` | `0.661` | `0.386` | `5.894` | **15.3×** (`1.71×` vs. 1-way) |
| `elem/tanh_f32` | `0.283` | `0.167` | `6.641` | **39.8×** (`1.69×` vs. 1-way) |
| `elem/sqrt_f64` | `0.200` | `0.195` | `1.787` | **9.16×** (`0 ULP` IEEE) |
| `elem/sqrt_f32` | `0.058` | `0.058` | `0.985` | **17.0×** (`0 ULP` IEEE) |
| `elem/recip_sqrt_f64` | `0.318` | `0.319` | `2.422` | **7.59×** (refined `<= 1 ULP`) |
| `elem/recip_sqrt_f32` | `0.118` | `0.110` | `1.629` | **14.8×** (refined `<= 1 ULP`) |
| `elem/limexp_f64` | `0.550` | `0.405` | `2.348` | **5.80×** (`1.36×` vs. 1-way) |
| `elem/limexp_f32` | `0.192` | `0.133` | — | **1.44×** vs. 1-way |
| `elem/softplus_f64` | `1.441` | `0.960` | `7.049` | **7.34×** (`1.50×` vs. 1-way) |
| `elem/softplus_f32` | `0.633` | `0.367` | `7.150` | **19.5×** (`1.72×` vs. 1-way) |

### Zen 5 Reductions, `dot2`, Sobol QMC & GEK (`-C target-cpu=native`)

| Benchmark | Throughput / Latency | Notes |
| :--- | ---: | :--- |
| `simd/min_max_f64` / `min_max_f32` | `0.031` / `0.018 ns/item` | 2×-unrolled ZMM `VMIN`/`VMAX` |
| `simd/max_abs_f64` / `max_abs_f32` | `0.030` / `0.013 ns/item` | 2×-unrolled ZMM `L∞` scan |
| `sum/simd_blocked` vs. `sum/neumaier` | `0.159` vs. `0.907 ns/item` | 5.7× speedup via ZMM Neumaier pipeline |
| `simd/dot_f64` / `simd/dot_f32` | `0.163` / `0.163 ns/item` | 4-lane compensated ZMM dot product |
| `simd/sum_abs_f64` / `norm_l2_f64` (1024) | `0.177` / `0.173 ns/item` | Single-pass optimistic ZMM `L1`/`L2` |
| `sum/dot2_f64` / `sum/dot2_f32` | `0.964` / `0.996 ns/item` | Ogita–Rump–Oishi `~106-bit`/`~48-bit` `Dot2` (`2.56 ns/item` default target-cpu) |
| `stats/sobol_8d` / `stats/owen_sobol_8d` | `6.77` / `24.86 ns/pt` | Zero-alloc 8D Gray-code Sobol & 53-bit Owen-Sobol (`next_into`) |
| `gp/gek_predict_4d_32` / `predict_grad` | `5.27` / `13.32 µs/call` | 4D Matérn-5/2 GEK (32 sites, 160×160 block Cholesky) |

## License

The AGPL license is a placeholder, while we won't restrict usage further in the future we're more than willing to make it less restrictive.

## Contributing

Until the license situation is clarified, we don't accept non-trivial patches but feel free to make a pull request and we can have that conversation together and resolve the license in the direction that you would like it to go.
