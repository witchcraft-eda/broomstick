# Broomstick

Broomstick is a set of numerical computing primitives for Rust, and of course it *floats.*

Built `#![no_std]`-first with `#![forbid(unsafe_code)]` across every crate except three audited, quarantined modules (`broomstick-views::borrow`, `broomstick-interval::hardware`, and `broomstick-simd` arch backends), Broomstick provides zero-allocation hot paths, bit-identical cross-platform SIMD (`aarch64` NEON, `x86_64` AVX2+FMA, `wasm32` `simd128`, portable), and oracle-verified numerical primitives backed by written mathematical proof notes.

```toml
[dependencies]
broomstick = { git = "https://github.com/witchcraft-eda/broomstick.git" }
```

Only `core` and `std` are enabled by default; add `features = ["full"]` for all modules or enable individual features. Disable default features (`default-features = false`) for `#![no_std]` usage (adding `alloc` for allocating APIs like `interpolation`, `quadrature`, `MatrixStorage`, `poly_roots`, `interval_newton_all`, and `exact` for `#![no_std]` + `alloc` certified interval transcendentals).

| Feature | What it provides |
| :--- | :--- |
| `core` | Scalar traits, checked scaling, `Scaled`, `DoubleDouble` (~106-bit) & `DoubleSingle` (~48-bit), compensated Horner/Chebyshev polynomials, `special` (`erf`/`erfc`/`erfcx`/`erfinv`/`erfcinv`/`lgamma`/`tgamma`/`ln_beta`/`normal_cdf`/`normal_inv_cdf`), pure-Rust `no_std_math` (`no_std`) |
| `complex` | C99 Annex G complex numbers, scaled `*`/`/`, elementary functions, safe interleaved slice helpers (`no_std`) |
| `differentiation` | Finite differences, complex-step & adaptive Richardson derivatives, forward-mode `Dual`/`Jet`/`HyperDual` AD, Jacobians & Hessians (`no_std`) |
| `interpolation` | Linear, PCHIP, Modified Akima (`Makima`), C² cubic splines, barycentric `ChebyshevCurve`, `LogCurve`, `ComplexCurve`, crossings, `BicubicGrid`, cursor-accelerated `sample_many_into` (`no_std` + `alloc`) |
| `interval` | Outward-rounded closed intervals, IEEE 1788.1 `div_split`, hardware `FPCR`/`MXCSR` batch engine, certified rational/`BigInt` transcendentals & exact decimals (`no_std` core; `no_std` + `alloc` with `exact`) |
| `quadrature` | Sampled/curve integration, power-law spectra, zero-alloc fixed Gauss–Legendre (7/15/31) & Clenshaw–Curtis, adaptive GK15 with explicit breakpoints (`QAGP`), `tanh_sinh`, and improper `[a, +∞)`/`(-∞, b]`/`(-∞, +∞)` double-exponential integrators (`no_std` + `alloc`) |
| `roots` | Brent, TOMS 748, bisection, safeguarded Newton & Halley, certified 1D Interval Newton (`interval_newton`/`interval_newton_all`), Aberth–Ehrlich complex polynomial roots (`poly_roots`), auto-bracketing, 1D minimization (`no_std`) |
| `simd` | Bit-identical `aarch64` NEON, `x86_64` AVX2+FMA, `wasm32` `simd128`, and portable transforms, `axpy`/`axpby`/`fma`/`abs`/`clamp`, compensated `prefix_sum_into`, and L1/L2/L∞/blocked-Neumaier reductions (`no_std`) |
| `sum` | `Neumaier`, `WideNeumaier`, `BlockedNeumaier`, `ExactSum` (`DoubleDouble`), `dot2` (Ogita–Rump–Oishi), `ScaledSum`, `ProductAccumulator`, `ScaledDot`, mergeable extended-range `OnlineStats`/`OnlineCovariance` (`no_std`) |
| `views` | Strided borrowed matrix/vector views (`split_quadrants`, reversals, negative strides) and checked owned `MatrixStorage` (`no_std`) |

Import common traits and types via `broomstick::prelude::*`. Enable `serde` separately to serialize `DoubleDouble`, `DoubleSingle`, `Scaled`, `OnlineStats`/`OnlineCovariance`, `Complex`, `Dual`/`Jet`/`HyperDual`, interpolation curves/grids/policies, `Interval`, and `MatrixStorage`.

## Verification & Proofs

Every numerical guarantee in Broomstick is backed by committed mathematical proof notes and independent reference conformance suites:

- **Proof Notes (`docs/proofs/`):**
  - `docs/proofs/compensated_arithmetic.md` — `TwoSum`, `FastTwoSum`, `TwoProd`, `Neumaier`, `Dot2`, `ExactSum`, `DoubleDouble`, and `DoubleSingle` error bounds and preconditions
  - `docs/proofs/interval_soundness.md` — integer outward-rounding kernel, `FPCR`/`MXCSR` barriers & unwind invariants, and 192-bit/1216-bit `BigInt` Taylor remainder bounds
  - `docs/proofs/no_std_math_range_reduction.md` — 119-bit Cody–Waite & 128-bit Payne–Hanek proofs plus full measured ULP tables
  - `docs/proofs/roots_and_quadrature.md` — midpoint termination, Halley RTSAFE, Interval Newton Brouwer–Miranda certification, Aberth–Ehrlich scaling, and GK15 / double-exponential bounds
- **Independent Conformance Suites (`tests/`):**
  - **100-digit Oracle ULP Audit (`tests/ulp_audit.rs`, `scripts/generate_oracles.py`):** 1,245 vectors across subnormals, binades, deep tails (`p = 1e-300`), and Payne–Hanek arguments up to `2^1000` / `f64::MAX`. Measured worst-case errors under `#![no_std]`:
    - `no_std_math` (`f32`, 24 functions): **0 ULP** max across all functions.
    - `no_std_math` (`f64`, 24 functions): **0–1 ULP** on 20 functions, **2 ULP** max (`tan`, `asin`, `exp_m1`, `log10`).
    - `special` (`f32` & `f64`, 10 functions): **0 ULP** (`f32`) and **0–1 ULP** (`f64`).
    - `DoubleDouble` elementaries: **0–1 ULP** after rounding to `f64`.
  - **C99 Annex G Complex Conformance (`tests/c99_annex_g.rs`):** Full `f32`/`f64` Annex G.5/G.6 edge tables, branch cuts, signed zeros, and `1e±308` scaling.
  - **IEEE 1788.1 (ITF1788) & 4-Rounding-Mode Hardware Suite (`tests/interval_ieee1788.rs`):** Actively switches `FPCR`/`MXCSR` across `RNE`, `RTP`, `RTN`, `RTZ`, and `FTZ`/`DAZ`, verifying all 192 100-digit enclosures, batch kernels, decimal round-trips, and panic-unwind restoration.
  - **QUADPACK, BBJ & TOMS 748 Suites (`tests/quadpack_toms748.rs`):** Singular, spike, oscillatory, and improper integrals plus all 15 Alefeld–Potra–Shi problems, Wilkinson's `W_20`, and clustered/even-multiplicity roots.
  - **Miri Strict Provenance:** `MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test` verified on `broomstick-views` (all `unsafe` strided/reversed/split borrows), `broomstick-simd` (portable), `broomstick-sum`, `broomstick-differentiation`, `broomstick-roots`, and `broomstick-complex`.

## Benchmarks (`aarch64-macos`, `cargo bench --features full --bench numerics`)

| Benchmark | Throughput / Latency | Notes |
| :--- | ---: | :--- |
| `simd/affine_f64` (4096) | `0.093 ns/item` | NEON 4-lane transform |
| `simd/axpy_f64` (1024) | `0.115 ns/item` | NEON FMA linear combination |
| `simd/fma_f64` (1024) | `0.159 ns/item` | NEON single-rounding FMA |
| `sum/simd_blocked` vs `sum/neumaier` | `0.345` vs `0.898 ns/item` | 2.6× speedup with 4-lane compensation |
| `interval/mul_into` vs `interval/multiply` | `2.05` vs `116.6 ns/item` | 57× speedup via NEON `FPCR` batch scope |
| `curve/value_cached` vs `curve/value` | `5.81` vs `21.96 ns/item` | 3.8× speedup via monotone cursor |
| `diff/dual_elem` / `diff/jet_grad4` | `7.77` / `15.77 ns/call` | Zero-alloc forward-mode AD |
| `roots/newton` / `roots/brent` / `roots/toms748` | `31.7` / `76.1` / `170.6 ns` | Bracketed root finding |
| `quadrature/gk15` / `quadrature/tanh_sinh` | `633 ns` / `3.70 µs` | Adaptive finite quadrature |

## License

The AGPL license is a placeholder, while we won't restrict usage further in the future we're more than willing to make it less restrictive.

## Contributing

Until the license situation is clarified, we don't accept non-trivial patches but feel free to make a pull request and we can have that conversation together and resolve the license in the direction that you would like it to go.
