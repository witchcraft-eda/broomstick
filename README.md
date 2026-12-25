# Broomstick #

Broomstick is a set of numerical computing primitives for Rust, and of course it *floats.*

This is a preview and mostly vibe-coded so don't expect this to be the numerically stable thing known to man, once the API is locked down though the plan is to validate and work through the proofs.

```toml
[dependencies]
broomstick = { git = "https://github.com/witchcraft-eda/broomstick.git" }
```

Only `core` and `std` are enabled by default; add `features = ["full"]` for all modules or pick them up individually. Disable default features (`default-features = false`) for `#![no_std]` usage (adding `alloc` for allocating APIs like `interpolation`, `quadrature`, and `MatrixStorage`).

| Feature         | What it provides |
|:--------------- |:------------------------------------------------------------------------ |
| core            | Scalar traits, checked scaling, extended range, `DoubleDouble`, polynomials (`no_std`) |
| complex         | Complex numbers and elementary functions (`no_std`)                      |
| differentiation | Finite differences, forward-mode `Dual`/`Jet`/`HyperDual` AD, Jacobians & Hessians (`no_std`) |
| interpolation   | Linear, PCHIP, C² splines, `LogCurve`, `ComplexCurve`, crossings, `BicubicGrid` (`no_std` + `alloc`) |
| interval        | Directed-rounding interval arithmetic, certified elementary enclosures, exact decimals (`no_std` core) |
| quadrature      | Sampled/curve integration, power-law spectra, adaptive GK15/tanh-sinh/Simpson (`no_std` + `alloc`) |
| roots           | Brent, TOMS 748, bisection, safeguarded Newton, auto-bracketing, 1D minimization (`no_std`) |
| simd            | Slice transforms, scans, and compensated reductions (`no_std`)           |
| sum             | Compensated sums, dot products, norms, and mergeable online statistics (`no_std`) |
| views           | Borrowed matrix/vector views and checked owned storage (`no_std`)        |

Import common traits and types via `broomstick::prelude::*`. Enable `serde` separately to serialize `DoubleDouble`, `Scaled`, `OnlineStats`/`OnlineCovariance`, complex numbers, `Dual`/`Jet`/`HyperDual`, interpolation tables/policies, intervals, and `MatrixStorage`.

## License ##

The AGPL license is a placeholder, while we won't restrict usage further in the future we're more than willing to make it less restrictive.

## Contributing ##

Until the license situation is clarified, we don't accept non-trivial patches but feel free to make a pull request and we can have that conversation together and resolve the license in the direction that you would like it to go.
