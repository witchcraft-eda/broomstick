# Broomstick #

Broomstick is a set of numerical computing primitives for Rust, and of course it *floats.*

This is a preview and mostly vibe-coded so don't expect this to be the numerically stable thing known to man, once the API is locked down though the plan is to validate and work through the proofs.

```toml
[dependencies]
broomstick = { git = "https://github.com/witchcraft-eda/broomstick.git" }
```

Only `core` is enabled by default, add `features = ["full"]` for all modules or pick them up individually.

| Feature         | What it provides |
|:--------------- |:-------------------------------------------------- |
| core            | Scalar traits, checked scaling, and extended range |
| complex         | Complex numbers                                    |
| interpolation   | Curves, grids and derivatives                      |
| interval        | Interval arithmetic                                |
| quadrature      | Integration of samples, curves and spectra         |
| differentiation | Finite differences and Jacobians                   |
| roots           | Brent, bisection and safeguarded Newton solvers    |
| simd            | Slice transforms, scans and reductions             |
| sum             | Compensated sums, dot products and norms           |
| views           | Borrowed matrix and vector views                   |

Enable `serde` separately to serialize complex numbers and interpolation policies.

## License ##

The AGPL license is a placeholder, while we won't restrict usage further in the future we're more than willing to make it less restrictive.

## Contributing ##

Until the license situation is clarified, we don't accept non-trivial patches but feel free to make a pull request and we can have that conversation together and resolve the license in the direction that you would like it to go.
