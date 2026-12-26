Scalar traits, checked scaling, extended precision, polynomials, smooth compact-model ops, and special functions.

Enabled by default with the `core` feature. Use `Scaled` to keep a separate
binary exponent, `DoubleDouble` (~106-bit) or `DoubleSingle` (~48-bit) for
extra precision, `poly` for compensated Horner/Chebyshev evaluation and
quadratic/cubic real roots, `smooth` for overflow-safe $C^\infty$/$C^2$
compact-model limiting and clamping primitives (`smooth_max`, `smooth_min`,
`smooth_abs`, `smooth_clamp`, `smooth_step`, `smooth_exp_lim`, `smooth_sqrt_pos`,
`smooth_hyp_clamp`, and 3-derivative `SmoothJet` evaluators), and `special` for
`erf`, `erfc`, `erfinv`, `erfcinv`, `lgamma`, `tgamma`, `ln_beta`, `normal_cdf`,
and `normal_inv_cdf`.

```rust
use broomstick::core::{Scaled, poly::quadratic_roots, smooth, special};

let x = Scaled::new(f64::MAX);
assert_eq!(x.shifted(1).ratio(x), 2.0);

let roots: Vec<f64> = quadratic_roots(1.0, -5.0, 6.0).into_iter().collect();
assert_eq!(roots, vec![2.0, 3.0]);
assert!((special::normal_cdf(0.0_f64) - 0.5).abs() < 1e-15);
assert!(smooth::smooth_exp_lim(1000.0_f64, 40.0).is_finite());
```

For generic code, choose the smallest bound that supplies the operations you use.

| Trait | What it adds |
| --- | --- |
| [`Scalar`] | Addition, subtraction, multiplication, negation, zero and one |
| [`Field`] | Division with field semantics |
| [`Real`] | A partial ordering on a field |
| [`Arithmetic`] | Real and imaginary components, conjugation, magnitude and scaling |
| [`Elementary`] | Trigonometric, exponential, logarithmic and related functions |
| [`Float`] | Ordered real arithmetic, IEEE classification and conversion through `f64` |
