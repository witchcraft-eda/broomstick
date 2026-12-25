Scalar traits, checked scaling, extended precision and polynomial solvers.

Enabled by default with the `core` feature. Use `Scaled` to keep a separate
binary exponent, `DoubleDouble` for extra precision in a sum or product, and
`poly` for compensated Horner evaluation and quadratic/cubic real roots.

```rust
use broomstick::core::{Scaled, poly::quadratic_roots};

let x = Scaled::new(f64::MAX);
assert_eq!(x.shifted(1).ratio(x), 2.0);

let roots: Vec<f64> = quadratic_roots(1.0, -5.0, 6.0).into_iter().collect();
assert_eq!(roots, vec![2.0, 3.0]);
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
