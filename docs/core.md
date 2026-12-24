Scalar traits, checked scaling and extended precision.

Enabled by default with the `core` feature. Use `Scaled` to keep a separate
binary exponent and `DoubleDouble` for extra precision in a sum or product.

```rust
use broomstick::core::Scaled;

let x = Scaled::new(f64::MAX);
assert_eq!(x.shifted(1).ratio(x), 2.0);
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
