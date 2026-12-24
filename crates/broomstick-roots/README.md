# broomstick-roots

Find a root of a continuous function using bisection, Brent’s method or
safeguarded Newton iteration.

```rust
use broomstick_roots::brent;

let solution = brent(1.0_f64, 2.0, |x| x * x - 2.0).unwrap();
assert!((solution.root - 2.0_f64.sqrt()).abs() <= f64::EPSILON);
```
