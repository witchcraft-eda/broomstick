# broomstick-core

Scalar traits and arithmetic for calculations that need extra precision
(`DoubleDouble`) or a wider exponent range (`Scaled`).

```rust
use broomstick_core::Scaled;

let x = Scaled::new(f64::MAX);
let twice = x.shifted(1);
assert_eq!(twice.ratio(x), 2.0);
```
