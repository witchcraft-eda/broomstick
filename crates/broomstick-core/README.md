# broomstick-core

Scalar traits, checked arithmetic, extended-precision `DoubleDouble`,
extended-range `Scaled`, safe product bounds, and polynomial evaluation/roots
(`poly`). Supports `#![no_std]` with built-in IEEE-754 math fallbacks, and
optional `serde` serialization for `DoubleDouble` and `Scaled`.

```rust
use broomstick_core::{Scaled, poly};

let x = Scaled::new(f64::MAX);
let twice = x.shifted(1);
assert_eq!(twice.ratio(x), 2.0);
assert_eq!(poly::horner(&[2.0_f64, -3.0, 1.0], 2.0), 0.0);
```
