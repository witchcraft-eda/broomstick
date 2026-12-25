# broomstick-complex

Complex numbers with generic coordinates, compensated sums, extended-precision
powers (`powf`, `powc`), elementary functions, and optional `serde` support.
Angles are in radians. Supports `#![no_std]`.

```rust
use broomstick_complex::Complex64;

let z = Complex64::new(3.0, 4.0);
assert_eq!(z.norm(), 5.0);
assert_eq!(z * z.conj(), Complex64::new(25.0, 0.0));
```
