# broomstick-roots

Scalar root-finding (`bisect`, `brent`, `toms748`, safeguarded `newton`),
automatic bracket search (`bracket_outward`, `scan_brackets`), and bounded 1D
minimization (`minimize_brent`). Supports `#![no_std]` with optional `alloc`.

```rust
use broomstick_roots::toms748;

let solution = toms748(1.0_f64, 2.0, |x| x * x - 2.0).unwrap();
assert!((solution.root - 2.0_f64.sqrt()).abs() <= 2.0 * f64::EPSILON);
```
