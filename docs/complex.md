Complex numbers with real or typed coordinates.

Enable `complex`. Angles are in radians. Use `Complex32` or `Complex64`
for floating-point calculations and `Complex<Q>` for custom coordinates.

```rust
use broomstick::complex::Complex64;

let z = Complex64::new(3.0, 4.0);
assert_eq!(z.norm(), 5.0);
assert_eq!(z * z.conj(), Complex64::new(25.0, 0.0));
```
