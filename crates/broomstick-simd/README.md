# broomstick-simd

Transform, scan and sum slices of `f32` or `f64` using NEON on AArch64
and portable Rust elsewhere.

```rust
use broomstick_simd::scale_into;

let mut output = [0.0; 3];
scale_into(&[1.0, 2.0, 3.0], &mut output, 2.0).unwrap();
assert_eq!(output, [2.0, 4.0, 6.0]);
```
