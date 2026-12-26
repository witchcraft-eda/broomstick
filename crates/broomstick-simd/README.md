# broomstick-simd

Transform, scan, linear-combine, compensated-reduce, and evaluate `<= 1 ULP`
vectorized elementary math (`elem::{exp, expm1, ln, ln_1p, sin_cos, tanh, sqrt,
recip_sqrt, limexp, softplus}`) over slices of `f32` or `f64` using
runtime-detected `aarch64` SVE/SVE2 + NEON, `x86_64` AVX-512F + AVX2+FMA,
`wasm32` `simd128`, and portable Rust fallback kernels. Supports `#![no_std]`.

```rust
use broomstick_simd::{axpy_into, elem, norm_l2, prefix_sum_into, scale_into};

let mut output = [0.0_f64; 3];
scale_into(&[1.0, 2.0, 3.0], &mut output, 2.0).unwrap();
assert_eq!(output, [2.0, 4.0, 6.0]);

axpy_into(0.5, &[2.0, 4.0, 6.0], &mut output).unwrap();
assert_eq!(output, [3.0, 6.0, 9.0]);

let mut scan = [0.0_f64; 3];
prefix_sum_into(&[1.0, 2.0, 3.0], &mut scan).unwrap();
assert_eq!(scan, [1.0, 3.0, 6.0]);
assert_eq!(norm_l2(&[3.0_f64, 4.0]), 5.0);

let mut sp = [0.0_f64; 2];
elem::softplus_into(&[0.0, 100.0], &mut sp).unwrap();
assert!((sp[0] - core::f64::consts::LN_2).abs() <= 2.0 * f64::EPSILON);
assert_eq!(sp[1], 100.0);
```
