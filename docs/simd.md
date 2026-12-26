Slice transforms, scans, linear combinations, compensated reductions, and
vectorized `<= 1 ULP` elementary math kernels.

Enable `simd`. Uses runtime-detected `aarch64` SVE/SVE2 + NEON, `x86_64`
AVX-512F + AVX2+FMA, `wasm32` `simd128`, or bit-identical portable Rust kernels.
Reuse the output buffer across calls; any length mismatch leaves the destination
untouched.

```rust
use broomstick::simd::{axpy_into, elem, norm_l2, prefix_sum_into, scale_into};

fn main() -> Result<(), broomstick::simd::Error> {
    let mut output = [0.0_f64; 3];
    scale_into(&[1.0, 2.0, 3.0], &mut output, 2.0)?;
    axpy_into(0.5, &[2.0, 4.0, 6.0], &mut output)?;
    assert_eq!(output, [3.0, 6.0, 9.0]);

    let mut scan = [0.0_f64; 3];
    prefix_sum_into(&[1.0, 2.0, 3.0], &mut scan)?;
    assert_eq!(scan, [1.0, 3.0, 6.0]);
    assert_eq!(norm_l2(&[3.0_f64, 4.0]), 5.0);

    let mut exps = [0.0_f64; 3];
    elem::exp_into(&[0.0, 1.0, -1.0], &mut exps)?;
    assert!((exps[1] - core::f64::consts::E).abs() <= 2.0 * f64::EPSILON);
    Ok(())
}
```
