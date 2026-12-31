# broomstick-compress

Pure-Rust `#![no_std]` error-bounded (`ZFP`-style) and exact bit-for-bit
lossless floating-point stream compression (`f64` and `f32`) with zero heap
allocations across warm `*_into` encode/decode loops.

- `ZfpBlockCodec` (alias `ZfpCompressor`): separable orthogonal lifting block
  compression for 1D, 2D (`4 × 4`), 3D (`4 × 4 × 4`), and 4D (`4 × 4 × 4 × 4`)
  arrays with strict absolute/relative error bounds, fixed-rate and
  near-lossless modes, and exact preservation of `NaN`, `±∞`, `+0.0`, and `-0.0`.
- `LosslessFloatCodec` (alias `LosslessFloatStream`): bit-identical IEEE-754
  streaming compression combining XOR+TZ, 1st/2nd/3rd-order integer finite
  differences, DFCM hash prediction, and 2D Lorenzo prediction.
- `CompressWorkspace`: reusable zero-allocation scratch workspace.

```rust
use broomstick_compress::{CompressWorkspace, LosslessFloatCodec, ZfpBlockCodec};

let mut ws = CompressWorkspace::new();
let src = [0.0_f64, 0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.25];

let zfp = ZfpBlockCodec::with_abs_error(1e-6).unwrap();
let mut zfp_buf = [0_u8; ZfpBlockCodec::max_compressed_len_f64(8)];
let zfp_len = zfp.compress_f64_into(&src, &mut zfp_buf, &mut ws).unwrap();
let mut zfp_out = [0.0_f64; 8];
ZfpBlockCodec::decompress_f64_into(&zfp_buf[..zfp_len], &mut zfp_out, &mut ws).unwrap();
assert!(src.iter().zip(&zfp_out).all(|(a, b)| (a - b).abs() <= 1e-6));

let lossless = LosslessFloatCodec::new();
let mut ll_buf = [0_u8; LosslessFloatCodec::max_compressed_len_f64(8)];
let ll_len = lossless.compress_f64_into(&src, &mut ll_buf, &mut ws).unwrap();
let mut ll_out = [0.0_f64; 8];
LosslessFloatCodec::decompress_f64_into(&ll_buf[..ll_len], &mut ll_out, &mut ws).unwrap();
assert!(src.iter().zip(&ll_out).all(|(a, b)| a.to_bits() == b.to_bits()));
```
