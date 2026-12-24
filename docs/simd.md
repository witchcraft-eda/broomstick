Slice transforms, scans and compensated reductions.

Enable `simd`. Reuse the output buffer across calls. A length mismatch
leaves the destination untouched.

```rust
use broomstick::simd::scale_into;

fn main() -> Result<(), broomstick::simd::LengthMismatch> {
    let mut output = [0.0; 3];
    scale_into(&[1.0, 2.0, 3.0], &mut output, 2.0)?;
    assert_eq!(output, [2.0, 4.0, 6.0]);
    Ok(())
}
```
