Compensated sums, inner products and Euclidean norms.

Enable `sum`. The slice functions use constant working storage.
Use `Accumulator` for streams or `SumExt` to select an iterator policy.

```rust
use broomstick::sum::{dot, norm, sum};

fn main() -> Result<(), broomstick::sum::LengthMismatch> {
    let v = [3_f64, 4.];
    assert_eq!(sum(&[1e16_f64, 1., -1e16]), 1.);
    assert_eq!(norm(&v), 5.);
    assert_eq!(dot(&v, &v)?, 25.);
    Ok(())
}
```
