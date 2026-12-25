Compensated sums, inner products, Euclidean norms and mergeable online statistics.

Enable `sum`. The slice functions use constant working storage.
Use `Accumulator` for streams, `SumExt` to select an iterator policy
(`Neumaier`, `WideNeumaier`, `ExactSum`, `BlockedNeumaier`, `Kahan`, `Naive`),
`dot2` for double-working-precision inner products, and `OnlineStats` /
`OnlineCovariance` for parallel-mergeable streaming moments.

```rust
use broomstick::sum::{OnlineStats, dot, dot2, norm, sum};

fn main() -> Result<(), broomstick::sum::LengthMismatch> {
    let v = [3_f64, 4.];
    assert_eq!(sum(&[1e16_f64, 1., -1e16]), 1.);
    assert_eq!(norm(&v), 5.);
    assert_eq!(dot(&v, &v)?, 25.);
    assert_eq!(dot2(&v, &v)?, 25.);

    let stats: OnlineStats<f64> = [1e9, 1e9 + 2.0, 1e9 + 4.0].into_iter().collect();
    assert_eq!(stats.mean(), Some(1e9 + 2.0));
    assert_eq!(stats.variance(), Some(4.0));
    Ok(())
}
```
