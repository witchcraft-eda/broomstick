# broomstick-sum

Compensated sums (`Neumaier`, `WideNeumaier`, `ExactSum`, `BlockedNeumaier`,
`Kahan`), Ogita–Rump–Oishi `dot2`, dot products, norms, scaled products, and
mergeable extended-range streaming statistics (`OnlineStats`,
`OnlineCovariance`). Supports `#![no_std]` and optional `serde` serialization
for `OnlineStats`, `OnlineCovariance`, and `ScaledSum`.

```rust
use broomstick_sum::{ExactSum, OnlineStats, SumAlgorithm, dot2, sum};

let values = [1e16_f64, 1.0, -1e16];
assert_eq!(sum(&values), 1.0);
assert_eq!(ExactSum::sum(values), 1.0);
let d = 2.0_f64.powi(-27);
assert_eq!(dot2(&[1.0 + d, -1.0], &[1.0 - d, 1.0]).unwrap(), -d * d);

let stats: OnlineStats<f64> = [2.0, 4.0, 6.0].into_iter().collect();
assert_eq!(stats.mean(), Some(4.0));
```
