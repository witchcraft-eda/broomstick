# broomstick-sum

Compensated sums, dot products, norms, scaled products, and mergeable
extended-range streaming statistics (`OnlineStats`, `OnlineCovariance`).
Supports `#![no_std]` and optional `serde` serialization for `OnlineStats`,
`OnlineCovariance`, and `ScaledSum`.

```rust
use broomstick_sum::{OnlineStats, sum};

let values = [1e16_f64, 1.0, -1e16];
assert_eq!(sum(&values), 1.0);

let stats: OnlineStats<f64> = [2.0, 4.0, 6.0].into_iter().collect();
assert_eq!(stats.mean(), Some(4.0));
```
