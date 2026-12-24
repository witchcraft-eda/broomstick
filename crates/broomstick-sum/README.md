# broomstick-sum

Compute sums, dot products and norms. Compensated summation keeps small
terms that ordinary addition can lose.

```rust
use broomstick_sum::sum;

let values = [1e16_f64, 1.0, -1e16];
assert_eq!(sum(&values), 1.0);
```
