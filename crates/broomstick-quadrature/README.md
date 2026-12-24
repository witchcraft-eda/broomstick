# broomstick-quadrature

Integrate sampled data, interpolated curves and power-law spectra
using compensated sums.

```rust
use broomstick_quadrature::trapezoid;

let seconds = [0., 1., 3.];
let watts = [0., 2., 2.];
assert_eq!(trapezoid(&seconds, &watts), Ok(5.));
```
