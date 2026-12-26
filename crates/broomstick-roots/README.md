# broomstick-roots

Scalar root-finding (`bisect`, `brent`, `toms748`, safeguarded `newton` and
`halley`), automatic bracket search (`bracket_outward`, `scan_brackets`),
bounded 1D minimization (`minimize_brent`), QR-safeguarded Anderson
acceleration (`AndersonAccelerator`, `anderson_solve`), safeguarded
multi-dimensional Broyden & damped Newton (`broyden_solve`,
`damped_newton_solve`), Keller pseudo-arclength continuation
(`ContinuationStepper`), certified 1D Interval Newton (`interval_newton`,
`interval_newton_all` under `interval`) and certified multivariate Interval
Newton / Krawczyk (`interval_newton_nd_all`, `interval_newton_nd_taylor` under
`interval` + `alloc`, `D = 2..=6`), and Aberth–Ehrlich complex polynomial
roots (`poly_roots`, `poly_roots_complex` under `complex` + `alloc`). Supports
`#![no_std]` with optional `alloc`.

```rust
use broomstick_roots::{halley, toms748};

let solution = toms748(1.0_f64, 2.0, |x| x * x - 2.0).unwrap();
assert!((solution.root - 2.0_f64.sqrt()).abs() <= 2.0 * f64::EPSILON);

let cubic = halley(1.0_f64, 2.0, 1.5, |x| (x * x * x - 2.0, 3.0 * x * x, 6.0 * x)).unwrap();
assert!((cubic.root - 2.0_f64.cbrt()).abs() <= 2.0 * f64::EPSILON);
```
