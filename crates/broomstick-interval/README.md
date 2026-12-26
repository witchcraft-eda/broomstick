# broomstick-interval

Outward-rounded interval arithmetic for `f32` and `f64`, certified univariate
(`TaylorModel<F, N>`) and multivariate (`MultiTaylorModel<F, D, ORD>` under
`alloc`) Taylor Models with outward-rounded remainder sweeps, Lagrange
elementary composition, Picard `integrate`, and box-subdivided Worst-Case
Corner Analysis, certified continuous-box global optimization (`global_opt`:
`certified_global_min`/`max`/`extrema`/`min_krawczyk`), verified Taylor-Model
IVP ODE flowpipe integration (`ode_flowpipe::integrate_flowpipe`), extended
division (`div_split`), `bisect`, `contains_zero`, `powi`, `hypot`, bulk
kernels, exact decimal parsing, and certified elementary enclosures (`sin`,
`cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `asinh`,
`acosh`, `atanh`, `exp`, `exp_m1`, `exp2`, `ln`, `ln_1p`, `log2`, `log10`,
`cbrt`, `powf`) under `exact`. Supports `#![no_std]` (`exact`,
`MultiTaylorModel`, `global_opt`, and `ode_flowpipe` require only `alloc`) and
optional `serde`.

```rust
use broomstick_interval::{Interval, TaylorModel};

let dom = Interval::from_bounds(0.0_f64, 1.0).unwrap();
let x = TaylorModel::<f64, 6>::variable(dom).unwrap();
assert_eq!((x - x).enclosure(), Interval::ZERO);

# #[cfg(feature = "exact")]
# {
let tenth = Interval::<f64>::parse_bounds("0.1", "0.1").unwrap();
let ten = Interval::point(10.0).unwrap();
assert!((tenth * ten).contains(1.0));
assert!(Interval::point(0.0_f64).unwrap().cosh().contains(1.0));
# }
```
