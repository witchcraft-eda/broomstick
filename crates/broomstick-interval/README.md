# broomstick-interval

Outward-rounded interval arithmetic for `f32` and `f64`, with extended
division (`div_split`), `bisect`, `contains_zero`, `powi`, `hypot`, bulk
kernels, exact decimal parsing, and certified elementary enclosures (`sin`,
`cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`,
`asinh`, `acosh`, `atanh`, `exp`, `exp_m1`, `exp2`, `ln`, `ln_1p`, `log2`,
`log10`, `cbrt`, `powf`) under `exact`. Supports `#![no_std]` (`exact`
requires only `alloc`) and optional `serde`.

```rust
# #[cfg(feature = "exact")]
# {
use broomstick_interval::Interval;

let tenth = Interval::<f64>::parse_bounds("0.1", "0.1").unwrap();
let ten = Interval::point(10.0).unwrap();
assert!((tenth * ten).contains(1.0));
assert!(Interval::point(0.0_f64).unwrap().cosh().contains(1.0));
# }
```
