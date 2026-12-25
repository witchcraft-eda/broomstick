# broomstick-interval

Outward-rounded interval arithmetic for `f32` and `f64`, with extended
division (`div_split`), `powi`, `hypot`, bulk kernels, exact decimal parsing,
and certified elementary enclosures (`sin`, `cos`, `tan`, `asin`, `acos`,
`atan`, `atan2`, `sinh`, `cosh`, `tanh`, `exp`, `exp2`, `ln`, `log2`, `log10`,
`powf`) under `exact`. Core arithmetic supports `#![no_std]` (without `exact`)
and optional `serde`.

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
