# broomstick-interval

Interval arithmetic for `f32` and `f64`. Bounds round outward to enclose
the exact result, even when a decimal falls between two floats.

```rust
# #[cfg(feature = "exact")]
# {
use broomstick_interval::Interval;

let tenth = Interval::<f64>::parse_bounds("0.1", "0.1").unwrap();
let ten = Interval::point(10.0).unwrap();
assert!((tenth * ten).contains(1.0));
# }
```
