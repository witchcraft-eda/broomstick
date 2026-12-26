Closed intervals with outward rounding, certified elementary enclosures, and Taylor Models.

Enable `interval`. Use `parse_bounds` to enclose exact decimal inputs,
`point` for binary floating-point values, and `TaylorModel<F, N>` to propagate
degree-`N - 1` polynomials plus certified remainder intervals that eliminate
interval dependency blow-up (`x - x`, `x * (1 - x)`, `sin²(x) + cos²(x)`, and
verified Picard ODE steps). Supports `powi`, `hypot`, `bisect`,
`contains_zero`, extended `div_split`, and certified `sin`/`cos`/`tan`/`asin`/
`acos`/`atan`/`atan2`, `sinh`/`cosh`/`tanh`/`asinh`/`acosh`/`atanh`, and
`exp`/`exp_m1`/`exp2`/`ln`/`ln_1p`/`log2`/`log10`/`cbrt`/`powf` under `exact`.

```rust
use broomstick::interval::{Interval, TaylorModel};

fn main() -> Result<(), broomstick::interval::EnclosureError> {
    let tenth = Interval::<f64>::parse_bounds("0.1", "0.1")?;
    let ten = Interval::point(10.0)?;
    assert!((tenth * ten).contains(1.0));
    assert!(Interval::point(0.0_f64)?.exp().contains(1.0));
    assert!(Interval::point(0.0_f64)?.cosh().contains(1.0));

    let dom = Interval::from_bounds(0.0_f64, 1.0)?;
    let x = TaylorModel::<f64, 6>::variable(dom)?;
    let one = TaylorModel::<f64, 6>::constant(1.0)?;
    assert_eq!((x - x).enclosure(), Interval::ZERO);
    let quad = (x * (one - x)).enclosure();
    assert!(quad.contains(0.25) && quad.width().unwrap() <= 0.25 + 1e-14);
    Ok(())
}
```
