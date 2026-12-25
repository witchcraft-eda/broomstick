Closed intervals with outward rounding and certified elementary enclosures.

Enable `interval`. Use `parse_bounds` to enclose exact decimal inputs and
`point` for binary floating-point values. Supports `powi`, `hypot`, extended
`div_split`, and certified `sin`/`cos`/`tan`/`exp`/`ln`/`atan` under `exact`.

```rust
use broomstick::interval::Interval;

fn main() -> Result<(), broomstick::interval::EnclosureError> {
    let tenth = Interval::<f64>::parse_bounds("0.1", "0.1")?;
    let ten = Interval::point(10.0)?;
    assert!((tenth * ten).contains(1.0));
    assert!(Interval::point(0.0_f64)?.exp().contains(1.0));
    Ok(())
}
```
