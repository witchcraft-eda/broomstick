Closed intervals with outward rounding.

Enable `interval`. Use `parse_bounds` to enclose exact decimal inputs.
Use `point` when the input is already a binary floating-point value.

```rust
use broomstick::interval::Interval;

fn main() -> Result<(), broomstick::interval::EnclosureError> {
    let tenth = Interval::<f64>::parse_bounds("0.1", "0.1")?;
    let ten = Interval::point(10.0)?;
    assert!((tenth * ten).contains(1.0));
    Ok(())
}
```
