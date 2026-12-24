Brent, bisection and safeguarded Newton searches.

Enable `roots`. Start with `brent` for a continuous function that changes
sign. Use `Bracket::cached` to reuse endpoint values and `with_options`
to set tolerances or limit evaluations.

```rust
use broomstick::roots::brent;

fn main() -> Result<(), broomstick::roots::Error> {
    let solution = brent(1.0_f64, 2.0, |x| x * x - 2.0)?;
    assert!((solution.root - 2.0_f64.sqrt()).abs() <= f64::EPSILON);
    Ok(())
}
```
