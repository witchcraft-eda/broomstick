# broomstick-differentiation

Finite differences on sampled data and numerical callbacks. The three-point
formula uses the representable spacing on each side of the sample.

```rust
fn main() -> Result<(), broomstick_differentiation::Error> {
    let slope = broomstick_differentiation::central(|x| x * x, 2.0, 0.25)?;
    assert_eq!(slope, 4.0);
    Ok(())
}
```
