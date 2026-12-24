Enable `differentiation` for finite differences and Jacobians.
Choose a physical step large enough to resolve changes in the model.

```rust
fn main() -> Result<(), broomstick::differentiation::Error> {
    let slope = broomstick::differentiation::central(|x| x * x, 2.0, 0.25)?;
    assert_eq!(slope, 4.0);
    Ok(())
}
```
