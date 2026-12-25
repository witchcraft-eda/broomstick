# broomstick-differentiation

Finite differences (with actual representable spacings, fallible callbacks,
and view-backed Jacobians) and forward-mode automatic differentiation via
`Dual` (`derivative`, plus runtime-sized `gradient_into` and
`jacobian_forward_into`), `Jet` (`gradient`, `jacobian_forward`), and
`HyperDual` (`second_derivative`, `hessian_forward`, and runtime-sized
`hessian_forward_into`). Supports `#![no_std]` and optional `alloc`/`serde`.

```rust
use broomstick_differentiation::{HyperDual, central, derivative, hessian_forward};

fn main() -> Result<(), broomstick_differentiation::Error> {
    let slope = central(|x| x * x, 2.0, 0.25)?;
    assert_eq!(slope, 4.0);

    let (val, d1) = derivative(|x| x.sin() * x.exp(), 0.0);
    assert_eq!((val, d1), (0.0, 1.0));

    let (_, grad, hess) = hessian_forward(
        |[x, y]: [HyperDual<f64>; 2]| x * x + x * y,
        [2.0, 3.0],
    );
    assert_eq!(grad, [7.0, 2.0]);
    assert_eq!(hess, [[2.0, 1.0], [1.0, 0.0]]);
    Ok(())
}
```
