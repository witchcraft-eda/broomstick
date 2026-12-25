# broomstick-differentiation

Finite differences (with actual representable spacings, fallible callbacks,
adaptive `richardson` extrapolation, and view-backed Jacobians), complex-step
differentiation (`complex_step` under feature `complex`), and forward-mode
automatic differentiation via `Dual` (`derivative`, `gradient_into`,
`jacobian_forward_into`), `Jet` (`gradient`, `jacobian_forward`), and
`HyperDual` (`second_derivative`, `hessian_forward`, `hessian_forward_into`),
including `erf`/`erfc`. Supports `#![no_std]` and optional `alloc`/`complex`/`serde`.

```rust
use broomstick_differentiation::{HyperDual, central, derivative, hessian_forward, richardson};

fn main() -> Result<(), broomstick_differentiation::Error> {
    let slope = central(|x| x * x, 2.0, 0.25)?;
    assert_eq!(slope, 4.0);

    let rich = richardson(f64::sin, 0.5)?;
    assert!((rich.value - 0.5_f64.cos()).abs() <= 1e-12);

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
