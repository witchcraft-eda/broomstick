Finite differences, forward-mode automatic differentiation, Jacobians, and Hessians.

Enable `differentiation`. Use `central`, `forward`, or `jacobian` when only
black-box evaluations are available, `Dual` / `Jet` (`derivative`, `gradient`,
`jacobian_forward`) for exact first derivatives, `HyperDual`
(`second_derivative`, `hessian_forward`) for exact second derivatives and
symmetric Hessians, or `gradient_into` / `jacobian_forward_into` /
`hessian_forward_into` for runtime-sized inputs.

```rust
use broomstick::differentiation::{HyperDual, Jet, central, derivative, gradient, hessian_forward};

fn main() -> Result<(), broomstick::differentiation::Error> {
    let slope = central(|x| x * x, 2.0, 0.25)?;
    assert_eq!(slope, 4.0);

    let (val, deriv) = derivative(|x| x.sin() * x.exp(), 0.0);
    assert_eq!((val, deriv), (0.0, 1.0));

    let (_, grad) = gradient(|[x, y]: [Jet<f64, 2>; 2]| x * x + x * y, [2.0, 3.0]);
    assert_eq!(grad, [7.0, 2.0]);

    let (_, _, hess) = hessian_forward(|[x, y]: [HyperDual<f64>; 2]| x * x + x * y, [2.0, 3.0]);
    assert_eq!(hess, [[2.0, 1.0], [1.0, 0.0]]);
    Ok(())
}
```
