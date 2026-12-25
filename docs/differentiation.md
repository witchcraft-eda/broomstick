Finite differences, forward-mode automatic differentiation and Jacobians.

Enable `differentiation`. Use `central`, `forward`, or `jacobian` when only
black-box evaluations are available, or `Dual` / `Jet` (`derivative`,
`gradient`, `jacobian_forward`) for exact machine-precision derivatives.

```rust
use broomstick::differentiation::{Jet, central, derivative, gradient};

fn main() -> Result<(), broomstick::differentiation::Error> {
    let slope = central(|x| x * x, 2.0, 0.25)?;
    assert_eq!(slope, 4.0);

    let (val, deriv) = derivative(|x| x.sin() * x.exp(), 0.0);
    assert_eq!((val, deriv), (0.0, 1.0));

    let (_, grad) = gradient(|[x, y]: [Jet<f64, 2>; 2]| x * x + x * y, [2.0, 3.0]);
    assert_eq!(grad, [7.0, 2.0]);
    Ok(())
}
```
