Finite differences, Richardson extrapolation, complex-step and forward-mode automatic differentiation.

Enable `differentiation`. Use `central`, `forward`, `richardson`, or `jacobian`
for black-box callbacks, `complex_step` (when `complex` is also enabled) for
cancellation-free derivatives of analytic functions, `Dual` / `Jet`
(`derivative`, `gradient`, `jacobian_forward`) for exact first derivatives,
and `HyperDual` (`second_derivative`, `hessian_forward`) for exact second
derivatives and Hessians.

```rust
use broomstick::differentiation::{
    HyperDual, Jet, central, derivative, gradient, hessian_forward, richardson,
};

fn main() -> Result<(), broomstick::differentiation::Error> {
    let slope = central(|x| x * x, 2.0, 0.25)?;
    assert_eq!(slope, 4.0);

    let rich = richardson(f64::sin, 0.5)?;
    assert!((rich.value - 0.5_f64.cos()).abs() <= 1e-12);

    let (val, deriv) = derivative(|x| x.sin() * x.exp(), 0.0);
    assert_eq!((val, deriv), (0.0, 1.0));

    let (_, grad) = gradient(|[x, y]: [Jet<f64, 2>; 2]| x * x + x * y, [2.0, 3.0]);
    assert_eq!(grad, [7.0, 2.0]);

    let (_, _, hess) = hessian_forward(|[x, y]: [HyperDual<f64>; 2]| x * x + x * y, [2.0, 3.0]);
    assert_eq!(hess, [[2.0, 1.0], [1.0, 0.0]]);
    Ok(())
}
```
