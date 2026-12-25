Finite differences, Richardson extrapolation, complex-step, forward-mode,
reverse-mode, arbitrary-order Taylor arithmetic, and sparse graph-colored AD.

Enable `differentiation`. Use `central`, `forward`, `richardson`, or `jacobian`
for black-box callbacks, `complex_step` (when `complex` is also enabled) for
cancellation-free derivatives of analytic functions, `Dual` / `Jet`
(`derivative`, `gradient`, `jacobian_forward`) for forward first derivatives,
`HyperDual` (`second_derivative`, `hessian_forward`) for exact second
derivatives, `ReverseTape` / `RevVar` for zero-alloc reverse-mode gradients of
many-input scalar graphs, `Taylor<F, N>` (`taylor_derivatives`) for exact
high-order derivatives in $O(N^2)$ ops, and `SparsityPattern` / `Coloring`
(`color_jacobian_columns`, `color_jacobian_rows`, `color_hessian_symmetric`) for
compressed sparse Jacobians and Hessians.

```rust
use broomstick::differentiation::{
    HyperDual, Jet, ReverseTape, TapeNode, Taylor, central, derivative, gradient, hessian_forward,
    richardson, taylor_derivatives,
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

    // Zero-alloc reverse-mode AD on stack scratch.
    let mut nodes = [TapeNode::<f64>::empty(); 16];
    let tape = ReverseTape::from_scratch(&mut nodes);
    let x = tape.var(2.0);
    let y = tape.var(3.0);
    let out = x * x + x * y;
    let mut adj = [0.0_f64; 16];
    let mut rgrad = [0.0_f64; 2];
    tape.gradient_with_scratch(&[x, y], out, &mut adj, &mut rgrad).unwrap();
    assert_eq!(rgrad, [7.0, 2.0]);

    // Exact derivatives up to order 4 via truncated Taylor arithmetic.
    let derivs: [f64; 5] = taylor_derivatives(|t: Taylor<f64, 5>| t.exp(), 0.0);
    assert_eq!(derivs, [1.0, 1.0, 1.0, 1.0, 1.0]);
    Ok(())
}
```
