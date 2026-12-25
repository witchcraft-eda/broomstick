# broomstick-differentiation

Finite differences (with actual representable spacings, fallible callbacks,
adaptive `richardson` extrapolation, and view-backed Jacobians), complex-step
differentiation (`complex_step` under feature `complex`), forward-mode AD via
`Dual` / `Jet` / `HyperDual`, zero-allocation Wengert reverse-mode AD
(`ReverseTape` / `RevVar`), arbitrary-order univariate truncated Taylor
arithmetic (`Taylor<F, N>`), and distance-1 / distance-2 sparse Jacobian and
Hessian graph-coloring compression (`SparsityPattern`, `Coloring`). Supports
`#![no_std]` and optional `alloc`/`complex`/`serde`.

```rust
use broomstick_differentiation::{
    HyperDual, ReverseTape, TapeNode, Taylor, central, derivative, hessian_forward, richardson,
    taylor_derivatives,
};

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

    let mut nodes = [TapeNode::<f64>::empty(); 16];
    let tape = ReverseTape::from_scratch(&mut nodes);
    let x = tape.var(2.0);
    let y = tape.var(3.0);
    let out = x * x + x * y;
    let mut adj = [0.0_f64; 16];
    let mut rgrad = [0.0_f64; 2];
    tape.gradient_with_scratch(&[x, y], out, &mut adj, &mut rgrad).unwrap();
    assert_eq!(rgrad, [7.0, 2.0]);

    let derivs: [f64; 5] = taylor_derivatives(|t: Taylor<f64, 5>| t.exp(), 0.0);
    assert_eq!(derivs, [1.0, 1.0, 1.0, 1.0, 1.0]);
    Ok(())
}
```
