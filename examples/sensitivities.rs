//! Compute exact gradients, curvature, and Hessians of a 2D potential energy
//! surface using forward-mode AD (`Dual`, `Jet`, `HyperDual`), and cross-check
//! with central finite differences.

use broomstick::core::Elementary;
use broomstick::differentiation::{
    Error, HyperDual, Jet, central, derivative, gradient, hessian_forward, optimal_step_central,
};

fn potential<T: Elementary + From<f64> + Copy>(x: T, y: T) -> T {
    let dx = x - T::from(1.0);
    let bend = y - x * x;

    dx * dx + T::from(10.0) * bend * bend + (x * y).cos()
}

fn main() -> Result<(), Error> {
    let point = [1.2_f64, 1.35];

    // Univariate slice along x with y fixed: exact value and first derivative.
    let (val_1d, d_dx) = derivative(|x| potential(x, point[1].into()), point[0]);

    // Finite-difference check along the same slice.
    let step = optimal_step_central(point[0], 1.0);
    let fd_dx = central(|x| potential(x, point[1]), point[0], step)?;

    // Exact gradient in one forward pass using Jet<f64, 2>.
    let (val_grad, grad) = gradient(|[x, y]: [Jet<f64, 2>; 2]| potential(x, y), point);

    // Exact value, gradient, and symmetric Hessian using HyperDual<f64>.
    let (val_hess, grad_hess, hess) =
        hessian_forward(|[x, y]: [HyperDual<f64>; 2]| potential(x, y), point);

    assert!((val_1d - val_grad).abs() <= 1e-14);
    assert!((val_grad - val_hess).abs() <= 1e-14);
    assert!((d_dx - grad[0]).abs() <= 1e-14);
    assert!((d_dx - fd_dx).abs() <= 1e-8 * d_dx.abs().max(1.0));
    assert!((grad[0] - grad_hess[0]).abs() <= 1e-14);
    assert!((grad[1] - grad_hess[1]).abs() <= 1e-14);
    assert_eq!(hess[0][1], hess[1][0]);

    println!("Point:    ({:.2}, {:.2})", point[0], point[1]);
    println!("Value:    {val_hess:.6}");
    println!("Gradient: [{:.6}, {:.6}]", grad_hess[0], grad_hess[1]);
    println!(
        "Hessian:  [[{:.6}, {:.6}], [{:.6}, {:.6}]]",
        hess[0][0], hess[0][1], hess[1][0], hess[1][1]
    );

    Ok(())
}
