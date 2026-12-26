//! `Chebfun`-class adaptive 1D and 2D Chebyshev spectral calculus
//! (`ChebFun1D`, `ChebFun2D`), colleague-matrix global rootfinding with
//! automatic subdivision, and machine-precision 1D/2D boundary-value ODE/PDE
//! spectral collocation (`solve_bvp_1d`, `solve_nonlinear_bvp_1d`, `solve_bvp_2d`).
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

mod bvp;
mod fun1d;
mod fun2d;
mod linalg;
#[cfg(test)]
mod tests;

pub use bvp::{RobinBc, solve_bvp_1d, solve_bvp_2d, solve_nonlinear_bvp_1d};
pub use fun1d::ChebFun1D;
pub use fun2d::ChebFun2D;
