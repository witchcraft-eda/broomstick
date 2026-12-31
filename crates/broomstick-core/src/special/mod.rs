//! Special mathematical functions.
//!
//! All routines are `#![no_std]`, zero-allocation, and `#![forbid(unsafe_code)]`,
//! engineered to avoid subtractive cancellation and premature underflow across
//! the full floating-point domain.
//!
//! - **Error & Normal:** [`erf`], [`erfc`], [`erfcx`], [`erfinv`], [`erfcinv`],
//!   [`normal_cdf`], [`normal_inv_cdf`]
//! - **Gamma, Beta & Polygamma:** [`lgamma`], [`tgamma`], [`ln_beta`],
//!   [`digamma`], [`trigamma`], [`gammainc`], [`gammaincc`], [`betainc`], [`betaincinv`]
//! - **Bessel & Modified Bessel:** [`j0`], [`j1`], [`jn`], [`y0`], [`y1`], [`yn`],
//!   [`i0`], [`i1`], [`i_n`], [`k0`], [`k1`], [`kn`], [`i0e`], [`i1e`], [`k0e`], [`k1e`]
//! - **Lambert $W$ & Elliptic Integrals:** [`lambert_w0`], [`lambert_wm1`],
//!   [`carlson_rf`], [`carlson_rd`], [`carlson_rj`], [`ellipk`], [`ellipe`]
//! - **Fermi–Dirac, Polylogarithm & Debye:** [`fermi_dirac_m1_2`], [`fermi_dirac_1_2`],
//!   [`fermi_dirac_3_2`], [`fermi_dirac_5_2`], [`inv_fermi_dirac_1_2`],
//!   [`dilog`], [`polylog2`], [`debye_1`], [`debye_3`]

mod bessel;
pub mod complex;
mod erf_gamma;
mod fermi_dirac;
mod gamma_beta;
mod lambert_elliptic;
mod polylog_debye;

pub use bessel::{i_n, i0, i0e, i1, i1e, j0, j1, jn, k0, k0e, k1, k1e, kn, y0, y1, yn};
pub use complex::{
    ComplexF64, bessel_i, bessel_j, bessel_k, bessel_y, cerf, cerfc, cgamma, cln_gamma, faddeeva,
    hankel_1, hankel_2,
};
pub use erf_gamma::{
    erf, erfc, erfcinv, erfcx, erfinv, lgamma, ln_beta, normal_cdf, normal_inv_cdf, tgamma,
};
pub use fermi_dirac::{
    fermi_dirac_1_2, fermi_dirac_3_2, fermi_dirac_5_2, fermi_dirac_m1_2, inv_fermi_dirac_1_2,
};
pub use gamma_beta::{betainc, betaincinv, digamma, gammainc, gammaincc, trigamma};
pub use lambert_elliptic::{
    carlson_rd, carlson_rf, carlson_rj, ellipe, ellipk, lambert_w0, lambert_wm1,
};
pub use polylog_debye::{debye_1, debye_3, dilog, polylog2};
