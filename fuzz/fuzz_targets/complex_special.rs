#![no_main]

use broomstick::core::special::complex::{
    ComplexF64, bessel_i, bessel_j, bessel_k, bessel_y, cerf, cerfc, cgamma, cln_gamma, faddeeva,
    hankel_1, hankel_2,
};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() < 24 {
        return;
    }

    let re = f64::from_le_bytes(data[0..8].try_into().unwrap());
    let im = f64::from_le_bytes(data[8..16].try_into().unwrap());
    let nu_raw = f64::from_le_bytes(data[16..24].try_into().unwrap());

    let z = ComplexF64::new(re, im);

    // Must never panic or hang on any bit pattern (including NaN, ±inf, subnormals, poles).
    let _ = faddeeva(z);
    let _ = cerf(z);
    let _ = cerfc(z);
    let _ = cgamma(z);
    let _ = cln_gamma(z);

    if nu_raw.is_finite() {
        let nu = nu_raw.clamp(-12.0, 12.0);
        let _ = bessel_j(nu, z);
        let _ = bessel_y(nu, z);
        let _ = hankel_1(nu, z);
        let _ = hankel_2(nu, z);
        let _ = bessel_i(nu, z);
        let _ = bessel_k(nu, z);
    }
});
