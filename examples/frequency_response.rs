//! Gain and phase of a first-order RC low-pass filter.
use std::f64::consts::TAU;

use broomstick::complex::Complex64;

fn main() {
    let resistance_ohms = 1000.0;
    let capacitance_f = 1e-6;
    let time_constant = resistance_ohms * capacitance_f;

    for hz in [10., 100., 1000., 10000.] {
        let omega = TAU * hz;
        let response = Complex64::ONE / Complex64::new(1.0, omega * time_constant);
        let gain_db = 20.0 * response.norm().log10();
        let phase = response.arg().to_degrees();

        println!("{hz:5.0} Hz  {gain_db:6.2} dB  {phase:6.1}°");
    }
}
