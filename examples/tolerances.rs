//! Bound the time constant of an RC circuit with two independent component tolerances.
use broomstick::interval::{EnclosureError, Interval};

fn main() -> Result<(), EnclosureError> {
    // A 1 kΩ resistor at ±1% and a 1 µF capacitor at ±5%.
    let ohms = Interval::<f64>::parse_bounds("990", "1010")?;
    let farads = Interval::parse_bounds("0.00000095", "0.00000105")?;
    let milliseconds = ohms * farads * Interval::point(1000.)?;

    if let Some((low, high)) = milliseconds.decimal_bounds(4) {
        println!("Time constant ranges from {low} to {high} ms");
    }

    Ok(())
}
