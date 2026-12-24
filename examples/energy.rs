//! Integrate power samples taken at irregular intervals, including a regenerative phase.
use broomstick::quadrature::{Error, cumulative_trapezoid};

fn main() -> Result<(), Error> {
    let seconds = [0., 1., 3., 4., 6.];
    let watts = [0., 1500., 1500., 0., -500.];
    let joules = cumulative_trapezoid(&seconds, &watts)?;

    for (time, energy) in seconds.into_iter().zip(joules) {
        println!("{time:.1} s  {energy:6.0} J");
    }

    Ok(())
}
