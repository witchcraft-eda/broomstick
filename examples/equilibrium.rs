//! Find the speed where a motor's driving force balances drag and rolling resistance.
use broomstick::roots::{Bracket, Error, Options};

fn net_force(speed: f64) -> f64 {
    let drive = 1600.0 - 20.0 * speed;
    let resistance = 160.0 + 0.4 * speed * speed;

    drive - resistance
}

fn main() -> Result<(), Error> {
    let options = Options::default().with_x_tolerance(1e-8);
    let report = Bracket::new(0.0, 80.0)
        .with_options(options)
        .brent(net_force)?;

    println!("Steady speed {:.2} m/s", report.root);
    println!(
        "Residual force {:.3e} N after {} iterations",
        report.residual, report.iterations
    );

    Ok(())
}
