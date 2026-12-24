//! Interpolate a full-throttle torque curve during an engine speed sweep.
use broomstick::interpolation::{Axis, Boundary, Cursor, Curve, Error, Interpolation};

fn main() -> Result<(), Error> {
    let rpm = Axis::new(vec![1000., 2000., 3000., 4000., 5000.], Boundary::Reject);
    let torque_nm = vec![120., 165., 190., 180., 150.];
    let curve = Curve::new(rpm, torque_nm, Interpolation::MonotoneCubic)?;
    let mut cursor = Cursor::default();

    for speed in (1000..=5000).step_by(500) {
        let (torque, slope) = curve.sample_with_slope_and_cursor(f64::from(speed), &mut cursor)?;
        println!("{speed} rpm  {torque:6.1} N·m  {slope:+.3} N·m/rpm");
    }

    Ok(())
}
