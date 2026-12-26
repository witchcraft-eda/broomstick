#![no_main]

use broomstick::stats::viz::marching_squares_contours;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() < 12 {
        return;
    }

    let nx = 2 + (data[0] as usize % 9);
    let ny = 2 + (data[1] as usize % 9);
    let level = (data[2] as f64 - 128.0) / 32.0;

    let xs: Vec<f64> = (0..nx).map(|i| i as f64).collect();
    let ys: Vec<f64> = (0..ny).map(|i| i as f64).collect();
    let mut vals = Vec::with_capacity(nx * ny);

    for i in 0..(nx * ny) {
        let byte = data[3 + (i % (data.len() - 3))];
        vals.push((byte as f64 - 128.0) / 32.0);
    }

    if let Ok(levels) = marching_squares_contours(&xs, &ys, &vals, &[level, 0.0]) {
        let x_max = (nx - 1) as f64;
        let y_max = (ny - 1) as f64;

        for lvl in levels {
            for poly in lvl.polylines {
                assert!(poly.points.len() >= 2);

                if poly.is_closed {
                    assert_eq!(poly.points.first(), poly.points.last());
                }

                for &[x, y] in &poly.points {
                    assert!(x.is_finite() && y.is_finite());
                    assert!(x >= -1e-12 && x <= x_max + 1e-12);
                    assert!(y >= -1e-12 && y <= y_max + 1e-12);
                }
            }
        }
    }
});
